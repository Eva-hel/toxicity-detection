import os
import json
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    get_cosine_schedule_with_warmup,
)
from sklearn.metrics import f1_score
from tqdm import tqdm


# =====================================================================
# 1. КОНСТАНТЫ И СХЕМА КАТЕГОРИЙ
# =====================================================================

# Список целевых категорий в порядке возрастания приоритета редкости
# (используется при разрешении конфликтов и пересечений спанов)
TARGET_CATEGORIES = [
    "profanity",
    "insult",
    "derogation_mockery",
    "threat_violence",
    "hate_speech",
]

RARITY_PRIORITY = {cat: idx for idx, cat in enumerate(TARGET_CATEGORIES)}

# BIO-схема меток
LABEL2ID = {"O": 0}
for cat in TARGET_CATEGORIES:
    LABEL2ID[f"B-{cat}"] = len(LABEL2ID)
    LABEL2ID[f"I-{cat}"] = len(LABEL2ID)
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =====================================================================
# 2. ПРЕДОБРАБОТКА НОВОЙ JSONL-РАЗМЕТКИ
# =====================================================================

def align_and_trim_span(text: str, start: int, end: int, span_text: str):
    """
    Проверяет соответствие text[start:end] и поля span.
    Если индексы съехали, пытается найти ближайшее точное вхождение span_text в text.
    Также убирает случайные ведущие/хвостовые пробелы внутри спана.
    Возвращает (new_start, new_end, was_realigned) или None, если спан невалиден.
    """
    text_len = len(text)
    was_realigned = False

    valid_bounds = 0 <= start < end <= text_len
    matches_span = valid_bounds and (not span_text or text[start:end] == span_text)

    if not matches_span:
        if not span_text:
            return None

        occurrences = []
        search_from = 0
        while True:
            pos = text.find(span_text, search_from)
            if pos == -1:
                break
            occurrences.append(pos)
            search_from = pos + 1

        if not occurrences:
            return None

        best_start = min(occurrences, key=lambda pos: abs(pos - start))
        start, end = best_start, best_start + len(span_text)
        was_realigned = True

    # Убираем случайные пробелы по краям выделенного спана
    substr = text[start:end]
    lead_ws = len(substr) - len(substr.lstrip())
    trail_ws = len(substr) - len(substr.rstrip())
    start += lead_ws
    end -= trail_ws

    if start >= end:
        return None

    return start, end, was_realigned


def resolve_entity_overlaps(spans_dict: dict, text: str):
    """
    Разрешает конфликты категорий для одинаковых (start, end) и пересечения разных спанов.
    Возвращает (merged_entities, overlaps_dropped_count).
    """
    candidate_spans = []
    for (start, end), cat_counter in spans_dict.items():
        best_cat = max(
            cat_counter.keys(),
            key=lambda c: (cat_counter[c], RARITY_PRIORITY[c]),
        )
        candidate_spans.append({
            "span": text[start:end],
            "start": start,
            "end": end,
            "category": best_cat,
            "votes": sum(cat_counter.values()),
        })

    # При пересечении приоритет: больше голосов -> длиннее спан -> более редкая категория
    candidate_spans.sort(
        key=lambda x: (x["votes"], x["end"] - x["start"], RARITY_PRIORITY[x["category"]]),
        reverse=True,
    )

    merged_entities = []
    overlaps_dropped = 0

    for cand in candidate_spans:
        overlaps = any(
            max(cand["start"], kept["start"]) < min(cand["end"], kept["end"])
            for kept in merged_entities
        )
        if not overlaps:
            merged_entities.append({
                "span": cand["span"],
                "start": cand["start"],
                "end": cand["end"],
                "category": cand["category"],
            })
        else:
            overlaps_dropped += 1

    merged_entities.sort(key=lambda x: x["start"])
    return merged_entities, overlaps_dropped


def load_and_preprocess_split(jsonl_path: Path, split_name: str = "dataset"):
    """
    Загружает JSONL нового формата:
    {
        "id": ..., "text_hash": ..., "source_ids": [...], "text": "...",
        "neutral_references": [...], "diff_candidates": [...],
        "entities": [{"span": ..., "start": ..., "end": ..., "category": ..., "target": ..., "reason": ...}]
    }
    Выполняет валидацию спанов, фильтрацию неизвестных категорий, дедупликацию
    по text_hash и разрешение пересечений спанов для корректной BIO-разметки.
    """
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Файл {split_name} не найден: {jsonl_path.resolve()}")

    stats = Counter()
    unknown_categories = Counter()
    category_counts = Counter()

    records_meta = {}
    grouped_spans = defaultdict(lambda: defaultdict(Counter))

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            stats["raw_lines"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"[{split_name}] Ошибка JSON в строке {line_num}: {exc}") from exc

            # Не вызываем .strip() на text, чтобы не сломать символьные смещения start/end
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                stats["empty_text"] += 1
                continue

            text_hash = record.get("text_hash")
            dedup_key = text_hash if text_hash else text

            if dedup_key not in records_meta:
                records_meta[dedup_key] = {
                    "id": record.get("id", line_num),
                    "text_hash": text_hash,
                    "text": text,
                }
            else:
                stats["duplicate_records_merged"] += 1
                text = records_meta[dedup_key]["text"]

            entities = record.get("entities") or []
            for ent in entities:
                cat = ent.get("category")
                if cat not in RARITY_PRIORITY:
                    unknown_categories[str(cat)] += 1
                    continue

                try:
                    raw_start = int(ent["start"])
                    raw_end = int(ent["end"])
                except (KeyError, TypeError, ValueError):
                    stats["invalid_spans_dropped"] += 1
                    continue

                span_text = ent.get("span") or ""
                aligned = align_and_trim_span(text, raw_start, raw_end, span_text)
                if aligned is None:
                    stats["invalid_spans_dropped"] += 1
                    continue

                start, end, was_realigned = aligned
                if was_realigned:
                    stats["realigned_spans"] += 1

                grouped_spans[dedup_key][(start, end)][cat] += 1

    processed_samples = []
    for dedup_key, meta in records_meta.items():
        merged_entities, overlaps_dropped = resolve_entity_overlaps(
            grouped_spans[dedup_key], meta["text"]
        )
        stats["overlaps_resolved"] += overlaps_dropped

        if not merged_entities:
            stats["clean_samples"] += 1
        for ent in merged_entities:
            category_counts[ent["category"]] += 1

        processed_samples.append({
            "id": meta["id"],
            "text_hash": meta["text_hash"],
            "text": meta["text"],
            "entities": merged_entities,
        })

    print(f"\n[Data:{split_name}] Файл: {jsonl_path}")
    print(f"  Прочитано строк: {stats['raw_lines']} -> итоговых семплов: {len(processed_samples)}")
    print(f"  Семплов без токсичных спанов (O-only): {stats['clean_samples']}")
    if stats["duplicate_records_merged"]:
        print(f"  Склеено дубликатов внутри сплита: {stats['duplicate_records_merged']}")
    if stats["realigned_spans"]:
        print(f"  Автоматически выровнено смещений спанов: {stats['realigned_spans']}")
    if stats["invalid_spans_dropped"]:
        print(f"  Отброшено невалидных спанов: {stats['invalid_spans_dropped']}")
    if stats["overlaps_resolved"]:
        print(f"  Разрешено наложений спанов: {stats['overlaps_resolved']}")
    if unknown_categories:
        print(f"  Пропущено неизвестных категорий: {dict(unknown_categories)}")

    print("  Распределение сущностей по категориям:")
    for cat in TARGET_CATEGORIES:
        print(f"    - {cat:20s}: {category_counts.get(cat, 0)}")

    return processed_samples


def check_split_leakage(train_samples: list, val_samples: list):
    """Проверяет наличие пересечений между train и val по text_hash и тексту."""
    train_hashes = {s["text_hash"] for s in train_samples if s.get("text_hash")}
    val_hashes = {s["text_hash"] for s in val_samples if s.get("text_hash")}
    hash_overlap = train_hashes & val_hashes

    train_texts = {s["text"].strip() for s in train_samples}
    val_texts = {s["text"].strip() for s in val_samples}
    text_overlap = train_texts & val_texts

    if hash_overlap or text_overlap:
        print(
            f"\n[WARNING] Обнаружена утечка между train и val! "
            f"Общих text_hash: {len(hash_overlap)}, общих текстов: {len(text_overlap)}"
        )
    else:
        print("\n[Check] Пересечений между train и val не обнаружено.")


# =====================================================================
# 3. TORCH DATASET И ПОДСЧЕТ ВЕСОВ КЛАССОВ
# =====================================================================

class ToxicSpanDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len: int = 256):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = item["text"]
        entities = item.get("entities", [])

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets = encoding["offset_mapping"].squeeze(0).tolist()
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        labels = torch.full((self.max_len,), -100, dtype=torch.long)
        prev_ent_idx = None

        for i, (tok_start, tok_end) in enumerate(offsets):
            # Пропускаем спецтокены ([CLS], [SEP], [PAD])
            if tok_start == 0 and tok_end == 0:
                prev_ent_idx = None
                continue

            labels[i] = LABEL2ID["O"]
            matched_ent_idx = None

            for ent_idx, ent in enumerate(entities):
                e_start, e_end, cat = ent["start"], ent["end"], ent["category"]
                if max(tok_start, e_start) < min(tok_end, e_end):
                    if ent_idx != prev_ent_idx:
                        labels[i] = LABEL2ID[f"B-{cat}"]
                    else:
                        labels[i] = LABEL2ID[f"I-{cat}"]
                    matched_ent_idx = ent_idx
                    break

            prev_ent_idx = matched_ent_idx

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def compute_damped_class_weights(
    dataset: ToxicSpanDataset,
    power: float = 0.35,
    device: Union[torch.device, str] = "cuda",
):
    """
    Считает сглаженные веса классов по частоте токенов в тренировочном датасете.
    Решает проблему дисбаланса (hate_speech vs profanity vs O).
    """
    counts = Counter()
    for i in range(len(dataset)):
        labels = dataset[i]["labels"].tolist()
        for lbl in labels:
            if lbl != -100:
                counts[lbl] += 1

    num_classes = len(LABEL2ID)
    total_tokens = sum(counts.values())
    weights = torch.ones(num_classes, dtype=torch.float32)

    for lbl_id in range(num_classes):
        c = max(counts.get(lbl_id, 1), 1)
        weights[lbl_id] = (total_tokens / c) ** power

    # Нормализуем так, чтобы вес 'O' был равен 0.35, а токсичные классы масштабировались пропорционально
    weights = weights / weights[LABEL2ID["O"]] * 0.35
    weights = torch.clamp(weights, min=0.25, max=6.0)

    print("\n[Weights] Автоматически рассчитанные веса классов для Loss:")
    for lbl_id, w in enumerate(weights.tolist()):
        print(f"  {ID2LABEL[lbl_id]:22s}: weight={w:.3f} (tokens={counts.get(lbl_id, 0)})")

    return weights.to(device)


# =====================================================================
# 4. АРХИТЕКТУРА МОДЕЛИ
# =====================================================================

class RuBertToxicDetector(nn.Module):
    def __init__(
        self,
        model_name: str = "DeepPavlov/rubert-base-cased",
        num_labels: int = len(LABEL2ID),
        num_layers_pool: int = 4,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
        self.rubert = AutoModel.from_pretrained(model_name, config=self.config)

        self.num_layers_pool = num_layers_pool
        self.layer_weights = nn.Parameter(torch.ones(num_layers_pool))

        # Multi-Sample Dropout (5 параллельных веток)
        self.dropouts = nn.ModuleList([nn.Dropout(0.2) for _ in range(5)])
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None, class_weights=None):
        outputs = self.rubert(input_ids=input_ids, attention_mask=attention_mask)
        top_hidden_states = outputs.hidden_states[-self.num_layers_pool:]

        # Взвешенная агрегация последних 4 слоев
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        stacked = torch.stack(top_hidden_states, dim=0)
        pooled_output = torch.sum(weights * stacked, dim=0)

        # Усреднение логитов после Multi-Sample Dropout
        logits = torch.mean(
            torch.stack([self.classifier(drop(pooled_output)) for drop in self.dropouts], dim=0),
            dim=0,
        )

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))

        return {"loss": loss, "logits": logits}


# =====================================================================
# 5. МЕТРИКИ (TOKEN-LEVEL F1), EARLY STOPPING И ВАЛИДАЦИЯ
# =====================================================================

class EarlyStopping:
    """
    Отслеживает валидационную метрику (по умолчанию val_loss) и сигнализирует
    о необходимости остановить обучение, если значимых улучшений (> threshold)
    не было в течение `patience` эпох подряд.
    """

    def __init__(
        self,
        patience: int = 3,
        threshold: float = 1e-4,
        mode: str = "min",
        verbose: bool = True,
    ):
        if mode not in {"min", "max"}:
            raise ValueError(f"Неподдерживаемый режим mode='{mode}'. Используйте 'min' или 'max'.")
        if patience < 1:
            raise ValueError("Параметр `patience` должен быть >= 1.")

        self.patience = patience
        self.threshold = threshold
        self.mode = mode
        self.verbose = verbose

        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def _is_improvement(self, current: float) -> bool:
        if not math.isfinite(current):
            return False
        if self.best_score is None:
            return True
        if self.mode == "min":
            return current < (self.best_score - self.threshold)
        return current > (self.best_score + self.threshold)

    def step(self, metric_value: float) -> bool:
        if self._is_improvement(metric_value):
            self.best_score = metric_value
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                best_str = f"{self.best_score:.4f}" if self.best_score is not None else "None"
                print(
                    f"[EarlyStopping] Нет значимого улучшения ({self.mode}, threshold={self.threshold}): "
                    f"{self.counter}/{self.patience} (лучший результат: {best_str})"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("[EarlyStopping] Лимит ожидания исчерпан. Останавливаем обучение.")

        return self.early_stop


def evaluate_model(model, val_loader, class_weights, device):
    model.eval()
    total_loss = 0.0
    flat_preds = []
    flat_labels = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    class_weights=class_weights,
                )
                loss = outputs["loss"]
                logits = outputs["logits"]

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            gold = labels.cpu().numpy()

            for p_seq, l_seq in zip(preds, gold):
                for p_id, l_id in zip(p_seq, l_seq):
                    if l_id != -100:
                        # Схлопываем B-cat и I-cat в cat для расчета Token-level F1 по категориям
                        p_cat = ID2LABEL[int(p_id)].split("-", 1)[-1]
                        l_cat = ID2LABEL[int(l_id)].split("-", 1)[-1]
                        flat_preds.append(p_cat)
                        flat_labels.append(l_cat)

    avg_loss = total_loss / max(len(val_loader), 1)

    macro_f1 = f1_score(
        flat_labels, flat_preds, labels=TARGET_CATEGORIES, average="macro", zero_division=0
    )
    micro_f1 = f1_score(
        flat_labels, flat_preds, labels=TARGET_CATEGORIES, average="micro", zero_division=0
    )
    per_class_f1_arr = f1_score(
        flat_labels, flat_preds, labels=TARGET_CATEGORIES, average=None, zero_division=0
    )
    per_class_f1 = {
        cat: float(score) for cat, score in zip(TARGET_CATEGORIES, per_class_f1_arr)
    }

    return {
        "val_loss": avg_loss,
        "token_macro_f1": float(macro_f1),
        "token_micro_f1": float(micro_f1),
        "per_class_f1": per_class_f1,
    }


# =====================================================================
# 6. ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ
# =====================================================================

def build_optimizer(model, lr_encoder: float = 2.5e-5, lr_head: float = 2e-4, weight_decay: float = 0.01):
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]

    encoder_params_decay = [
        p for n, p in model.rubert.named_parameters() if not any(nd in n for nd in no_decay)
    ]
    encoder_params_no_decay = [
        p for n, p in model.rubert.named_parameters() if any(nd in n for nd in no_decay)
    ]
    head_params = list(model.classifier.parameters()) + [model.layer_weights]

    optimizer_grouped_parameters = [
        {"params": encoder_params_decay, "lr": lr_encoder, "weight_decay": weight_decay},
        {"params": encoder_params_no_decay, "lr": lr_encoder, "weight_decay": 0.0},
        {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
    ]
    return torch.optim.AdamW(optimizer_grouped_parameters)


def main():
    parser = argparse.ArgumentParser(description="Обучение RuBERT для детекции токсичных спанов")
    parser.add_argument(
        "--train_path",
        type=str,
        default="data\\ru_paradetox_toxic_spans_new_sys_prompt.jsonl",
        help="Путь к тренировочному JSONL файлу",
    )
    parser.add_argument(
        "--val_path",
        type=str,
        default="data\\ru_paradetox_toxic_spans_new_sys_prompt_val.jsonl",
        help="Путь к валидационному JSONL файлу",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/rubert_toxic_detector",
        help="Директория для сохранения лучшей модели и токенизатора",
    )
    parser.add_argument("--model_name", type=str, default="DeepPavlov/rubert-base-cased")
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr_encoder", type=float, default=2.5e-5)
    parser.add_argument("--lr_head", type=float, default=2e-4)
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Число эпох без улучшения до ранней остановки (0 — отключить EarlyStopping)",
    )
    parser.add_argument(
        "--es_threshold",
        type=float,
        default=1e-4,
        help="Минимальное изменение метрики, которое считается улучшением",
    )
    parser.add_argument(
        "--es_monitor",
        type=str,
        choices=["val_loss", "token_macro_f1"],
        default="val_loss",
        help="Метрика валидации для EarlyStopping",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.patience < 0:
        raise ValueError("Параметр --patience не может быть отрицательным.")

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Используется устройство: {device}")
    if device.type == "cuda":
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")

    train_path = Path(args.train_path)
    val_path = Path(args.val_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка и предобработка train и val сплитов
    train_samples = load_and_preprocess_split(train_path, split_name="train")
    val_samples = load_and_preprocess_split(val_path, split_name="val")
    check_split_leakage(train_samples, val_samples)

    # Сохраняем подготовленные сплиты для воспроизводимости
    for split_name, split_data in [("train", train_samples), ("val", val_samples)]:
        out_path = output_dir / f"processed_{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for s in split_data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 2. Токенизатор и датасеты
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_dataset = ToxicSpanDataset(train_samples, tokenizer, max_len=args.max_len)
    val_dataset = ToxicSpanDataset(val_samples, tokenizer, max_len=args.max_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Расчет весов классов по тренировочным токенам
    class_weights = compute_damped_class_weights(train_dataset, power=0.35, device=device)

    # 4. Инициализация модели, оптимизатора, расписания LR и EarlyStopping
    model = RuBertToxicDetector(model_name=args.model_name, num_labels=len(LABEL2ID)).to(device)
    optimizer = build_optimizer(model, lr_encoder=args.lr_encoder, lr_head=args.lr_head)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    es_mode = "min" if args.es_monitor == "val_loss" else "max"
    early_stopper = (
        EarlyStopping(
            patience=args.patience,
            threshold=args.es_threshold,
            mode=es_mode,
            verbose=True,
        )
        if args.patience > 0
        else None
    )

    # 5. Цикл обучения
    best_macro_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]", leave=False)
        for batch in progress_bar:
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    class_weights=class_weights,
                )
                loss = outputs["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= scale_before:
                scheduler.step()

            train_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / max(len(train_loader), 1)

        # Валидация
        val_metrics = evaluate_model(model, val_loader, class_weights, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            **val_metrics,
        }
        history.append(epoch_record)

        print(
            f"\n--- Эпоха {epoch}/{args.epochs} ---\n"
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f}\n"
            f"Token Macro F1: {val_metrics['token_macro_f1']:.4f} | "
            f"Token Micro F1: {val_metrics['token_micro_f1']:.4f}"
        )
        print("Per-class Token F1:")
        for cat, score in val_metrics["per_class_f1"].items():
            print(f"  - {cat:20s}: {score:.4f}")

        # Сохранение лучшего чекпоинта по Token Macro F1
        if val_metrics["token_macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["token_macro_f1"]
            best_ckpt_path = output_dir / "best_model.pt"

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model_name,
                    "max_len": args.max_len,
                    "label2id": LABEL2ID,
                    "id2label": ID2LABEL,
                    "target_categories": TARGET_CATEGORIES,
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
            tokenizer.save_pretrained(output_dir / "tokenizer")
            print(f"[Checkpoint] Новая лучшая модель сохранена в {best_ckpt_path} (Macro F1: {best_macro_f1:.4f})")

        # Проверка условия ранней остановки
        if early_stopper is not None and early_stopper.step(val_metrics[args.es_monitor]):
            print(f"[Train] Обучение остановлено досрочно на эпохе {epoch}.")
            break

    # Сохраняем историю обучения (в том числе при досрочной остановке)
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\nОбучение завершено! Лучший Token-level Macro F1 на валидации: {best_macro_f1:.4f}")


if __name__ == "__main__":
    main()