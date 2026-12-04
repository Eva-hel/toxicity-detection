import os
import gc
import json
import math
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple, Union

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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from tqdm import tqdm


# =====================================================================
# 1. КОНСТАНТЫ И СХЕМА КАТЕГОРИЙ
# =====================================================================

# Целевые категории в порядке возрастания приоритета редкости
# (используется для разрешения конфликтов спанов и стратификации фолдов)
TARGET_CATEGORIES = [
    "profanity",
    "insult",
    "derogation_mockery",
    "threat_violence",
    "hate_speech",
]

RARITY_PRIORITY = {cat: idx for idx, cat in enumerate(TARGET_CATEGORIES)}

# BIO-схема меток для основной NER-головы
LABEL2ID = {"O": 0}
for cat in TARGET_CATEGORIES:
    LABEL2ID[f"B-{cat}"] = len(LABEL2ID)
    LABEL2ID[f"I-{cat}"] = len(LABEL2ID)
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_project_root() -> Path:
    """
    Определяет корень проекта относительно расположения скрипта
    (ожидается src/model_training/train_with_cv.py).
    Если структура отличается, возвращает текущую рабочую директорию.
    """
    script_path = Path(__file__).resolve()
    if script_path.parent.name == "model_training" and script_path.parent.parent.name == "src":
        return script_path.parent.parent.parent
    return Path.cwd()


# =====================================================================
# 2. ПРЕДОБРАБОТКА, КОНКАТЕНАЦИЯ ВЫБОРОК И ГРУППИРОВКА ДЛЯ CV
# =====================================================================

def align_and_trim_span(text: str, start: int, end: int, span_text: str):
    """
    Проверяет соответствие text[start:end] и поля span.
    Если индексы съехали, ищет ближайшее точное вхождение span_text к исходному start.
    Также обрезает случайные пробелы по краям выделенного спана.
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

    substr = text[start:end]
    lead_ws = len(substr) - len(substr.lstrip())
    trail_ws = len(substr) - len(substr.rstrip())
    start += lead_ws
    end -= trail_ws

    if start >= end:
        return None

    return start, end, was_realigned


def resolve_entity_overlaps(
    spans_cat_dict: dict,
    spans_target_dict: dict,
    text: str,
) -> Tuple[List[dict], int]:
    """
    Разрешает конфликты категорий/таргетов для одинаковых (start, end)
    и частичные пересечения разных спанов.
    """
    candidate_spans = []
    for (start, end), cat_counter in spans_cat_dict.items():
        best_cat = max(
            cat_counter.keys(),
            key=lambda c: (cat_counter[c], RARITY_PRIORITY[c]),
        )
        target_counter = spans_target_dict.get((start, end), Counter())
        best_target = (
            max(target_counter.keys(), key=lambda t: (target_counter[t], t))
            if target_counter
            else None
        )
        candidate_spans.append({
            "span": text[start:end],
            "start": start,
            "end": end,
            "category": best_cat,
            "target": best_target,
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
                "target": cand["target"],
            })
        else:
            overlaps_dropped += 1

    merged_entities.sort(key=lambda x: x["start"])
    return merged_entities, overlaps_dropped


def resolve_group_id(record: dict, dedup_key: str) -> str:
    """
    Определяет идентификатор группы для StratifiedGroupKFold.
    Связанные пары (исходный токсичный комментарий и его нейтральный аналог)
    получают одинаковый group_id, поэтому гарантированно попадают в один фолд.

    Приоритет:
      1. parent_text_hash (у нейтральной аугментации совпадает с text_hash родителя)
      2. parent_id (если у родителя не было text_hash)
      3. text_hash (для оригинальных записей)
      4. id (резервный идентификатор)
      5. dedup_key
    """
    parent_hash = record.get("parent_text_hash")
    if isinstance(parent_hash, str) and parent_hash.strip():
        return f"hash:{parent_hash.strip()}"

    parent_id = record.get("parent_id")
    if parent_id is not None:
        return f"id:{parent_id}"

    text_hash = record.get("text_hash")
    if isinstance(text_hash, str) and text_hash.strip():
        return f"hash:{text_hash.strip()}"

    rec_id = record.get("id")
    if rec_id is not None:
        return f"id:{rec_id}"

    return f"text:{dedup_key}"


def load_and_concatenate_datasets(jsonl_paths: List[Path]) -> Tuple[List[dict], Dict[str, int]]:
    """
    Читает и конкатенирует train и val JSONL файлы новой разметки в единый датасет для CV.
    Выполняет валидацию/выравнивание спанов, дедупликацию по text_hash, назначает group_id
    для StratifiedGroupKFold и собирает словарь значений вспомогательного поля `target`.
    """
    stats = Counter()
    unknown_categories = Counter()
    category_counts = Counter()
    target_counts = Counter()

    records_meta = {}
    grouped_span_cats = defaultdict(lambda: defaultdict(Counter))
    grouped_span_targets = defaultdict(lambda: defaultdict(Counter))

    for path in jsonl_paths:
        if not path.exists():
            raise FileNotFoundError(f"Файл датасета не найден: {path.resolve()}")

        file_lines = 0
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                file_lines += 1
                stats["raw_lines"] += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"[{path.name}] Ошибка JSON в строке {line_num}: {exc}") from exc

                # Не делаем .strip(), чтобы не сдвигать символьные индексы start/end
                text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    stats["empty_text"] += 1
                    continue

                text_hash = record.get("text_hash")
                dedup_key = text_hash if (isinstance(text_hash, str) and text_hash.strip()) else text

                if dedup_key not in records_meta:
                    records_meta[dedup_key] = {
                        "id": record.get("id", stats["raw_lines"]),
                        "text_hash": text_hash,
                        "group_id": resolve_group_id(record, dedup_key),
                        "is_neutral_augmentation": bool(record.get("is_neutral_augmentation", False)),
                        "parent_id": record.get("parent_id"),
                        "parent_text_hash": record.get("parent_text_hash"),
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

                    grouped_span_cats[dedup_key][(start, end)][cat] += 1

                    raw_target = ent.get("target")
                    if isinstance(raw_target, str) and raw_target.strip():
                        grouped_span_targets[dedup_key][(start, end)][raw_target.strip()] += 1

        print(f"[Data] Прочитан файл {path}: {file_lines} записей")

    merged_samples = []
    group_sizes = Counter()

    for dedup_key, meta in records_meta.items():
        merged_entities, overlaps_dropped = resolve_entity_overlaps(
            grouped_span_cats[dedup_key],
            grouped_span_targets[dedup_key],
            meta["text"],
        )
        stats["overlaps_resolved"] += overlaps_dropped

        if not merged_entities:
            stats["clean_samples"] += 1
        if meta["is_neutral_augmentation"]:
            stats["neutral_augmentations"] += 1

        for ent in merged_entities:
            category_counts[ent["category"]] += 1
            if ent["target"] is not None:
                target_counts[ent["target"]] += 1

        group_sizes[meta["group_id"]] += 1
        merged_samples.append({
            "id": meta["id"],
            "text_hash": meta["text_hash"],
            "group_id": meta["group_id"],
            "is_neutral_augmentation": meta["is_neutral_augmentation"],
            "parent_id": meta["parent_id"],
            "parent_text_hash": meta["parent_text_hash"],
            "text": meta["text"],
            "entities": merged_entities,
        })

    # Динамически строим словарь меток для вспомогательной головы target
    # ID 0 ("O") соответствует нетоксичным токенам, 1..K — значениям поля target
    target2id: Dict[str, int] = {}
    if target_counts:
        target2id["O"] = 0
        for t_name in sorted(target_counts.keys()):
            if t_name != "O":
                target2id[t_name] = len(target2id)

    paired_groups = sum(1 for sz in group_sizes.values() if sz > 1)

    print(f"\n[Data:Merged] Всего прочитано строк: {stats['raw_lines']} -> уникальных семплов: {len(merged_samples)}")
    print(f"  Уникальных групп (StratifiedGroupKFold): {len(group_sizes)} (групп с парами >1 семпла: {paired_groups})")
    print(f"  Семплов без токсичных спанов (O-only): {stats['clean_samples']} (из них аугментаций: {stats['neutral_augmentations']})")
    if stats["duplicate_records_merged"]:
        print(f"  Объединено дубликатов (защита от утечки между фолдами): {stats['duplicate_records_merged']}")
    if stats["realigned_spans"]:
        print(f"  Автоматически выровнено смещений спанов: {stats['realigned_spans']}")
    if stats["invalid_spans_dropped"]:
        print(f"  Отброшено невалидных спанов: {stats['invalid_spans_dropped']}")
    if stats["overlaps_resolved"]:
        print(f"  Разрешено пересечений спанов: {stats['overlaps_resolved']}")
    if unknown_categories:
        print(f"  Пропущено неизвестных категорий: {dict(unknown_categories)}")

    print("  Распределение сущностей по категориям:")
    for cat in TARGET_CATEGORIES:
        print(f"    - {cat:20s}: {category_counts.get(cat, 0)}")

    if target2id:
        print("  Распределение вспомогательного поля `target`:")
        for t_name in sorted(target_counts.keys()):
            print(f"    - {t_name:24s}: {target_counts[t_name]}")
    else:
        print("  [WARNING] Поле `target` не обнаружено в разметке — вспомогательная голова будет отключена.")

    return merged_samples, target2id


def build_stratification_labels(
    samples: List[dict],
    groups: List[str],
    n_splits: int,
) -> List[str]:
    """
    Назначает каждому семплу страту по самой редкой токсичной категории в тексте.
    Если категория встречается менее чем в `n_splits` уникальных группах,
    переводит её в 'clean' для стабильного разбиения в StratifiedGroupKFold.
    """
    raw_labels = []
    for sample in samples:
        ents = sample.get("entities", [])
        if not ents:
            raw_labels.append("clean")
        else:
            rarest_cat = max(
                (e["category"] for e in ents),
                key=lambda c: RARITY_PRIORITY[c],
            )
            raw_labels.append(rarest_cat)

    groups_per_label = defaultdict(set)
    for lbl, grp in zip(raw_labels, groups):
        groups_per_label[lbl].add(grp)

    fallback_cats = [
        lbl for lbl, grp_set in groups_per_label.items()
        if lbl != "clean" and len(grp_set) < n_splits
    ]
    if fallback_cats:
        print(
            f"[Split] Предупреждение: категории {fallback_cats} встречаются менее чем в "
            f"{n_splits} группах — для стратификации объединены с 'clean'."
        )

    safe_labels = [
        lbl if len(groups_per_label[lbl]) >= n_splits else "clean"
        for lbl in raw_labels
    ]
    return safe_labels


# =====================================================================
# 3. ПРЕДТОКЕНИЗИРОВАННЫЙ DATASET, ДИНАМИЧЕСКИЙ ПАДДИНГ И ВЕСА КЛАССОВ
# =====================================================================

class ToxicSpanMultiTaskDataset(Dataset):
    """
    Выполняет токенизацию один раз при инициализации и хранит последовательности
    без статического паддинга. Паддинг до максимальной длины батча выполняется
    динамически в коллаторе — это значительно ускоряет обучение и экономит VRAM.
    """

    def __init__(
        self,
        samples: List[dict],
        tokenizer,
        max_len: int = 256,
        target2id: Optional[Dict[str, int]] = None,
    ):
        self.max_len = max_len
        self.target2id = target2id or {}
        self.use_target_head = len(self.target2id) > 1

        texts = [item["text"] for item in samples]
        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_offsets_mapping=True,
        )

        self.features = []
        for idx, item in enumerate(samples):
            input_ids = encodings["input_ids"][idx]
            attention_mask = encodings["attention_mask"][idx]
            offsets = encodings["offset_mapping"][idx]
            entities = item.get("entities", [])

            seq_len = len(input_ids)
            labels = [-100] * seq_len
            target_labels = [-100] * seq_len if self.use_target_head else None
            prev_ent_idx = None

            for i, (tok_start, tok_end) in enumerate(offsets):
                # Пропускаем спецтокены ([CLS], [SEP])
                if tok_start == 0 and tok_end == 0:
                    prev_ent_idx = None
                    continue

                labels[i] = LABEL2ID["O"]
                if target_labels is not None:
                    target_labels[i] = self.target2id["O"]

                matched_ent_idx = None
                for ent_idx, ent in enumerate(entities):
                    e_start, e_end, cat = ent["start"], ent["end"], ent["category"]
                    if max(tok_start, e_start) < min(tok_end, e_end):
                        if ent_idx != prev_ent_idx:
                            labels[i] = LABEL2ID[f"B-{cat}"]
                        else:
                            labels[i] = LABEL2ID[f"I-{cat}"]

                        if target_labels is not None:
                            t_val = ent.get("target")
                            target_labels[i] = self.target2id.get(t_val, -100) if t_val else -100

                        matched_ent_idx = ent_idx
                        break

                prev_ent_idx = matched_ent_idx

            feat = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            if target_labels is not None:
                feat["target_labels"] = target_labels
            self.features.append(feat)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict:
        return self.features[idx]


class DynamicPaddingCollator:
    """
    Динамический паддинг батча с выравниванием длины до кратности 8 (для Tensor Cores).
    """

    def __init__(self, pad_token_id: int, max_len: int = 256, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.max_len = max_len
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: List[dict]) -> dict:
        max_batch_len = max(len(x["input_ids"]) for x in batch)
        if self.pad_to_multiple_of > 1:
            rem = max_batch_len % self.pad_to_multiple_of
            if rem != 0:
                max_batch_len = min(self.max_len, max_batch_len + (self.pad_to_multiple_of - rem))

        batch_size = len(batch)
        input_ids = torch.full((batch_size, max_batch_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_batch_len), dtype=torch.long)
        labels = torch.full((batch_size, max_batch_len), -100, dtype=torch.long)

        has_target = "target_labels" in batch[0]
        target_labels = (
            torch.full((batch_size, max_batch_len), -100, dtype=torch.long)
            if has_target
            else None
        )

        for row_idx, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[row_idx, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row_idx, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[row_idx, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            if target_labels is not None:
                target_labels[row_idx, :seq_len] = torch.tensor(item["target_labels"], dtype=torch.long)

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if target_labels is not None:
            out["target_labels"] = target_labels
        return out


def compute_damped_class_weights(
    dataset: ToxicSpanMultiTaskDataset,
    label_key: str,
    label2id: Dict[str, int],
    power: float = 0.25,
    o_weight: float = 0.5,
    max_weight: float = 6.0,
    device: Union[torch.device, str] = "cuda",
    verbose: bool = True,
    title: str = "NER",
) -> torch.Tensor:
    """
    Считает сглаженные веса классов по частоте токенов в тренировочном фолде.
    """
    counts = Counter()
    for feat in dataset.features:
        for lbl in feat[label_key]:
            if lbl != -100:
                counts[lbl] += 1

    num_classes = len(label2id)
    total_tokens = max(sum(counts.values()), 1)
    weights = torch.ones(num_classes, dtype=torch.float32)

    for lbl_id in range(num_classes):
        c = max(counts.get(lbl_id, 1), 1)
        weights[lbl_id] = (total_tokens / c) ** power

    o_id = label2id["O"]
    weights = weights / weights[o_id] * o_weight
    weights = torch.clamp(weights, min=0.25, max=max_weight)

    if verbose:
        id2label = {v: k for k, v in label2id.items()}
        print(f"  [Weights:{title}] Веса классов (power={power}, o_weight={o_weight}):")
        for lbl_id, w in enumerate(weights.tolist()):
            print(f"    {id2label[lbl_id]:24s}: weight={w:.3f} (tokens={counts.get(lbl_id, 0)})")

    return weights.to(device)


# =====================================================================
# 4. АРХИТЕКТУРА МОДЕЛИ С ВСПОМОГАТЕЛЬНОЙ ГОЛОВОЙ (MULTI-TASK)
# =====================================================================

class RuBertToxicDetector(nn.Module):
    """
    RuBERT с взвешенным пулингом последних слоёв, Multi-Sample Dropout и
    опциональной вспомогательной головой `target_classifier` для Multi-Task Learning.

    На инференсе (когда labels=None) выход модели полностью
    совпадает со стандартной версией: {"loss": None, "logits": logits}.
    """

    def __init__(
        self,
        model_name: str = "DeepPavlov/rubert-base-cased",
        num_labels: int = len(LABEL2ID),
        num_layers_pool: int = 4,
        num_target_labels: int = 0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
        self.rubert = AutoModel.from_pretrained(model_name, config=self.config)

        if gradient_checkpointing and hasattr(self.rubert, "gradient_checkpointing_enable"):
            try:
                self.rubert.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.rubert.gradient_checkpointing_enable()

        self.num_layers_pool = num_layers_pool
        self.layer_weights = nn.Parameter(torch.ones(num_layers_pool))

        # Multi-Sample Dropout (5 параллельных веток)
        self.dropouts = nn.ModuleList([nn.Dropout(0.2) for _ in range(5)])
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

        # Вспомогательная голова для предсказания поля `target` (используется только при обучении)
        self.num_target_labels = num_target_labels
        self.target_classifier = (
            nn.Linear(self.config.hidden_size, num_target_labels)
            if num_target_labels > 1
            else None
        )

    def get_inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Возвращает state_dict без весов вспомогательной головы `target_classifier`.
        Это гарантирует 100% совместимость со скриптом `src/model_training/inference.py`
        при загрузке с `strict=True`.
        """
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("target_classifier.")
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
        target_class_weights: Optional[torch.Tensor] = None,
        aux_loss_weight: float = 0.3,
    ) -> dict:
        outputs = self.rubert(input_ids=input_ids, attention_mask=attention_mask)
        top_hidden_states = outputs.hidden_states[-self.num_layers_pool:]

        # Взвешенная агрегация последних слоёв
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        stacked = torch.stack(top_hidden_states, dim=0)
        pooled_output = torch.sum(weights * stacked, dim=0)

        # Общие Multi-Sample Dropout представления для основной и вспомогательной голов
        dropped_states = [drop(pooled_output) for drop in self.dropouts]

        # Основная голова NER
        logits = torch.mean(
            torch.stack([self.classifier(h) for h in dropped_states], dim=0),
            dim=0,
        )

        # Инференс-режим: возвращаем строго прежний формат без вычисления aux-головы
        if labels is None:
            return {"loss": None, "logits": logits}

        ner_loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
        ner_loss = ner_loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        total_loss = ner_loss
        aux_loss = None

        # Вспомогательная голова `target` (Multi-Task Learning во время обучения)
        if (
            self.target_classifier is not None
            and target_labels is not None
            and aux_loss_weight > 0.0
            and torch.any(target_labels != -100)
        ):
            target_logits = torch.mean(
                torch.stack([self.target_classifier(h) for h in dropped_states], dim=0),
                dim=0,
            )
            aux_loss_fn = nn.CrossEntropyLoss(weight=target_class_weights, ignore_index=-100)
            aux_loss = aux_loss_fn(
                target_logits.view(-1, target_logits.shape[-1]),
                target_labels.view(-1),
            )
            total_loss = ner_loss + aux_loss_weight * aux_loss

        return {
            "loss": total_loss,
            "ner_loss": ner_loss,
            "aux_loss": aux_loss,
            "logits": logits,
        }


# =====================================================================
# 5. EARLY STOPPING, ВАЛИДАЦИЯ И ОПТИМИЗАТОР
# =====================================================================

class EarlyStopping:
    """
    Отслеживает валидационную метрику и сигнализирует об остановке обучения,
    если значимого улучшения (> threshold) не было в течение `patience` эпох подряд.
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

        self.best_score: Optional[float] = None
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
                    f"  [EarlyStopping] Нет значимого улучшения ({self.mode}, threshold={self.threshold}): "
                    f"{self.counter}/{self.patience} (лучший: {best_str})"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("  [EarlyStopping] Лимит ожидания исчерпан. Останавливаем фолд.")

        return self.early_stop


def evaluate_model(
    model: RuBertToxicDetector,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> dict:
    """
    Оценивает основную NER-голову на валидационном фолде.
    Вспомогательная голова при валидации не участвует в расчёте целевых метрик и val_loss.
    """
    model.eval()
    total_loss = 0.0
    flat_preds = []
    flat_labels = []

    use_amp = (device.type == "cuda") and (amp_dtype is not None)

    with torch.inference_mode():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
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
        "val_loss": float(avg_loss),
        "token_macro_f1": float(macro_f1),
        "token_micro_f1": float(micro_f1),
        "per_class_f1": per_class_f1,
    }


def build_optimizer(
    model: RuBertToxicDetector,
    lr_encoder: float = 2.5e-5,
    lr_head: float = 2e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")

    encoder_params_decay = [
        p for n, p in model.rubert.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    encoder_params_no_decay = [
        p for n, p in model.rubert.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)
    ]

    head_named = [("layer_weights", model.layer_weights)]
    head_named += [(f"classifier.{n}", p) for n, p in model.classifier.named_parameters()]
    if model.target_classifier is not None:
        head_named += [(f"target_classifier.{n}", p) for n, p in model.target_classifier.named_parameters()]

    head_params_decay = [
        p for n, p in head_named if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    head_params_no_decay = [
        p for n, p in head_named if p.requires_grad and any(nd in n for nd in no_decay)
    ]

    optimizer_grouped_parameters = [
        {"params": encoder_params_decay, "lr": lr_encoder, "weight_decay": weight_decay},
        {"params": encoder_params_no_decay, "lr": lr_encoder, "weight_decay": 0.0},
        {"params": head_params_decay, "lr": lr_head, "weight_decay": weight_decay},
        {"params": head_params_no_decay, "lr": lr_head, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optimizer_grouped_parameters)


def select_amp_config(device: torch.device, amp_dtype_arg: str) -> Tuple[Optional[torch.dtype], bool]:
    """
    Выбирает оптимальный режим смешанной точности:
    - bf16 на GPU с аппаратной поддержкой (быстрее и стабильнее, без GradScaler);
    - fp16 + GradScaler на более старых CUDA GPU;
    - fp32 на CPU или при --amp_dtype fp32.
    """
    if device.type != "cuda" or amp_dtype_arg == "fp32":
        return None, False

    if amp_dtype_arg == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        print("[AMP] bf16 не поддерживается на этом GPU, переключаемся на fp16.")
        return torch.float16, True

    if amp_dtype_arg == "fp16":
        return torch.float16, True

    # auto
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def cleanup_memory() -> None:
    """Освобождает RAM и VRAM между фолдами кросс-валидации."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# =====================================================================
# 6. ОБУЧЕНИЕ ОДНОГО ФОЛДА
# =====================================================================

def train_single_fold(
    fold_idx: int,
    train_samples: List[dict],
    val_samples: List[dict],
    tokenizer,
    target2id: Dict[str, int],
    folds_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    use_grad_scaler: bool,
) -> dict:
    train_groups = {s["group_id"] for s in train_samples}
    val_groups = {s["group_id"] for s in val_samples}
    leaked_groups = train_groups & val_groups
    if leaked_groups:
        raise RuntimeError(
            f"[Fold {fold_idx}] Обнаружена утечка групп между train и val: {len(leaked_groups)} групп!"
        )

    print(f"\n{'=' * 70}")
    print(
        f"ФОЛД {fold_idx}/{args.n_splits} | "
        f"Train: {len(train_samples)} ({len(train_groups)} групп) | "
        f"Val: {len(val_samples)} ({len(val_groups)} групп)"
    )
    print(f"{'=' * 70}")

    # Фиксируем seed на каждый фолд для воспроизводимости
    seed_everything(args.seed + fold_idx)

    train_dataset = ToxicSpanMultiTaskDataset(
        train_samples, tokenizer, max_len=args.max_len, target2id=target2id
    )
    val_dataset = ToxicSpanMultiTaskDataset(
        val_samples, tokenizer, max_len=args.max_len, target2id=target2id
    )

    collator = DynamicPaddingCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_len=args.max_len,
        pad_to_multiple_of=8,
    )

    loader_kwargs = {
        "collate_fn": collator,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.num_workers > 0),
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    # Расчет весов классов по тренировочной части текущего фолда
    ner_class_weights = compute_damped_class_weights(
        train_dataset,
        label_key="labels",
        label2id=LABEL2ID,
        power=args.class_weight_power,
        o_weight=args.o_weight,
        device=device,
        verbose=(fold_idx == 1),
        title="NER",
    )

    use_target_head = len(target2id) > 1 and args.aux_loss_weight > 0.0
    target_class_weights = (
        compute_damped_class_weights(
            train_dataset,
            label_key="target_labels",
            label2id=target2id,
            power=args.class_weight_power,
            o_weight=args.o_weight,
            device=device,
            verbose=(fold_idx == 1),
            title="Target",
        )
        if use_target_head
        else None
    )

    model = RuBertToxicDetector(
        model_name=args.model_name,
        num_labels=len(LABEL2ID),
        num_target_labels=len(target2id) if use_target_head else 0,
        gradient_checkpointing=args.gradient_checkpointing,
    ).to(device)

    optimizer = build_optimizer(model, lr_encoder=args.lr_encoder, lr_head=args.lr_head)

    grad_accum = max(1, args.grad_accum_steps)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    use_amp = (device.type == "cuda") and (amp_dtype is not None)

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

    fold_ckpt_path = folds_dir / f"fold_{fold_idx}_best.pt"
    best_macro_f1 = -1.0
    best_epoch = 0
    best_val_metrics = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_ner_loss = 0.0
        total_aux_loss = 0.0
        aux_batches = 0

        optimizer.zero_grad(set_to_none=True)
        num_batches = len(train_loader)
        progress_bar = tqdm(
            train_loader,
            desc=f"Fold {fold_idx} | Epoch {epoch}/{args.epochs} [Train]",
            leave=False,
        )

        for step_idx, batch in enumerate(progress_bar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            target_labels = (
                batch["target_labels"].to(device, non_blocking=True)
                if use_target_head and "target_labels" in batch
                else None
            )

            # Корректный делитель для последнего неполного окна gradient accumulation
            rem_batches = num_batches - ((step_idx - 1) // grad_accum) * grad_accum
            denom = min(grad_accum, rem_batches)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    class_weights=ner_class_weights,
                    target_labels=target_labels,
                    target_class_weights=target_class_weights,
                    aux_loss_weight=args.aux_loss_weight,
                )
                loss = outputs["loss"]
                scaled_loss = loss / denom

            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            total_train_loss += loss.item()
            total_ner_loss += outputs["ner_loss"].item()
            if outputs["aux_loss"] is not None:
                total_aux_loss += outputs["aux_loss"].item()
                aux_batches += 1

            is_step_boundary = (step_idx % grad_accum == 0) or (step_idx == num_batches)
            if is_step_boundary:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = total_train_loss / max(num_batches, 1)
        avg_ner_loss = total_ner_loss / max(num_batches, 1)
        avg_aux_loss = (total_aux_loss / aux_batches) if aux_batches > 0 else 0.0

        val_metrics = evaluate_model(model, val_loader, ner_class_weights, device, amp_dtype)

        epoch_record = {
            "epoch": epoch,
            "train_total_loss": float(avg_train_loss),
            "train_ner_loss": float(avg_ner_loss),
            "train_aux_loss": float(avg_aux_loss),
            **val_metrics,
        }
        history.append(epoch_record)

        print(
            f"\n[Fold {fold_idx} | Epoch {epoch}/{args.epochs}] "
            f"Train Loss: {avg_train_loss:.4f} (NER: {avg_ner_loss:.4f}, Aux: {avg_aux_loss:.4f}) | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Token Macro F1: {val_metrics['token_macro_f1']:.4f} | "
            f"Token Micro F1: {val_metrics['token_micro_f1']:.4f}"
        )
        per_cls_str = ", ".join(f"{c}={s:.4f}" for c, s in val_metrics["per_class_f1"].items())
        print(f"  Per-class F1: {per_cls_str}")

        # Сохраняем лучший чекпоинт текущего фолда (сразу в inference-ready формате без aux-головы)
        if val_metrics["token_macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["token_macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics

            torch.save(
                {
                    "fold": fold_idx,
                    "epoch": epoch,
                    "model_state_dict": model.get_inference_state_dict(),
                    "model_name": args.model_name,
                    "max_len": args.max_len,
                    "label2id": LABEL2ID,
                    "id2label": ID2LABEL,
                    "target_categories": TARGET_CATEGORIES,
                    "val_metrics": val_metrics,
                },
                fold_ckpt_path,
            )
            print(
                f"  [Checkpoint] Обновлён лучший чекпоинт фолда {fold_idx}: "
                f"{fold_ckpt_path.name} (Macro F1: {best_macro_f1:.4f})"
            )

        if early_stopper is not None and early_stopper.step(val_metrics[args.es_monitor]):
            print(f"  [Fold {fold_idx}] Обучение остановлено досрочно на эпохе {epoch}.")
            break

    # Явное освобождение VRAM и RAM перед следующим фолдом
    del model, optimizer, scheduler, scaler, train_loader, val_loader, train_dataset, val_dataset
    del ner_class_weights, target_class_weights
    cleanup_memory()

    return {
        "fold": fold_idx,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "best_epoch": best_epoch,
        "best_token_macro_f1": float(best_macro_f1),
        "best_val_metrics": best_val_metrics,
        "checkpoint_path": str(fold_ckpt_path),
        "history": history,
    }


# =====================================================================
# 7. ОСНОВНОЙ ПАЙПЛАЙН КРОСС-ВАЛИДАЦИИ (STRATIFIED GROUP K-FOLD)
# =====================================================================

def main():
    project_root = resolve_project_root()

    parser = argparse.ArgumentParser(
        description="5-Fold StratifiedGroupKFold CV обучение RuBERT для NER токсичных спанов с aux-головой target"
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default=str(project_root / "data" / "train.jsonl"),
        help="Путь к тренировочному JSONL файлу",
    )
    parser.add_argument(
        "--val_path",
        type=str,
        default=str(project_root / "data" / "val.jsonl"),
        help="Путь к валидационному JSONL файлу (можно передать пустую строку, если датасет уже в одном файле)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(project_root / "models" / "rubert_toxic_detector_cv"),
        help="Новая директория в models/ для промежуточных и итоговых весов модели",
    )
    parser.add_argument("--model_name", type=str, default="DeepPavlov/rubert-base-cased")
    parser.add_argument("--n_splits", type=int, default=5, help="Количество фолдов кросс-валидации")
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=64,
        help="Размер батча на валидации (больше за счёт отсутствия градиентов)",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Число шагов накопления градиента для снижения расхода VRAM",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr_encoder", type=float, default=2.5e-5)
    parser.add_argument("--lr_head", type=float, default=2e-4)
    parser.add_argument(
        "--aux_loss_weight",
        type=float,
        default=0.3,
        help="Вес вспомогательного лосса головы `target` (0 — отключить multi-task)",
    )
    parser.add_argument(
        "--o_weight",
        type=float,
        default=0.5,
        help="Базовый вес класса 'O' в CrossEntropyLoss (выше -> меньше ложных срабатываний)",
    )
    parser.add_argument(
        "--class_weight_power",
        type=float,
        default=0.25,
        help="Степень сглаживания весов классов (ниже -> мягче перевес редких классов)",
    )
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
        help="Минимальное изменение метрики, считающееся улучшением",
    )
    parser.add_argument(
        "--es_monitor",
        type=str,
        choices=["val_loss", "token_macro_f1"],
        default="val_loss",
        help="Метрика валидации для EarlyStopping",
    )
    parser.add_argument(
        "--amp_dtype",
        type=str,
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Режим смешанной точности (auto выбирает bf16 при поддержке GPU, иначе fp16)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Включить gradient checkpointing для дополнительной экономии VRAM",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Количество воркеров DataLoader (на Linux можно указать 2-4)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_splits < 2:
        raise ValueError("Параметр --n_splits должен быть >= 2.")
    if args.patience < 0:
        raise ValueError("Параметр --patience не может быть отрицательным.")

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_grad_scaler = select_amp_config(device, args.amp_dtype)

    if device.type == "cuda":
        # Включаем TF32 на Ampere+ GPU для ускорения матричных операций
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype or 'fp32'}")
    else:
        print("[Device] Используется CPU")

    output_dir = Path(args.output_dir)
    folds_dir = output_dir / "folds"
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка и конкатенация train + val в единую выборку
    input_paths = [Path(args.train_path)]
    if args.val_path and args.val_path.strip():
        input_paths.append(Path(args.val_path))

    all_samples, target2id = load_and_concatenate_datasets(input_paths)

    merged_dataset_path = output_dir / "processed_cv_dataset.jsonl"
    with open(merged_dataset_path, "w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"[Data] Объединённый датасет для CV сохранён в: {merged_dataset_path}")

    # 2. Инициализация токенизатора (один на все фолды)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    # 3. Групповое стратифицированное разбиение на K фолдов (без утечки пар toxic/neutral)
    groups = [s["group_id"] for s in all_samples]
    unique_groups_count = len(set(groups))
    if unique_groups_count < args.n_splits:
        raise ValueError(
            f"Уникальных групп ({unique_groups_count}) меньше, чем число фолдов ({args.n_splits})."
        )

    strat_labels = build_stratification_labels(all_samples, groups=groups, n_splits=args.n_splits)
    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    fold_results = []
    for fold_idx, (train_indices, val_indices) in enumerate(
        sgkf.split(all_samples, strat_labels, groups=groups),
        start=1,
    ):
        fold_train_samples = [all_samples[i] for i in train_indices]
        fold_val_samples = [all_samples[i] for i in val_indices]

        fold_summary = train_single_fold(
            fold_idx=fold_idx,
            train_samples=fold_train_samples,
            val_samples=fold_val_samples,
            tokenizer=tokenizer,
            target2id=target2id,
            folds_dir=folds_dir,
            args=args,
            device=device,
            amp_dtype=amp_dtype,
            use_grad_scaler=use_grad_scaler,
        )
        fold_results.append(fold_summary)

    # 4. Агрегация результатов кросс-валидации
    macro_f1_scores = [r["best_token_macro_f1"] for r in fold_results]
    micro_f1_scores = [r["best_val_metrics"]["token_micro_f1"] for r in fold_results]
    val_losses = [r["best_val_metrics"]["val_loss"] for r in fold_results]

    mean_macro_f1 = float(np.mean(macro_f1_scores))
    std_macro_f1 = float(np.std(macro_f1_scores, ddof=0))
    mean_micro_f1 = float(np.mean(micro_f1_scores))
    std_micro_f1 = float(np.std(micro_f1_scores, ddof=0))
    mean_val_loss = float(np.mean(val_losses))
    std_val_loss = float(np.std(val_losses, ddof=0))

    per_class_cv_stats = {}
    for cat in TARGET_CATEGORIES:
        cat_scores = [r["best_val_metrics"]["per_class_f1"][cat] for r in fold_results]
        per_class_cv_stats[cat] = {
            "mean": float(np.mean(cat_scores)),
            "std": float(np.std(cat_scores, ddof=0)),
            "per_fold": cat_scores,
        }

    # 5. Выбор лучшей модели среди всех фолдов и очистка остальных весов
    best_fold_result = max(fold_results, key=lambda r: r["best_token_macro_f1"])
    best_fold_num = best_fold_result["fold"]
    best_fold_ckpt = Path(best_fold_result["checkpoint_path"])
    final_ckpt_path = output_dir / "final_model.pt"

    cv_summary = {
        "cv_strategy": "StratifiedGroupKFold",
        "n_splits": args.n_splits,
        "total_samples": len(all_samples),
        "unique_groups": unique_groups_count,
        "target_metric": "token_macro_f1",
        "token_macro_f1_mean": mean_macro_f1,
        "token_macro_f1_std": std_macro_f1,
        "token_micro_f1_mean": mean_micro_f1,
        "token_micro_f1_std": std_micro_f1,
        "val_loss_mean": mean_val_loss,
        "val_loss_std": std_val_loss,
        "per_fold_token_macro_f1": {
            f"fold_{r['fold']}": r["best_token_macro_f1"] for r in fold_results
        },
        "per_class_f1": per_class_cv_stats,
        "best_fold": best_fold_num,
        "best_fold_token_macro_f1": best_fold_result["best_token_macro_f1"],
        "aux_target_classes": list(target2id.keys()),
        "aux_loss_weight": args.aux_loss_weight,
        "o_weight": args.o_weight,
        "class_weight_power": args.class_weight_power,
    }

    # Переносим веса победившего фолда в итоговый best_model.pt с добавлением cv_summary
    best_payload = torch.load(best_fold_ckpt, map_location="cpu", weights_only=False)
    best_payload["cv_summary"] = cv_summary
    torch.save(best_payload, final_ckpt_path)

    # Сохраняем токенизатор рядом с итоговой моделью
    tokenizer.save_pretrained(output_dir / "tokenizer")

    # Удаляем промежуточные веса всех фолдов, чтобы осталась только одна лучшая модель
    for r in fold_results:
        ckpt_file = Path(r["checkpoint_path"])
        if ckpt_file.exists():
            ckpt_file.unlink()
    if folds_dir.exists():
        shutil.rmtree(folds_dir, ignore_errors=True)

    # 6. Сохранение полного отчёта CV
    cv_report = {
        "config": vars(args),
        "summary": cv_summary,
        "folds": [
            {
                "fold": r["fold"],
                "train_size": r["train_size"],
                "val_size": r["val_size"],
                "train_groups": r["train_groups"],
                "val_groups": r["val_groups"],
                "best_epoch": r["best_epoch"],
                "best_token_macro_f1": r["best_token_macro_f1"],
                "best_val_metrics": r["best_val_metrics"],
                "history": r["history"],
            }
            for r in fold_results
        ],
    }
    cv_report_path = output_dir / "cv_results.json"
    with open(cv_report_path, "w", encoding="utf-8") as f:
        json.dump(cv_report, f, ensure_ascii=False, indent=2)

    # 7. Итоговый лог в консоль
    print(f"\n{'=' * 70}")
    print(f"РЕЗУЛЬТАТЫ {args.n_splits}-FOLD STRATIFIED GROUP CROSS-VALIDATION")
    print(f"{'=' * 70}")
    for r in fold_results:
        marker = " <-- BEST" if r["fold"] == best_fold_num else ""
        print(
            f"  Fold {r['fold']}: Token Macro F1 = {r['best_token_macro_f1']:.4f} "
            f"(Micro F1 = {r['best_val_metrics']['token_micro_f1']:.4f}, "
            f"Val Loss = {r['best_val_metrics']['val_loss']:.4f}, "
            f"Best Epoch = {r['best_epoch']}){marker}"
        )
    print("-" * 70)
    print(f"  Token Macro F1 (Mean ± Std): {mean_macro_f1:.4f} ± {std_macro_f1:.4f}")
    print(f"  Token Micro F1 (Mean ± Std): {mean_micro_f1:.4f} ± {std_micro_f1:.4f}")
    print(f"  Val Loss       (Mean ± Std): {mean_val_loss:.4f} ± {std_val_loss:.4f}")
    print("\n  Per-class Token F1 (Mean ± Std):")
    for cat in TARGET_CATEGORIES:
        st = per_class_cv_stats[cat]
        print(f"    - {cat:20s}: {st['mean']:.4f} ± {st['std']:.4f}")
    print(f"{'=' * 70}")
    print(f"[Saved] Итоговая лучшая модель (Fold {best_fold_num}): {final_ckpt_path}")
    print(f"[Saved] Токенизатор: {output_dir / 'tokenizer'}")
    print(f"[Saved] Лог кросс-валидации: {cv_report_path}")


if __name__ == "__main__":
    main()