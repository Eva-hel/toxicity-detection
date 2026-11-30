import re
import json
import random
import hashlib
import argparse
from pathlib import Path
from collections import Counter
from typing import List, Optional


def make_text_hash(text: str) -> str:
    """Генерирует 16-символьный hex-хэш, совместимый с форматом text_hash в разметке."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def normalize_spaces(text: str) -> str:
    """Убирает лишние пробелы по краям и схлопывает двойные/множественные пробелы."""
    return re.sub(r"\s+", " ", text).strip()


def canonical_key(text: str) -> str:
    """Ключ для проверки дубликатов без учёта регистра и лишних пробелов."""
    return normalize_spaces(text).lower()


def select_neutral_candidates(
    neutral_refs: List[str],
    existing_keys: set,
    max_per_sample: int = 1,
    normalize_ws: bool = True,
    selection: str = "cleanest",
    rng: Optional[random.Random] = None,
) -> List[str]:
    """
    Отбирает до `max_per_sample` валидных нейтральных перефразировок,
    исключая пустые строки и совпадения с уже существующими текстами.
    """
    valid = []
    seen_local = set()

    for raw_ref in neutral_refs:
        if not isinstance(raw_ref, str) or not raw_ref.strip():
            continue

        has_double_space = "  " in raw_ref.strip()
        cleaned = normalize_spaces(raw_ref) if normalize_ws else raw_ref.strip()
        if not cleaned:
            continue

        key = canonical_key(cleaned)
        if key in existing_keys or key in seen_local:
            continue

        seen_local.add(key)
        valid.append((cleaned, has_double_space))

    if not valid:
        return []

    if selection == "random" and rng is not None:
        rng.shuffle(valid)
    elif selection == "cleanest":
        # Сначала перефразировки без артефактов двойного пробела, далее — по исходному порядку
        valid.sort(key=lambda item: item[1])

    return [text for text, _ in valid[:max_per_sample]]


def augment_jsonl_with_neutrals(
    input_path: Path,
    output_path: Path,
    max_neutrals_per_sample: int = 1,
    normalize_ws: bool = True,
    selection: str = "cleanest",
    shuffle: bool = False,
    seed: int = 42,
) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {input_path.resolve()}")

    rng = random.Random(seed)
    stats = Counter()

    original_records = []
    existing_keys = set()
    existing_hashes = set()
    max_id = 0

    # 1. Читаем все исходные записи и собираем существующие тексты/ID
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ошибка JSON в строке {line_num}: {exc}") from exc

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                stats["skipped_empty_original"] += 1
                continue

            original_records.append(record)
            existing_keys.add(canonical_key(text))

            rec_hash = record.get("text_hash")
            if isinstance(rec_hash, str) and rec_hash:
                existing_hashes.add(rec_hash)

            rec_id = record.get("id")
            if isinstance(rec_id, int) and rec_id > max_id:
                max_id = rec_id

    stats["original_samples"] = len(original_records)

    # 2. Генерируем самостоятельные нейтральные семплы с пустой разметкой
    neutral_records = []
    next_id = max_id + 1

    for record in original_records:
        neutral_refs = record.get("neutral_references") or []
        if not isinstance(neutral_refs, list) or not neutral_refs:
            stats["missing_neutral_references"] += 1
            continue

        chosen_neutrals = select_neutral_candidates(
            neutral_refs=neutral_refs,
            existing_keys=existing_keys,
            max_per_sample=max_neutrals_per_sample,
            normalize_ws=normalize_ws,
            selection=selection,
            rng=rng,
        )

        if not chosen_neutrals:
            stats["skipped_duplicate_or_identical"] += 1
            continue

        for neutral_text in chosen_neutrals:
            key = canonical_key(neutral_text)
            neutral_hash = make_text_hash(neutral_text)

            # На случай маловероятной коллизии 16-символьного хэша
            if neutral_hash in existing_hashes:
                neutral_hash = make_text_hash(f"{neutral_text}::{next_id}")

            existing_keys.add(key)
            existing_hashes.add(neutral_hash)

            neutral_record = {
                "id": next_id,
                "text_hash": neutral_hash,
                "source_ids": record.get("source_ids", []),
                "text": neutral_text,
                "neutral_references": [],
                "diff_candidates": [],
                "entities": [],
                "is_neutral_augmentation": True,
                "parent_id": record.get("id"),
                "parent_text_hash": record.get("text_hash"),
            }
            neutral_records.append(neutral_record)
            next_id += 1
            stats["added_neutral_samples"] += 1

    # 3. Объединяем и сохраняем результат
    combined_records = original_records + neutral_records
    if shuffle:
        rng.shuffle(combined_records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in combined_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[Done] Входной файл:  {input_path}")
    print(f"[Done] Выходной файл: {output_path}")
    print(f"  Исходных семплов:                      {stats['original_samples']}")
    print(f"  Добавлено нейтральных семплов (O-only): {stats['added_neutral_samples']}")
    print(f"  Итого семплов в новом датасете:        {len(combined_records)}")
    if stats["missing_neutral_references"]:
        print(f"  Без neutral_references:                {stats['missing_neutral_references']}")
    if stats["skipped_duplicate_or_identical"]:
        print(f"  Пропущено (дубликат/совпал с text):    {stats['skipped_duplicate_or_identical']}")


def main():
    parser = argparse.ArgumentParser(
        description="Удвоение JSONL-датасета нейтральными комментариями с пустой разметкой entities=[]"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Путь к исходному JSONL файлу",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Путь к итоговому JSONL файлу",
    )
    parser.add_argument(
        "--max_neutrals_per_sample",
        type=int,
        default=1,
        help="Сколько нейтральных аналогов добавлять на один исходный пример (1 = удвоение выборки)",
    )
    parser.add_argument(
        "--selection",
        type=str,
        choices=["cleanest", "first", "random"],
        default="cleanest",
        help="Стратегия выбора, если в neutral_references несколько вариантов",
    )
    parser.add_argument(
        "--no_normalize_spaces",
        action="store_true",
        help="Отключить схлопывание двойных пробелов в нейтральных текстах",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Перемешать итоговые записи перед сохранением",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    augment_jsonl_with_neutrals(
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        max_neutrals_per_sample=args.max_neutrals_per_sample,
        normalize_ws=not args.no_normalize_spaces,
        selection=args.selection,
        shuffle=args.shuffle,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()