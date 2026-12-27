
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

CLASSES = {0: "NORMAL", 1: "PNEUMONIA"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Settings:
    image_size: int
    levels: int
    contrast: str

    def short_name(self) -> str:
        return f"{self.image_size}px_{self.levels}levels_{self.contrast}"


CANDIDATES = [
    Settings(64, 16, "equalize"), 
    Settings(48, 16, "equalize"),
    Settings(96, 16, "equalize"),
    Settings(64, 8, "equalize"),
    Settings(64, 32, "equalize"),
    Settings(64, 16, "none"),
    Settings(64, 16, "clahe"),
]


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Корректный подбор NCD-параметров по валидации")
    parser.add_argument("--data", type=Path, help="Путь к chest_xray или родительскому каталогу")
    parser.add_argument("--max-train-per-class", type=int, default=0,
                        help="Сколько train снимков брать на класс (0 = все)")
    parser.add_argument("--validation-per-class", type=int, default=150,
                        help="Сколько train снимков оставить на валидацию для класса")
    parser.add_argument("--refs-per-class", type=int, default=150,
                        help="Не более N эталонов на класс (0 = все оставшиеся)")
    parser.add_argument("--max-test-per-class", type=int, default=0,
                        help="0 = вся независимая test выборка (рекомендуется)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zstd-level", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("ncd_tuning_results"))
    return parser.parse_args()


def find_root(raw: Path | None) -> Path:
    if raw is None:
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError("Задайте --data или установите kagglehub") from exc
        raw = Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia"))
    root = raw.expanduser().resolve()
    for candidate in (root, root / "chest_xray", root / "chest_xray" / "chest_xray"):
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise FileNotFoundError(f"Не найдены папки train и test относительно {root}")


def get_file_list(root: Path, split: str, label: int, limit: int, seed: int) -> list[Sample]:
    folder = root / split / CLASSES[label]
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    if not paths:
        raise ValueError(f"Нет снимков: {folder}")
    random.Random(seed + 10000 * label + (1 if split == "test" else 0)).shuffle(paths)
    if limit > 0:
        paths = paths[:limit]
    return [Sample(path, label) for path in paths]


def make_splits(args, root):
    refs, validation, test = [], [], []
    for label in (0, 1):
        train = get_file_list(root, "train", label, args.max_train_per_class, args.seed)
        if len(train) < args.validation_per_class + 2:
            raise ValueError(f"Для класса {CLASSES[label]} нужно хотя бы "
                             f"{args.validation_per_class + 2} обучающих снимка")
        validation.extend(train[:args.validation_per_class])
        available_refs = train[args.validation_per_class:]
        if args.refs_per_class > 0:
            available_refs = available_refs[:args.refs_per_class]
        refs.extend(available_refs)
        test.extend(get_file_list(root, "test", label, args.max_test_per_class, args.seed))
    return refs, validation, test


def preprocess(img: np.ndarray, cfg: Settings) -> bytes:
    img = cv2.resize(img, (cfg.image_size, cfg.image_size), interpolation=cv2.INTER_AREA)
    if cfg.contrast == "equalize":
        img = cv2.equalizeHist(img)
    elif cfg.contrast == "clahe":
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    step = 256 // cfg.levels
    img = (img // step).astype(np.uint8)
    return img.tobytes()


def load_payloads(samples: list[Sample], cfg: Settings, title: str):
    result = []
    for sample in tqdm(samples, desc=f"{title}: {cfg.short_name()}", leave=False):
        img = cv2.imread(str(sample.path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Не удалось прочитать снимок {sample.path}")
        result.append(preprocess(img, cfg))
    return result


def distances_to_classes(query_payloads, refs: list[Sample], ref_payloads,
                         compressor, title: str):
    """Для каждого запроса сохраняем отсортированные значения NCD в двух классах."""
    ref_comp_sizes = [len(compressor.compress(data)) for data in ref_payloads]
    indices = {lab: [i for i, s in enumerate(refs) if s.label == lab] for lab in (0, 1)}
    if not indices[0] or not indices[1]:
        raise ValueError("Нет эталонов хотя бы одного класса")
    answer = []
    for payload in tqdm(query_payloads, desc=title, leave=False):
        cx = len(compressor.compress(payload))
        scores = {}
        for lab in (0, 1):
            ncd_list = []
            for i in indices[lab]:
                cy = ref_comp_sizes[i]
                cxy = len(compressor.compress(payload + ref_payloads[i]))
                ncd_list.append((cxy - min(cx, cy)) / max(cx, cy))
            scores[lab] = sorted(ncd_list)
        answer.append(scores)
    return answer


def diffs_for_k(distance_lists, k: int) -> list[float]:
    result = []
    for distances in distance_lists:
        n0 = min(k, len(distances[0]))
        n1 = min(k, len(distances[1]))
        d0 = float(np.mean(distances[0][:n0]))
        d1 = float(np.mean(distances[1][:n1]))
        result.append(d1 - d0)
    return result


def find_threshold(y_true, diffs) -> tuple[float, float, float]:
    values = sorted(set(diffs))
    candidates = [values[0] - 1e-6]
    candidates += [(a + b) / 2 for a, b in zip(values, values[1:])]
    candidates += [values[-1] + 1e-6, 0.0]  # исходное правило d1 <= d0
    scored = []
    for threshold in candidates:
        pred = [int(d <= threshold) for d in diffs]
        balanced = balanced_accuracy_score(y_true, pred)
        accuracy = accuracy_score(y_true, pred)
        scored.append((float(balanced), float(accuracy), -abs(threshold), float(threshold)))
    balanced, accuracy, _, threshold = max(scored)
    return threshold, balanced, accuracy


def evaluate(y_true, differences, threshold: float) -> tuple[list[int], dict]:
    preds = [int(d <= threshold) for d in differences]
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return preds, {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "recall_normal": tn / (tn + fp),
        "recall_pneumonia": tp / (tp + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_csv(path: Path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    if args.validation_per_class < 5:
        raise ValueError("--validation-per-class должен быть >= 5")
    if args.zstd_level < 1 or args.zstd_level > 22:
        raise ValueError("--zstd-level должен быть от 1 до 22")
    import zstandard as zstd
    root = find_root(args.data)
    refs, validation, test = make_splits(args, root)
    print("Данные:", root)
    print(f"Эталоны: {len(refs)} | Валидация: {len(validation)} | Тест: {len(test)}")
    for name, group in (("Эталоны", refs), ("Валидация", validation), ("Тест", test)):
        print(f"{name}: normal={sum(s.label == 0 for s in group)}, "
              f"pneumonia={sum(s.label == 1 for s in group)}")
    compressor = zstd.ZstdCompressor(level=args.zstd_level)
    args.output.mkdir(parents=True, exist_ok=True)
    y_val = [s.label for s in validation]
    table = []
    for cfg in CANDIDATES:
        print("Проверка", cfg.short_name())
        ref_payloads = load_payloads(refs, cfg, "Эталоны")
        val_payloads = load_payloads(validation, cfg, "Валидация")
        distances = distances_to_classes(val_payloads, refs, ref_payloads,
                                         compressor, "Расчёт NCD validation")
        for k in (1, 3, 5):
            diffs = diffs_for_k(distances, k)
            threshold, val_balanced, val_accuracy = find_threshold(y_val, diffs)
            table.append({
                "configuration": cfg.short_name(), "size": cfg.image_size,
                "levels": cfg.levels, "contrast": cfg.contrast,
                "k_nearest": k, "threshold": threshold,
                "val_balanced_accuracy": val_balanced,
                "val_accuracy": val_accuracy,
            })
    best = max(table, key=lambda row: (row["val_balanced_accuracy"], row["val_accuracy"],
                                       -abs(row["threshold"])))
    save_csv(args.output / "validation_grid.csv", list(table[0]), table)
    cfg = Settings(best["size"], best["levels"], best["contrast"])
    k = int(best["k_nearest"])
    t = float(best["threshold"])
    print("\nЛучшая конфигурация на валидации:", best)
    ref_payloads = load_payloads(refs, cfg, "Эталоны")
    test_payloads = load_payloads(test, cfg, "Тест")
    distances = distances_to_classes(test_payloads, refs, ref_payloads,
                                     compressor, "Расчёт NCD test")
    diff_test = diffs_for_k(distances, k)
    y_test = [s.label for s in test]
    y_pred, metrics = evaluate(y_test, diff_test, t)
    print("\nНезависимый TEST:")
    print(classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=["Норма", "Пневмония"], zero_division=0))
    print("Accuracy:", f"{metrics['accuracy']:.3%}",
          "| Balanced Accuracy:", f"{metrics['balanced_accuracy']:.3%}")
    print("Матрица ошибок [TN FP; FN TP] =", metrics["tn"], metrics["fp"], ";",
          metrics["fn"], metrics["tp"])
    save_csv(args.output / "test_predictions.csv",
             ["file", "true_class", "predicted_class", "ncd_difference", "decision_threshold"],
             [{"file": str(s.path), "true_class": s.label, "predicted_class": p,
               "ncd_difference": diff, "decision_threshold": t}
              for s, p, diff in zip(test, y_pred, diff_test)])
    (args.output / "result.json").write_text(json.dumps({
        "root": str(root), "seed": args.seed, "zstd_level": args.zstd_level,
        "n_references": len(refs), "n_validation": len(validation), "n_test": len(test),
        "best_validation": best, "test_metrics": metrics,
        "caution": "Тест оценивается один раз после выбора параметров на валидации."
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nРезультаты:", args.output.resolve())


if __name__ == "__main__":
    main()
