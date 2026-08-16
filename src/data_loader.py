"""Kaggle download, robust metadata cleaning, splitting, and PyTorch datasets."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import kagglehub
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from config import CONFIG, Config, configured_dataset_path
from src.preprocessing import tokenize_titles
from src.utils import save_json, set_seed

ImageFile.LOAD_TRUNCATED_IMAGES = False


def locate_dataset(config: Config = CONFIG, download: bool = True) -> Path:
    """Find the cached dataset, downloading the verified Kaggle slug if needed."""
    configured = configured_dataset_path()
    if configured is not None:
        return _normalize_dataset_root(configured)
    if not download:
        raise FileNotFoundError(
            "Dataset not found. Run `python -m src.data_loader --download` or set "
            "FASHION_DATASET_DIR."
        )
    config.data_dir.mkdir(parents=True, exist_ok=True)
    root = Path(kagglehub.dataset_download(config.kaggle_slug)).resolve()
    root = _normalize_dataset_root(root)
    (config.data_dir / "dataset_path.txt").write_text(str(root), encoding="utf-8")
    return root


def _normalize_dataset_root(path: Path) -> Path:
    """Accept either Kaggle layout (`root`) or its mirrored `myntradataset` folder."""
    candidates = [path, path / "myntradataset"]
    for candidate in candidates:
        if (candidate / "styles.csv").is_file() and (candidate / "images").is_dir():
            return candidate.resolve()
    csv_matches = list(path.rglob("styles.csv"))
    for csv_path in csv_matches:
        if (csv_path.parent / "images").is_dir():
            return csv_path.parent.resolve()
    raise FileNotFoundError(f"Could not find styles.csv and images/ under {path}")


def load_styles_csv(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load known-messy metadata while explicitly counting malformed records."""
    csv_path = Path(csv_path)
    malformed_rows: list[list[str]] = []

    def capture_bad_line(fields: list[str]) -> None:
        malformed_rows.append(fields)
        return None

    with csv_path.open("rb") as handle:
        raw_records = sum(1 for _ in handle) - 1
    frame = pd.read_csv(csv_path, engine="python", on_bad_lines=capture_bad_line)
    audit = {
        "raw_csv_records": raw_records,
        "parsed_rows": len(frame),
        "malformed_rows_skipped": len(malformed_rows),
        "columns": frame.columns.tolist(),
        "missing_by_column": {key: int(value) for key, value in frame.isna().sum().items()},
    }
    return frame, audit


def _verify_image(item: tuple[int, Path]) -> tuple[int, str | None]:
    row_index, path = item
    try:
        with Image.open(path) as image:
            image.verify()
        # verify() checks the file structure; decoding catches malformed pixel payloads.
        with Image.open(path) as image:
            image.convert("RGB").load()
        return row_index, None
    except Exception as exc:  # pragma: no cover - depends on external data corruption
        return row_index, f"{type(exc).__name__}: {exc}"


def clean_metadata(
    frame: pd.DataFrame,
    images_dir: str | Path,
    target_column: str = CONFIG.target_column,
    min_class_samples: int = CONFIG.min_class_samples,
    verify_images: bool = True,
    verify_workers: int = CONFIG.verify_workers,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean labels/text/images, then remove statistically unusable rare classes."""
    images_dir = Path(images_dir)
    data = frame.copy()
    original_parsed = len(data)

    missing_label_mask = data[target_column].isna() | data[target_column].astype(str).str.strip().eq("")
    missing_labels = int(missing_label_mask.sum())
    data = data.loc[~missing_label_mask].copy()

    text_missing_mask = data[CONFIG.text_column].isna() | data[CONFIG.text_column].astype(str).str.strip().eq("")
    missing_titles_imputed = int(text_missing_mask.sum())
    data.loc[text_missing_mask, CONFIG.text_column] = "[NO_TITLE]"

    numeric_ids = pd.to_numeric(data["id"], errors="coerce")
    invalid_id_mask = numeric_ids.isna()
    invalid_ids = int(invalid_id_mask.sum())
    data = data.loc[~invalid_id_mask].copy()
    data["id"] = numeric_ids.loc[~invalid_id_mask].astype("int64")
    data["image_path"] = data["id"].map(lambda value: str(images_dir / f"{value}.jpg"))

    exists_mask = data["image_path"].map(lambda value: Path(value).is_file())
    missing_image_ids = data.loc[~exists_mask, "id"].astype(int).tolist()
    data = data.loc[exists_mask].copy()

    corrupt: list[dict[str, Any]] = []
    if verify_images:
        items = [(int(index), Path(path)) for index, path in data["image_path"].items()]
        with ThreadPoolExecutor(max_workers=max(1, verify_workers)) as executor:
            results = list(
                tqdm(
                    executor.map(_verify_image, items, chunksize=64),
                    total=len(items),
                    desc="Verifying images",
                )
            )
        corrupt_indices = []
        for row_index, error in results:
            if error is not None:
                corrupt_indices.append(row_index)
                corrupt.append({"id": int(data.loc[row_index, "id"]), "error": error})
        if corrupt_indices:
            data = data.drop(index=corrupt_indices)

    counts_before_filter = data[target_column].value_counts()
    rare_classes = counts_before_filter[counts_before_filter < min_class_samples]
    rare_rows_removed = int(data[target_column].isin(rare_classes.index).sum())
    data = data.loc[~data[target_column].isin(rare_classes.index)].copy()
    data = data.reset_index(drop=True)

    final_counts = data[target_column].value_counts()
    summary = {
        "original_parsed_samples": original_parsed,
        "samples_after_label_text_image_cleaning": original_parsed
        - missing_labels
        - invalid_ids
        - len(missing_image_ids)
        - len(corrupt),
        "rows_with_missing_labels_removed": missing_labels,
        "rows_with_invalid_ids_removed": invalid_ids,
        "missing_titles_imputed": missing_titles_imputed,
        "missing_images_removed": len(missing_image_ids),
        "missing_image_ids": missing_image_ids,
        "corrupt_images_removed": len(corrupt),
        "corrupt_images": corrupt,
        "rare_class_threshold": min_class_samples,
        "rare_classes_removed": {str(key): int(value) for key, value in rare_classes.items()},
        "rare_class_rows_removed": rare_rows_removed,
        "final_usable_samples": len(data),
        "final_num_classes": int(data[target_column].nunique()),
        "final_class_counts": {str(key): int(value) for key, value in final_counts.items()},
    }
    return data, summary


def stratified_split(
    data: pd.DataFrame,
    target_column: str = CONFIG.target_column,
    seed: int = CONFIG.seed,
    train_fraction: float = CONFIG.train_fraction,
    val_fraction: float = CONFIG.val_fraction,
    test_fraction: float = CONFIG.test_fraction,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-safe 70/15/15 splits before label-dependent fitting."""
    if not np.isclose(train_fraction + val_fraction + test_fraction, 1.0):
        raise ValueError("Split fractions must sum to one")
    train, remainder = train_test_split(
        data,
        train_size=train_fraction,
        random_state=seed,
        stratify=data[target_column],
    )
    relative_val = val_fraction / (val_fraction + test_fraction)
    validation, test = train_test_split(
        remainder,
        train_size=relative_val,
        random_state=seed,
        stratify=remainder[target_column],
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def stratified_cap(data: pd.DataFrame, maximum: int | None, target_column: str, seed: int) -> pd.DataFrame:
    """Take a reproducible class-stratified experiment subset after cleaning."""
    if maximum is None or maximum <= 0 or maximum >= len(data):
        return data.reset_index(drop=True)
    if maximum < data[target_column].nunique() * 2:
        raise ValueError("max_samples is too small to preserve every class")
    selected, _ = train_test_split(
        data,
        train_size=maximum,
        random_state=seed,
        stratify=data[target_column],
    )
    return selected.reset_index(drop=True)


def fit_label_mapping(train: pd.DataFrame, target_column: str) -> tuple[dict[str, int], dict[int, str]]:
    """Fit class indices using training labels only."""
    classes = sorted(train[target_column].astype(str).unique().tolist())
    class_to_idx = {name: index for index, name in enumerate(classes)}
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    return class_to_idx, idx_to_class


def add_encoded_labels(frame: pd.DataFrame, class_to_idx: dict[str, int], target_column: str) -> pd.DataFrame:
    result = frame.copy()
    result["label"] = result[target_column].astype(str).map(class_to_idx)
    if result["label"].isna().any():
        unseen = sorted(result.loc[result["label"].isna(), target_column].astype(str).unique())
        raise ValueError(f"Labels absent from the training mapping: {unseen}")
    result["label"] = result["label"].astype("int64")
    return result


class ProductDataset(Dataset[dict[str, Any]]):
    """Return aligned image, tokenized title, label, and product ID."""

    def __init__(self, frame: pd.DataFrame, image_transform: Any, tokenizer: Any, max_length: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_transform = image_transform
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        try:
            with Image.open(row["image_path"]) as image:
                image_tensor = self.image_transform(image.convert("RGB"))
        except Exception as exc:  # defensive fallback after the up-front audit
            raise RuntimeError(f"Could not read verified image {row['image_path']}: {exc}") from exc
        encoded = tokenize_titles(self.tokenizer, str(row[CONFIG.text_column]), self.max_length)
        return {
            "image": image_tensor,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "id": torch.tensor(int(row["id"]), dtype=torch.long),
        }


def prepare_data(
    config: Config = CONFIG,
    verify_images: bool = True,
    max_train_samples: int | None = None,
    max_validation_samples: int | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run the complete real-data preparation pipeline and persist its metadata."""
    set_seed(config.seed)
    config.create_directories()
    root = locate_dataset(config)
    raw, csv_audit = load_styles_csv(root / "styles.csv")
    hierarchy = {}
    for column in ("masterCategory", "subCategory", "articleType"):
        counts = raw[column].value_counts()
        hierarchy[column] = {
            "num_classes": int(counts.size),
            "most_common": {str(key): int(value) for key, value in counts.head(10).items()},
            "least_common": {str(key): int(value) for key, value in counts.sort_values().head(10).items()},
            "classes_below_50": int((counts < 50).sum()),
        }
    cleaned, cleaning = clean_metadata(
        raw,
        root / "images",
        target_column=config.target_column,
        min_class_samples=config.min_class_samples,
        verify_images=verify_images,
        verify_workers=config.verify_workers,
    )
    full_train, full_validation, test = stratified_split(cleaned, config.target_column, config.seed)
    # A CPU feasibility cap affects training only. Validation and test remain the
    # complete, untouched held-out splits so all models receive the same robust test.
    train = stratified_cap(full_train, max_train_samples, config.target_column, config.seed)
    validation = stratified_cap(
        full_validation, max_validation_samples, config.target_column, config.seed + 1
    )
    class_to_idx, idx_to_class = fit_label_mapping(train, config.target_column)
    splits = {
        "train": add_encoded_labels(train, class_to_idx, config.target_column),
        "validation": add_encoded_labels(validation, class_to_idx, config.target_column),
        "test": add_encoded_labels(test, class_to_idx, config.target_column),
    }
    summary = {
        "dataset_reference": f"kagglehub://{config.kaggle_slug}",
        "csv_audit": csv_audit,
        "hierarchy_analysis": hierarchy,
        "cleaning": cleaning,
        "full_cleaned_samples": len(cleaned),
        "full_training_split_samples": len(full_train),
        "full_validation_split_samples": len(full_validation),
        "training_sample_cap": max_train_samples,
        "validation_sample_cap": max_validation_samples,
        "experiment_samples_encoded": len(train) + len(validation) + len(test),
        "split_sizes": {key: len(value) for key, value in splits.items()},
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(key): value for key, value in idx_to_class.items()},
    }
    return splits, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download/locate the public Kaggle dataset")
    parser.add_argument("--audit", action="store_true", help="Run full metadata and image audit")
    parser.add_argument("--skip-image-verification", action="store_true")
    args = parser.parse_args()
    root = locate_dataset(CONFIG, download=True)
    print(f"Dataset root: {root}")
    if args.audit:
        _, summary = prepare_data(CONFIG, verify_images=not args.skip_image_verification)
        save_json(summary, CONFIG.metrics_dir / "dataset_summary.json")
        print(json.dumps(summary["cleaning"], indent=2))


if __name__ == "__main__":
    main()
