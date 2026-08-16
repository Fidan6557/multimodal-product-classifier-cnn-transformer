"""Run exploratory data analysis on the downloaded Fashion Product Images data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import CONFIG
from src.data_loader import clean_metadata, load_styles_csv, locate_dataset
from src.preprocessing import title_length_statistics
from src.utils import save_json


def _plot_distribution(counts: pd.Series, title: str, destination: Path, limit: int = 40) -> None:
    shown = counts.head(limit).sort_values()
    height = max(5.0, min(16.0, 0.31 * len(shown)))
    fig, axis = plt.subplots(figsize=(11, height))
    sns.barplot(x=shown.values, y=shown.index, ax=axis, color="#3b82f6")
    suffix = f" (top {limit} of {len(counts)})" if len(counts) > limit else ""
    axis.set_title(title + suffix)
    axis.set_xlabel("Products")
    axis.set_ylabel("")
    fig.tight_layout()
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_eda(verify_images: bool = True) -> dict[str, object]:
    CONFIG.create_directories()
    root = locate_dataset(CONFIG)
    raw, csv_audit = load_styles_csv(root / "styles.csv")

    distribution_rows: list[dict[str, object]] = []
    hierarchy: dict[str, object] = {}
    for column in ("masterCategory", "subCategory", "articleType"):
        counts = raw[column].value_counts()
        hierarchy[column] = {
            "num_classes": int(counts.size),
            "most_common": {str(key): int(value) for key, value in counts.head(15).items()},
            "least_common": {str(key): int(value) for key, value in counts.sort_values().head(15).items()},
            "minimum_class_size": int(counts.min()),
            "median_class_size": float(counts.median()),
            "classes_below_50": int((counts < 50).sum()),
        }
        for class_name, count in counts.items():
            distribution_rows.append({"category_level": column, "class_name": class_name, "count": count})
        _plot_distribution(
            counts,
            f"{column} distribution",
            CONFIG.figures_dir / f"distribution_{column}.png",
        )

    cleaned, cleaning = clean_metadata(
        raw,
        root / "images",
        target_column=CONFIG.target_column,
        min_class_samples=CONFIG.min_class_samples,
        verify_images=verify_images,
        verify_workers=CONFIG.verify_workers,
    )
    target_counts = cleaned[CONFIG.target_column].value_counts()
    _plot_distribution(
        target_counts,
        f"Final target distribution: {CONFIG.target_column}",
        CONFIG.figures_dir / "target_class_distribution.png",
        limit=len(target_counts),
    )

    word_lengths = cleaned[CONFIG.text_column].astype(str).str.split().str.len()
    fig, axis = plt.subplots(figsize=(8, 4.5))
    sns.histplot(word_lengths, bins=range(0, int(word_lengths.max()) + 2), ax=axis, color="#8b5cf6")
    axis.axvline(CONFIG.max_text_length, color="red", linestyle="--", label=f"max_length={CONFIG.max_text_length}")
    axis.set_title("Product title length distribution")
    axis.set_xlabel("Whitespace-delimited words")
    axis.legend()
    fig.tight_layout()
    fig.savefig(CONFIG.figures_dir / "title_length_distribution.png", dpi=160)
    plt.close(fig)

    pd.DataFrame(distribution_rows).to_csv(
        CONFIG.metrics_dir / "category_distributions.csv", index=False
    )
    summary = {
        "dataset": {
            "kaggle_slug": CONFIG.kaggle_slug,
            "dataset_reference": f"kagglehub://{CONFIG.kaggle_slug}",
            "csv": csv_audit,
            "image_files_on_disk": len(list((root / "images").glob("*.jpg"))),
        },
        "hierarchy_analysis": hierarchy,
        "title_length_words": title_length_statistics(cleaned[CONFIG.text_column].astype(str)),
        "target_selection": {
            "selected": CONFIG.target_column,
            "reason": (
                "subCategory balances semantic multimodality and statistical support: masterCategory is "
                "too broad, while articleType has 143 classes and 73 classes below 50 samples."
            ),
            "minimum_class_samples": CONFIG.min_class_samples,
        },
        "cleaning": cleaning,
    }
    save_json(summary, CONFIG.metrics_dir / "dataset_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-image-verification", action="store_true")
    args = parser.parse_args()
    summary = run_eda(verify_images=not args.skip_image_verification)
    cleaning = summary["cleaning"]
    print(f"Original samples: {summary['dataset']['csv']['raw_csv_records']}")
    print(f"Parsed rows: {summary['dataset']['csv']['parsed_rows']}")
    print(f"Malformed rows skipped: {summary['dataset']['csv']['malformed_rows_skipped']}")
    print(f"Samples after cleaning: {cleaning['samples_after_label_text_image_cleaning']}")
    print(f"Missing images removed: {cleaning['missing_images_removed']}")
    print(f"Corrupt images removed: {cleaning['corrupt_images_removed']}")
    print(f"Rows with missing labels removed: {cleaning['rows_with_missing_labels_removed']}")
    print(f"Rare-class rows removed: {cleaning['rare_class_rows_removed']}")
    print(f"Final usable samples: {cleaning['final_usable_samples']}")


if __name__ == "__main__":
    main()
