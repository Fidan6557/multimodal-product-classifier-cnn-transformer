"""Evaluate image, text, and fused models on the identical held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from config import CONFIG
from src.models import build_head
from src.train import CHECKPOINT_NAMES, FeatureDataset, MODEL_TYPES, _forward_head
from src.utils import get_device, load_json, save_json, set_seed


def resolve_project_path(value: str | Path) -> Path:
    """Resolve portable manifest paths against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else CONFIG.project_root / path


def predict(
    model: torch.nn.Module,
    model_type: str,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            logits = _forward_head(model, model_type, batch, device)
            probabilities = torch.softmax(logits, dim=1)
            confidence, prediction = probabilities.max(dim=1)
            labels.append(batch["label"].numpy())
            ids.append(batch["id"].numpy())
            predictions.append(prediction.cpu().numpy())
            confidences.append(confidence.cpu().numpy())
    return {
        "labels": np.concatenate(labels),
        "ids": np.concatenate(ids),
        "predictions": np.concatenate(predictions),
        "confidences": np.concatenate(confidences),
    }


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, np.ndarray]:
    indices = list(range(len(class_names)))
    report = classification_report(
        labels,
        predictions,
        labels=indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=indices)
    totals = matrix.sum(axis=1)
    correct = np.diag(matrix)
    per_class_accuracy = np.divide(correct, totals, out=np.zeros_like(correct, dtype=float), where=totals > 0)
    per_class_frame = pd.DataFrame(
        {
            "class_name": class_names,
            "correct": correct,
            "support": totals,
            "per_class_accuracy": per_class_accuracy,
        }
    )
    report_frame = pd.DataFrame(report).transpose().reset_index(names="class_name")
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "test_samples": int(len(labels)),
        "per_class_accuracy": {
            name: float(value) for name, value in zip(class_names, per_class_accuracy)
        },
    }
    return metrics, report_frame, per_class_frame, matrix


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str], model_type: str) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums > 0)
    fig, axis = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar_kws={"label": "Row-normalized proportion"},
        ax=axis,
    )
    axis.set_title(f"{model_type.title()} normalized confusion matrix")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.tick_params(axis="x", rotation=90, labelsize=8)
    axis.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(CONFIG.figures_dir / f"confusion_matrix_{model_type}.png", dpi=170)
    plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    long = comparison.melt(id_vars="model", var_name="metric", value_name="score")
    fig, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(data=long, x="model", y="score", hue="metric", ax=axis)
    axis.set_ylim(0, 1)
    axis.set_title("Held-out test-set comparison")
    axis.set_xlabel("")
    axis.set_ylabel("Score")
    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", fontsize=8)
    axis.legend(title="Metric", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(CONFIG.figures_dir / "model_comparison.png", dpi=170)
    plt.close(fig)


def build_error_analysis(predictions: pd.DataFrame) -> pd.DataFrame:
    true = predictions["true_idx"]
    image = predictions["image_pred_idx"]
    text = predictions["text_pred_idx"]
    fusion = predictions["multimodal_pred_idx"]
    conditions = {
        "image_wrong_text_correct": (image != true) & (text == true),
        "image_correct_text_wrong": (image == true) & (text != true),
        "both_unimodal_wrong_fusion_correct": (image != true) & (text != true) & (fusion == true),
        "both_unimodal_correct_fusion_wrong": (image == true) & (text == true) & (fusion != true),
        "fusion_fixes_image_error": (image != true) & (fusion == true),
        "fusion_fixes_text_error": (text != true) & (fusion == true),
    }
    labels: list[str] = []
    for row_index in predictions.index:
        matching = [name for name, mask in conditions.items() if bool(mask.loc[row_index])]
        labels.append(";".join(matching) if matching else "other")
    result = predictions.copy()
    result["error_categories"] = labels
    return result


def plot_qualitative_examples(error_frame: pd.DataFrame) -> None:
    categories = (
        "image_wrong_text_correct",
        "image_correct_text_wrong",
        "both_unimodal_wrong_fusion_correct",
        "both_unimodal_correct_fusion_wrong",
    )
    selections: list[pd.Series] = []
    for category in categories:
        subset = error_frame[error_frame["error_categories"].str.contains(category, regex=False)]
        selections.extend([row for _, row in subset.head(2).iterrows()])
    if not selections:
        selections = [row for _, row in error_frame.head(8).iterrows()]
    selections = selections[:8]
    columns = 2
    rows = int(np.ceil(len(selections) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 5.6 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis, row in zip(axes_array, selections):
        try:
            with Image.open(row["image_path"]) as image:
                axis.imshow(image.convert("RGB"))
        except Exception:
            axis.text(0.5, 0.5, "Image unavailable", ha="center", va="center")
        axis.axis("off")
        title = str(row[CONFIG.text_column])
        if len(title) > 65:
            title = title[:62] + "..."
        axis.set_title(
            f"{title}\nTrue: {row['true_class']}\n"
            f"Image: {row['image_pred_class']} ({row['image_confidence']:.2f}) | "
            f"Text: {row['text_pred_class']} ({row['text_confidence']:.2f})\n"
            f"Fusion: {row['multimodal_pred_class']} ({row['multimodal_confidence']:.2f})\n"
            f"{row['error_categories']}",
            fontsize=9,
        )
    for axis in axes_array[len(selections) :]:
        axis.axis("off")
    fig.suptitle("Qualitative multimodal error analysis", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(CONFIG.figures_dir / "qualitative_error_analysis.png", dpi=150)
    plt.close(fig)


def run_evaluation(batch_size: int = 256) -> dict[str, Any]:
    set_seed(CONFIG.seed)
    CONFIG.create_directories()
    manifest_path = CONFIG.metrics_dir / "experiment_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Train models first: python -m src.train --models all")
    manifest = load_json(manifest_path)
    device = get_device()
    test_payload = torch.load(
        resolve_project_path(manifest["feature_paths"]["test"]),
        map_location="cpu",
        weights_only=True,
    )
    loader = DataLoader(FeatureDataset(test_payload), batch_size=batch_size, shuffle=False)
    class_to_idx = manifest["data_summary"]["class_to_idx"]
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    num_classes = len(class_names)

    prediction_data: dict[str, dict[str, np.ndarray]] = {}
    metrics_by_model: dict[str, Any] = {}
    report_frames: list[pd.DataFrame] = []
    accuracy_frames: list[pd.DataFrame] = []
    per_class_f1: dict[str, dict[str, float]] = {}
    for model_type in MODEL_TYPES:
        checkpoint_path = CONFIG.checkpoints_dir / CHECKPOINT_NAMES[model_type]
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = build_head(
            model_type,
            checkpoint["num_classes"],
            checkpoint["image_dim"],
            checkpoint["text_dim"],
            checkpoint["projection_dim"],
            checkpoint["dropout"],
        )
        model.load_state_dict(checkpoint["head_state_dict"])
        model.to(device)
        output = predict(model, model_type, loader, device)
        prediction_data[model_type] = output
        metrics, report, per_accuracy, matrix = calculate_metrics(
            output["labels"], output["predictions"], class_names
        )
        metrics_by_model[model_type] = metrics
        report.insert(0, "model", model_type)
        per_accuracy.insert(0, "model", model_type)
        report_frames.append(report)
        accuracy_frames.append(per_accuracy)
        per_class_f1[model_type] = {
            row["class_name"]: float(row["f1-score"])
            for _, row in report[report["class_name"].isin(class_names)].iterrows()
        }
        plot_confusion_matrix(matrix, class_names, model_type)
        print(
            f"{model_type:10s} accuracy={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}"
        )

    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "accuracy": values["accuracy"],
                "macro_f1": values["macro_f1"],
                "weighted_f1": values["weighted_f1"],
            }
            for name, values in metrics_by_model.items()
        ]
    )
    comparison.to_csv(CONFIG.metrics_dir / "model_comparison.csv", index=False)
    pd.concat(report_frames, ignore_index=True).to_csv(
        CONFIG.metrics_dir / "classification_report.csv", index=False
    )
    pd.concat(accuracy_frames, ignore_index=True).to_csv(
        CONFIG.metrics_dir / "per_class_accuracy.csv", index=False
    )
    plot_model_comparison(comparison)

    test_metadata = pd.read_csv(resolve_project_path(manifest["split_csv"]))
    test_metadata = test_metadata[test_metadata["split"] == "test"].copy()
    lookup = test_metadata.set_index("id")
    base = prediction_data["image"]
    predictions = pd.DataFrame({"id": base["ids"], "true_idx": base["labels"]})
    predictions["true_class"] = predictions["true_idx"].map(dict(enumerate(class_names)))
    for model_type, values in prediction_data.items():
        predictions[f"{model_type}_pred_idx"] = values["predictions"]
        predictions[f"{model_type}_pred_class"] = predictions[f"{model_type}_pred_idx"].map(
            dict(enumerate(class_names))
        )
        predictions[f"{model_type}_confidence"] = values["confidences"]
    predictions[CONFIG.text_column] = predictions["id"].map(lookup[CONFIG.text_column])
    predictions["image_path"] = predictions["id"].map(lookup["image_path"])
    error_frame = build_error_analysis(predictions)
    plot_qualitative_examples(error_frame)
    # The full path is needed only while rendering the qualitative figure.
    # Persist a dataset-relative reference suitable for public artifacts.
    public_error_frame = error_frame.copy()
    public_error_frame["image_path"] = public_error_frame["id"].map(
        lambda product_id: f"images/{int(product_id)}.jpg"
    )
    public_error_frame.to_csv(CONFIG.metrics_dir / "error_analysis.csv", index=False)

    error_counts = {
        category: int(error_frame["error_categories"].str.contains(category, regex=False).sum())
        for category in (
            "image_wrong_text_correct",
            "image_correct_text_wrong",
            "both_unimodal_wrong_fusion_correct",
            "both_unimodal_correct_fusion_wrong",
            "fusion_fixes_image_error",
            "fusion_fixes_text_error",
        )
    }
    class_delta = []
    for class_name in class_names:
        fusion_score = per_class_f1["multimodal"][class_name]
        best_unimodal = max(per_class_f1["image"][class_name], per_class_f1["text"][class_name])
        class_delta.append(
            {
                "class_name": class_name,
                "fusion_f1": fusion_score,
                "best_unimodal_f1": best_unimodal,
                "fusion_delta": fusion_score - best_unimodal,
            }
        )
    class_delta_frame = pd.DataFrame(class_delta).sort_values("fusion_delta", ascending=False)
    class_delta_frame.to_csv(CONFIG.metrics_dir / "fusion_per_class_delta.csv", index=False)
    fusion_wins = metrics_by_model["multimodal"]["macro_f1"] > max(
        metrics_by_model["image"]["macro_f1"], metrics_by_model["text"]["macro_f1"]
    )
    fusion_analysis = {
        "fusion_improves_macro_f1_over_both_unimodal": bool(fusion_wins),
        "fusion_macro_f1_delta_vs_image": metrics_by_model["multimodal"]["macro_f1"]
        - metrics_by_model["image"]["macro_f1"],
        "fusion_macro_f1_delta_vs_text": metrics_by_model["multimodal"]["macro_f1"]
        - metrics_by_model["text"]["macro_f1"],
        "error_case_counts": error_counts,
        "largest_per_class_fusion_gains": class_delta_frame.head(10).to_dict(orient="records"),
        "largest_per_class_fusion_regressions": class_delta_frame.tail(10)
        .sort_values("fusion_delta")
        .to_dict(orient="records"),
    }
    results = {
        "models": metrics_by_model,
        "comparison": comparison.to_dict(orient="records"),
        "fusion_analysis": fusion_analysis,
        "test_split_identity": {
            "samples": int(len(base["ids"])),
            "id_checksum": int(np.asarray(base["ids"], dtype=np.int64).sum()),
            "same_for_all_models": all(
                np.array_equal(base["ids"], prediction_data[name]["ids"]) for name in MODEL_TYPES
            ),
        },
        "training_config": manifest["training"],
        "data_summary": manifest["data_summary"],
    }
    save_json(results, CONFIG.metrics_dir / "results.json")
    save_json(fusion_analysis, CONFIG.metrics_dir / "fusion_analysis.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    run_evaluation(args.batch_size)


if __name__ == "__main__":
    main()
