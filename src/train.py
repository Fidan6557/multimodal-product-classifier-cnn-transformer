"""Extract frozen pretrained features and train all three comparable model heads."""

from __future__ import annotations

import argparse
import hashlib
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from config import CONFIG
from src.data_loader import ProductDataset, prepare_data
from src.models import ImageEncoder, TextEncoder, build_head
from src.preprocessing import build_image_transforms, build_tokenizer
from src.utils import EarlyStopping, get_device, save_json, set_seed

MODEL_TYPES = ("image", "text", "multimodal")
CHECKPOINT_NAMES = {
    "image": "best_image_model.pt",
    "text": "best_text_model.pt",
    "multimodal": "best_multimodal_model.pt",
}


class FeatureDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, payload: dict[str, torch.Tensor]) -> None:
        self.payload = payload

    def __len__(self) -> int:
        return int(self.payload["labels"].shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "image_features": self.payload["image_features"][index],
            "text_features": self.payload["text_features"][index],
            "label": self.payload["labels"][index],
            "id": self.payload["ids"][index],
        }


def _feature_cache_key(
    max_train_samples: int | None, max_validation_samples: int | None, seed: int
) -> str:
    raw = (
        f"target={CONFIG.target_column}|min={CONFIG.min_class_samples}|"
        f"train_cap={max_train_samples}|val_cap={max_validation_samples}|seed={seed}"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def extract_features(
    loader: DataLoader,
    image_encoder: ImageEncoder,
    text_encoder: TextEncoder,
    device: torch.device,
    description: str,
) -> dict[str, torch.Tensor]:
    image_chunks: list[torch.Tensor] = []
    text_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    id_chunks: list[torch.Tensor] = []
    image_encoder.eval()
    text_encoder.eval()
    amp_context = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.float16)
        if device.type == "cuda" and CONFIG.use_amp
        else nullcontext()
    )
    with torch.inference_mode():
        for batch in tqdm(loader, desc=description):
            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with amp_context():
                image_features = image_encoder(images)
                text_features = text_encoder(input_ids, attention_mask)
            image_chunks.append(image_features.float().cpu())
            text_chunks.append(text_features.float().cpu())
            label_chunks.append(batch["label"].cpu())
            id_chunks.append(batch["id"].cpu())
    return {
        "image_features": torch.cat(image_chunks),
        "text_features": torch.cat(text_chunks),
        "labels": torch.cat(label_chunks),
        "ids": torch.cat(id_chunks),
    }


def build_feature_cache(
    splits: dict[str, pd.DataFrame],
    destination: Path,
    device: torch.device,
    batch_size: int,
    force: bool = False,
) -> dict[str, Path]:
    destination.mkdir(parents=True, exist_ok=True)
    paths = {name: destination / f"{name}.pt" for name in splits}
    if not force and all(path.exists() for path in paths.values()):
        print(f"Reusing frozen features in {destination}")
        return paths

    train_transform, eval_transform = build_image_transforms(CONFIG.image_size)
    tokenizer = build_tokenizer(CONFIG.text_model_name)
    print("Loading pretrained ResNet18 and DistilBERT encoders...")
    image_encoder = ImageEncoder(freeze_backbone=True).to(device)
    text_encoder = TextEncoder(CONFIG.text_model_name, freeze_backbone=True).to(device)

    for split_name, frame in splits.items():
        transform = train_transform if split_name == "train" else eval_transform
        dataset = ProductDataset(frame, transform, tokenizer, CONFIG.max_text_length)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=CONFIG.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=CONFIG.num_workers > 0,
        )
        payload = extract_features(loader, image_encoder, text_encoder, device, f"Features: {split_name}")
        torch.save(payload, paths[split_name])
        print(f"Saved {split_name} features: {len(dataset)} rows -> {paths[split_name]}")
    del image_encoder, text_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return paths


def calculate_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(labels.long(), minlength=num_classes).float()
    if torch.any(counts == 0):
        raise ValueError("Every encoded class must occur in the training split")
    return labels.numel() / (num_classes * counts)


def _forward_head(model: nn.Module, model_type: str, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    if model_type == "image":
        return model(batch["image_features"].to(device))
    if model_type == "text":
        return model(batch["text_features"].to(device))
    return model(batch["image_features"].to(device), batch["text_features"].to(device))


def train_one_epoch(
    model: nn.Module,
    model_type: str,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = _forward_head(model, model_type, batch, device)
        loss = criterion(logits, batch["label"].to(device))
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(batch["label"])
    return total_loss / len(loader.dataset)


def validate(
    model: nn.Module,
    model_type: str,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    labels: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for batch in loader:
            logits = _forward_head(model, model_type, batch, device)
            targets = batch["label"].to(device)
            total_loss += float(criterion(logits, targets).item()) * len(targets)
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def _plot_history(history: list[dict[str, float]], model_type: str) -> None:
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(frame["epoch"], frame["train_loss"], marker="o", label="train")
    axes[0].plot(frame["epoch"], frame["val_loss"], marker="o", label="validation")
    axes[0].set_title(f"{model_type.title()} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(frame["epoch"], frame["val_macro_f1"], marker="o", color="#16a34a")
    axes[1].set_title(f"{model_type.title()} validation macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(CONFIG.figures_dir / f"training_curves_{model_type}.png", dpi=160)
    plt.close(fig)


def fit(
    model: nn.Module,
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    checkpoint_path: Path,
    checkpoint_metadata: dict[str, Any],
) -> list[dict[str, float]]:
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=CONFIG.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    stopping = EarlyStopping(CONFIG.early_stopping_patience)
    history: list[dict[str, float]] = []
    best_metric = float("-inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, model_type, train_loader, criterion, optimizer, device)
        validation = validate(model, model_type, val_loader, criterion, device)
        scheduler.step(validation["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"{model_type:10s} epoch {epoch:02d} | train_loss={train_loss:.4f} "
            f"val_loss={validation['loss']:.4f} val_acc={validation['accuracy']:.4f} "
            f"val_macro_f1={validation['macro_f1']:.4f}"
        )
        if validation["macro_f1"] > best_metric:
            best_metric = validation["macro_f1"]
            torch.save(
                {
                    **checkpoint_metadata,
                    "model_type": model_type,
                    "head_state_dict": model.state_dict(),
                    "best_validation_macro_f1": best_metric,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        if stopping.update(validation["macro_f1"]):
            print(f"Early stopping {model_type} after epoch {epoch}")
            break
    _plot_history(history, model_type)
    return history


def run_training(
    models: list[str],
    max_train_samples: int | None,
    max_validation_samples: int | None,
    epochs: int,
    batch_size: int,
    feature_batch_size: int,
    skip_image_verification: bool,
    force_features: bool,
) -> dict[str, Any]:
    set_seed(CONFIG.seed)
    CONFIG.create_directories()
    device = get_device()
    print(f"Detected device: {device}")
    started = time.time()
    splits, data_summary = prepare_data(
        CONFIG,
        verify_images=not skip_image_verification,
        max_train_samples=max_train_samples,
        max_validation_samples=max_validation_samples,
    )
    cache_key = _feature_cache_key(max_train_samples, max_validation_samples, CONFIG.seed)
    feature_dir = CONFIG.features_dir / cache_key
    split_path = CONFIG.data_dir / "processed" / f"experiment_{cache_key}.csv"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [frame.assign(split=name) for name, frame in splits.items()],
        ignore_index=True,
    ).to_csv(split_path, index=False)
    feature_paths = build_feature_cache(
        splits,
        feature_dir,
        device,
        feature_batch_size,
        force=force_features,
    )

    features = {
        name: torch.load(path, map_location="cpu", weights_only=True)
        for name, path in feature_paths.items()
    }
    train_loader = DataLoader(FeatureDataset(features["train"]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FeatureDataset(features["validation"]), batch_size=batch_size, shuffle=False)
    num_classes = len(data_summary["class_to_idx"])
    image_dim = int(features["train"]["image_features"].shape[1])
    text_dim = int(features["train"]["text_features"].shape[1])
    class_weights = calculate_class_weights(features["train"]["labels"], num_classes)

    metadata = {
        "class_to_idx": data_summary["class_to_idx"],
        "idx_to_class": data_summary["idx_to_class"],
        "num_classes": num_classes,
        "image_dim": image_dim,
        "text_dim": text_dim,
        "projection_dim": CONFIG.projection_dim,
        "dropout": CONFIG.dropout,
        "text_model_name": CONFIG.text_model_name,
        "max_text_length": CONFIG.max_text_length,
        "image_size": CONFIG.image_size,
        "encoder_strategy": "frozen pretrained encoders with cached embeddings",
    }
    histories: dict[str, list[dict[str, float]]] = {}
    for model_type in models:
        model = build_head(
            model_type,
            num_classes,
            image_dim,
            text_dim,
            CONFIG.projection_dim,
            CONFIG.dropout,
        ).to(device)
        histories[model_type] = fit(
            model,
            model_type,
            train_loader,
            val_loader,
            class_weights,
            device,
            epochs,
            CONFIG.learning_rate,
            CONFIG.checkpoints_dir / CHECKPOINT_NAMES[model_type],
            metadata,
        )

    manifest = {
        "device": str(device),
        "models_trained": models,
        "feature_cache_key": cache_key,
        # Runtime artifacts stay project-relative so manifests are portable and
        # do not expose a developer's home directory when published.
        "feature_dir": feature_dir.relative_to(CONFIG.project_root).as_posix(),
        "split_csv": split_path.relative_to(CONFIG.project_root).as_posix(),
        "feature_paths": {
            key: value.relative_to(CONFIG.project_root).as_posix()
            for key, value in feature_paths.items()
        },
        "data_summary": data_summary,
        "training": {
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "feature_batch_size": feature_batch_size,
            "learning_rate": CONFIG.learning_rate,
            "weight_decay": CONFIG.weight_decay,
            "early_stopping_patience": CONFIG.early_stopping_patience,
            "class_weight_formula": "N / (num_classes * class_count)",
            "class_weights": class_weights.tolist(),
            "elapsed_seconds": time.time() - started,
        },
        "histories": histories,
    }
    save_json(manifest, CONFIG.metrics_dir / "experiment_manifest.json")
    save_json(histories, CONFIG.metrics_dir / "training_histories.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_TYPES + ("all",), default=["all"])
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="CPU feasibility cap for training only; validation/test always remain complete",
    )
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=None,
        help="Optional CPU feasibility cap for validation only; the test split is never capped",
    )
    parser.add_argument("--epochs", type=int, default=CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument("--feature-batch-size", type=int, default=CONFIG.feature_batch_size)
    parser.add_argument("--skip-image-verification", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    args = parser.parse_args()
    selected = list(MODEL_TYPES) if "all" in args.models else args.models
    run_training(
        selected,
        args.max_train_samples,
        args.max_validation_samples,
        args.epochs,
        args.batch_size,
        args.feature_batch_size,
        args.skip_image_verification,
        args.force_features,
    )


if __name__ == "__main__":
    main()
