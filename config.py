"""Central configuration for the multimodal product classifier."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "outputs"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir: Path = PROJECT_ROOT / "outputs" / "metrics"
    checkpoints_dir: Path = PROJECT_ROOT / "outputs" / "checkpoints"
    features_dir: Path = PROJECT_ROOT / "outputs" / "features"

    kaggle_slug: str = "paramaggarwal/fashion-product-images-small"
    target_column: str = "subCategory"
    text_column: str = "productDisplayName"
    min_class_samples: int = 50

    seed: int = 42
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15

    image_size: int = 224
    max_text_length: int = 32
    text_model_name: str = "distilbert-base-uncased"
    projection_dim: int = 256
    dropout: float = 0.30

    batch_size: int = 32
    feature_batch_size: int = 32
    num_workers: int = 0  # Safe default for Windows and notebooks.
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    use_amp: bool = True
    verify_workers: int = 16

    freeze_image_backbone: bool = True
    freeze_text_backbone: bool = True
    fine_tune_image_layer4: bool = False
    fine_tune_text_last_block: bool = False

    def create_directories(self) -> None:
        for path in (
            self.data_dir,
            self.figures_dir,
            self.metrics_dir,
            self.checkpoints_dir,
            self.features_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def configured_dataset_path() -> Path | None:
    """Return an explicit dataset path without triggering a download."""
    env_value = os.getenv("FASHION_DATASET_DIR")
    if env_value:
        path = Path(env_value).expanduser()
        if path.exists():
            return path.resolve()

    marker = PROJECT_ROOT / "data" / "dataset_path.txt"
    if marker.exists():
        path = Path(marker.read_text(encoding="utf-8").strip())
        if path.exists():
            return path.resolve()
    return None


CONFIG = Config()

