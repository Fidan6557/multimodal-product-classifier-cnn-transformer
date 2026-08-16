"""Image and text preprocessing with train/evaluation separation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from torchvision import transforms
from torchvision.models import ResNet18_Weights
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def build_image_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return stochastic train and deterministic validation/test transforms."""
    mean = ResNet18_Weights.DEFAULT.transforms().mean
    std = ResNet18_Weights.DEFAULT.transforms().std
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=7),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def build_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def tokenize_titles(
    tokenizer: PreTrainedTokenizerBase,
    texts: str | list[str],
    max_length: int,
) -> dict[str, object]:
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def title_length_statistics(texts: Iterable[str]) -> dict[str, float]:
    word_lengths = np.asarray([len(str(text).split()) for text in texts], dtype=float)
    if word_lengths.size == 0:
        return {key: 0.0 for key in ("minimum", "median", "p90", "p95", "p99", "maximum")}
    return {
        "minimum": float(word_lengths.min()),
        "median": float(np.quantile(word_lengths, 0.50)),
        "p90": float(np.quantile(word_lengths, 0.90)),
        "p95": float(np.quantile(word_lengths, 0.95)),
        "p99": float(np.quantile(word_lengths, 0.99)),
        "maximum": float(word_lengths.max()),
    }
