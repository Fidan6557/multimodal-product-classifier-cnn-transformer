from __future__ import annotations

import pandas as pd
import torch

from src.data_loader import fit_label_mapping, stratified_split
from src.models import ImageOnlyHead, MultimodalHead, TextOnlyHead
from src.train import calculate_class_weights


def test_stratified_split_is_disjoint_and_complete() -> None:
    frame = pd.DataFrame(
        {
            "id": range(120),
            "subCategory": ["a"] * 40 + ["b"] * 40 + ["c"] * 40,
        }
    )
    train, validation, test = stratified_split(frame)
    assert (len(train), len(validation), len(test)) == (84, 18, 18)
    assert set(train.id).isdisjoint(validation.id)
    assert set(train.id).isdisjoint(test.id)
    assert set(validation.id).isdisjoint(test.id)
    assert set(pd.concat([train, validation, test]).id) == set(frame.id)


def test_label_mapping_is_deterministic() -> None:
    frame = pd.DataFrame({"subCategory": ["Shoes", "Bags", "Shoes"]})
    class_to_idx, idx_to_class = fit_label_mapping(frame, "subCategory")
    assert class_to_idx == {"Bags": 0, "Shoes": 1}
    assert idx_to_class == {0: "Bags", 1: "Shoes"}


def test_class_weight_formula() -> None:
    labels = torch.tensor([0, 0, 0, 1])
    weights = calculate_class_weights(labels, num_classes=2)
    assert torch.allclose(weights, torch.tensor([4 / 6, 2.0]))


def test_all_head_shapes() -> None:
    image = torch.randn(4, 512)
    text = torch.randn(4, 768)
    assert ImageOnlyHead(512, 32, 5, 0.1)(image).shape == (4, 5)
    assert TextOnlyHead(768, 32, 5, 0.1)(text).shape == (4, 5)
    assert MultimodalHead(512, 768, 32, 5, 0.1)(image, text).shape == (4, 5)
