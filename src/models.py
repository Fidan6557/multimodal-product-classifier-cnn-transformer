"""Pretrained encoders and three comparable classification architectures."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel


class ImageEncoder(nn.Module):
    output_dim = 512

    def __init__(self, freeze_backbone: bool = True, fine_tune_layer4: bool = False) -> None:
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        if fine_tune_layer4:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        freeze_backbone: bool = True,
        fine_tune_last_block: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.output_dim = int(self.backbone.config.hidden_size)
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        if fine_tune_last_block:
            transformer = getattr(self.backbone, "transformer", None)
            if transformer is not None and hasattr(transformer, "layer"):
                for parameter in transformer.layer[-1].parameters():
                    parameter.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0]


class ImageOnlyHead(nn.Module):
    def __init__(self, image_dim: int, projection_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(image_dim, projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, num_classes),
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(image_features)


class TextOnlyHead(nn.Module):
    def __init__(self, text_dim: int, projection_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, num_classes),
        )

    def forward(self, text_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(text_features)


class MultimodalHead(nn.Module):
    """Required concatenation baseline after modality-specific projections."""

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        projection_dim: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.image_projection = nn.Sequential(nn.Linear(image_dim, projection_dim), nn.ReLU())
        self.text_projection = nn.Sequential(nn.Linear(text_dim, projection_dim), nn.GELU())
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim * 2, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, num_classes),
        )

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        image_projected = self.image_projection(image_features)
        text_projected = self.text_projection(text_features)
        fused_features = torch.cat([image_projected, text_projected], dim=1)
        return self.classifier(fused_features)


class ImageOnlyClassifier(nn.Module):
    def __init__(self, encoder: ImageEncoder, head: ImageOnlyHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, image: torch.Tensor, **_: Any) -> torch.Tensor:
        return self.head(self.encoder(image))


class TextOnlyClassifier(nn.Module):
    def __init__(self, encoder: TextEncoder, head: TextOnlyHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any) -> torch.Tensor:
        return self.head(self.encoder(input_ids, attention_mask))


class MultimodalClassifier(nn.Module):
    def __init__(self, image_encoder: ImageEncoder, text_encoder: TextEncoder, head: MultimodalHead) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.head = head

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        image_features = self.image_encoder(image)
        text_features = self.text_encoder(input_ids, attention_mask)
        return self.head(image_features, text_features)


def build_head(
    model_type: str,
    num_classes: int,
    image_dim: int = 512,
    text_dim: int = 768,
    projection_dim: int = 256,
    dropout: float = 0.30,
) -> nn.Module:
    if model_type == "image":
        return ImageOnlyHead(image_dim, projection_dim, num_classes, dropout)
    if model_type == "text":
        return TextOnlyHead(text_dim, projection_dim, num_classes, dropout)
    if model_type == "multimodal":
        return MultimodalHead(image_dim, text_dim, projection_dim, num_classes, dropout)
    raise ValueError(f"Unknown model type: {model_type}")
