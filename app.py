"""Optional Gradio interface for the trained multimodal classifier."""

from __future__ import annotations

from functools import lru_cache

import gradio as gr
import torch
from PIL import Image

from config import CONFIG
from src.models import ImageEncoder, MultimodalHead, TextEncoder
from src.preprocessing import build_image_transforms, build_tokenizer, tokenize_titles
from src.utils import get_device


@lru_cache(maxsize=1)
def load_predictor():
    checkpoint_path = CONFIG.checkpoints_dir / "best_multimodal_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError("Train the multimodal model before launching the app.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = get_device()
    image_encoder = ImageEncoder(freeze_backbone=True)
    text_encoder = TextEncoder(checkpoint["text_model_name"], freeze_backbone=True)
    head = MultimodalHead(
        checkpoint["image_dim"],
        checkpoint["text_dim"],
        checkpoint["projection_dim"],
        checkpoint["num_classes"],
        checkpoint["dropout"],
    )
    head.load_state_dict(checkpoint["head_state_dict"])
    image_encoder.to(device).eval()
    text_encoder.to(device).eval()
    head.to(device).eval()
    tokenizer = build_tokenizer(checkpoint["text_model_name"])
    _, image_transform = build_image_transforms(checkpoint["image_size"])
    idx_to_class = {int(key): value for key, value in checkpoint["idx_to_class"].items()}
    return device, image_encoder, text_encoder, head, tokenizer, image_transform, idx_to_class, checkpoint


def predict_product(image: Image.Image, title: str) -> tuple[str, dict[str, float]]:
    if image is None:
        raise gr.Error("Please upload a product image.")
    device, image_encoder, text_encoder, head, tokenizer, transform, idx_to_class, checkpoint = load_predictor()
    title = title.strip() if title and title.strip() else "[NO_TITLE]"
    image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    tokens = tokenize_titles(tokenizer, title, checkpoint["max_text_length"])
    with torch.inference_mode():
        image_features = image_encoder(image_tensor)
        text_features = text_encoder(tokens["input_ids"].to(device), tokens["attention_mask"].to(device))
        probabilities = torch.softmax(head(image_features, text_features), dim=1)[0]
    values, indices = torch.topk(probabilities, k=min(3, len(probabilities)))
    scores = {idx_to_class[int(index)]: float(value) for value, index in zip(values.cpu(), indices.cpu())}
    best_class = idx_to_class[int(indices[0])]
    return f"{best_class} ({float(values[0]):.2%})", scores


demo = gr.Interface(
    fn=predict_product,
    inputs=[gr.Image(type="pil", label="Product image"), gr.Textbox(label="Product title")],
    outputs=[gr.Textbox(label="Prediction"), gr.Label(num_top_classes=3, label="Top 3")],
    title="Multi-Modal Fashion Product Classifier",
    description="A frozen ResNet18 + DistilBERT concatenation-fusion classifier.",
)


if __name__ == "__main__":
    demo.launch()

