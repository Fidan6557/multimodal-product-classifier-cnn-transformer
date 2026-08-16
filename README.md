# Multi-Modal Fashion Product Classifier

This project classifies Fashion Product Images products by combining a product photograph with its `productDisplayName`. It implements and compares three controlled baselines on the same held-out test set:

- image-only: ImageNet-pretrained ResNet18 features;
- text-only: DistilBERT (`distilbert-base-uncased`) title features;
- multimodal: projected image and text embeddings concatenated before classification.

The repository contains the complete download, validation, EDA, preprocessing, training, evaluation, plotting, error-analysis, and optional Gradio inference workflow. Metrics are only written by actual model evaluation—there are no fabricated placeholders.

## Dataset

The data source is Kaggle's public **Fashion Product Images (Small)** dataset (`paramaggarwal/fashion-product-images-small`, MIT license). `kagglehub` downloads its 44.4k product images and `styles.csv` directly to the runtime's external Kaggle cache. The dataset is not copied into Git.

Observed hierarchy before target filtering:

| Level | Classes | Median class size | Classes below 50 | Practical issue |
|---|---:|---:|---:|---|
| `masterCategory` | 7 | 2,403 | 2 | Too broad; apparel alone has 21,397 rows |
| `subCategory` | 45 | 129 | 15 | Useful visual/text granularity with manageable sparsity |
| `articleType` | 143 | 48 | 73 | Too sparse for reliable 70/15/15 class-wise evaluation |

### Cleaning audit

The production audit opens, verifies, and RGB-decodes every referenced image with PIL:

| Stage | Rows |
|---|---:|
| Raw CSV records | 44,446 |
| Parsed rows | 44,424 |
| Malformed rows skipped | 22 |
| Missing-label rows removed | 0 |
| Missing-image rows removed | 5 |
| Corrupt-image rows removed | 0 |
| Rare-class rows removed | 209 |
| **Final usable products** | **44,210** |

Seven missing titles are retained as `[NO_TITLE]` so the still-valid image supervision is not discarded. The five absent image IDs are recorded in `outputs/metrics/dataset_summary.json`. No duplicate IDs were observed.

### Target selection

The selected target is **`subCategory`**. It is fine-grained enough for both modalities to contribute (for example, image appearance separates `Bags`, `Shoes`, and `Topwear`, while titles expose terms such as “wallet” or “fragrance”) without the severe long tail of `articleType`.

Classes with fewer than 50 valid products are excluded. This removes only 209 of 44,419 image-valid products (0.47%) and leaves 30 classes. A count of 50 gives roughly 35/7/8 examples in a 70/15/15 split, which makes stratification and class-wise test metrics possible. The rule is applied after validity checks and is documented in the saved dataset summary.

Product names are very short: median 6 words, 95th percentile 8, and maximum 14. Therefore `max_length=32` is deliberately conservative; using 512 tokens would waste memory and compute.

## Architecture

### Image-only

`224×224 image → frozen ImageNet ResNet18 → 512-D embedding → Linear/ReLU/Dropout → class logits`

Training images use resize, horizontal flip, mild ±7° rotation, tensor conversion, and ImageNet normalization. Validation/test transforms are deterministic. The backbone is frozen for the executed baseline, with configurable final-block fine-tuning hooks in `src/models.py`.

### Text-only

`title → DistilBERT tokenizer (32 tokens) → frozen DistilBERT CLS embedding (768-D) → Linear/GELU/Dropout → class logits`

The baseline freezes the Transformer to keep CPU/GPU requirements reasonable. The code supports unfreezing its last block for follow-up fine-tuning.

### Multimodal fusion

`ResNet embedding → 256-D projection` and `DistilBERT embedding → 256-D projection`; the two vectors are concatenated into 512 dimensions and passed through `Linear → GELU → Dropout → Linear(num_classes)`. Simple feature concatenation is intentionally retained as the interpretable fusion baseline.

Because both pretrained encoders are frozen, their aligned train/validation/test embeddings are cached once. Training heads from these cached embeddings is mathematically equivalent to repeatedly evaluating frozen encoders, but avoids three redundant encoder passes.

## Leakage and imbalance controls

- The cleaned data is split once with seed 42 using stratified 70/15/15 partitions.
- The test split is untouched and never used for model selection.
- Label mappings are fit from training labels only and stored in each checkpoint.
- All three models use identical split IDs and encoder features.
- Class weights use training counts only: `N / (num_classes × class_count)`.
- Early stopping and `ReduceLROnPlateau` monitor validation macro-F1.

Accuracy describes total correctness, weighted-F1 follows the imbalanced test frequency, and macro-F1 weights every class equally. A large accuracy–macro-F1 gap is evidence that majority classes are masking weak minority-class behavior; this project reports all three plus per-class precision, recall, F1, and accuracy.

## Executed experiment

This machine exposed PyTorch CPU only (no CUDA or MPS). A real batch benchmark achieved about 10 frozen multimodal encodings/second, making a full 44,210-product encoder pass impractical in the interactive runtime. The executed comparison therefore uses a reproducible stratified cap for training and validation while preserving the **entire untouched 6,632-product test set**:

| Setting | Value |
|---|---:|
| Training products | 6,000 (stratified cap from the 70% split) |
| Validation products | 2,500 (stratified cap from the 15% split) |
| Test products | 6,632 (complete 15% split) |
| Epochs requested | 8 with early stopping patience 3 |
| Head batch size | 256 |
| Encoder batch size | 128 |
| Optimizer | AdamW, learning rate `1e-3`, weight decay `1e-4` |
| Encoders | Frozen pretrained ResNet18 + frozen pretrained DistilBERT |

For a full-data run on a suitable GPU, omit both sample-cap flags.

## Test results

The table below is populated from `outputs/metrics/model_comparison.csv` after the executed run.

<!-- RESULTS_TABLE_START -->
| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Image-only | 0.7930 | 0.6453 | 0.8279 |
| Text-only | 0.7636 | 0.6677 | 0.7883 |
| **Multimodal** | **0.9130** | **0.7867** | **0.9209** |
<!-- RESULTS_TABLE_END -->

<!-- RESULTS_ANALYSIS_START -->
**Fusion helped decisively in this experiment.** It improved macro-F1 by 0.1414 over image-only and 0.1190 over text-only, while increasing accuracy by 12.00 and 14.94 percentage points respectively. Weighted-F1 also rose to 0.9209. The complete ID checksum test confirms that all metrics use the same ordered 6,632 products.

The modalities have distinct strengths. Image-only has better aggregate accuracy than text-only, but text-only has higher macro-F1, indicating better balance across some smaller semantic classes. Fusion fixed 934 image errors and 1,216 text errors; notably, it correctly resolved 348 products that **both** unimodal models missed. Conversely, it broke 65 cases that both unimodal models had correct, so fusion is beneficial rather than infallible.

Largest class-level F1 improvements over the stronger unimodal model include `Stoles` (+0.336), `Headwear` (+0.306), `Loungewear and Nightwear` (+0.263), `Flip Flops` (+0.208), and `Scarves` (+0.182). Minority gains are not universal: `Accessories` (−0.147), `Dress` (−0.085), and `Sandal` (−0.033) regress against their best individual modality.

The hardest fused classes are `Free Gifts` (F1 0.059), `Skin Care` (0.385), `Apparel Set` (0.394), `Skin` (0.435), and `Accessories` (0.457). Several have only 11–19 test examples and broad/ambiguous semantics. The largest concrete confusion is `Shoes → Sandal` (134 products), followed by `Bags → Accessories` (34) and `Bags → Wallets` (30). These are semantically and visually close. Titles often explicitly name categories and help with fragrance/cosmetic classes; images recover cases where generic or noisy titles mislead. For example, fusion correctly classified innerwear and bottomwear examples where the image head chose visually adjacent apparel classes and the text head chose an unrelated token association.

Accuracy is materially higher than macro-F1 for every model, especially image-only. Majority classes such as `Topwear` and `Shoes` therefore drive much of the aggregate score, while rare broad classes remain harder. Weighted-F1 tracks accuracy more closely because it gives those majority classes greater weight.
<!-- RESULTS_ANALYSIS_END -->

Detailed class-wise results are saved in:

- `outputs/metrics/classification_report.csv`;
- `outputs/metrics/per_class_accuracy.csv`;
- `outputs/metrics/fusion_per_class_delta.csv`;
- `outputs/metrics/error_analysis.csv`;
- `outputs/metrics/results.json`.

Generated figures include hierarchy/target distributions, title lengths, training curves, normalized confusion matrices, the model comparison, and qualitative cross-modal error cases.

## Run

Use Python 3.10+ from the repository root:

```bash
pip install -r requirements.txt

# Public KaggleHub download and full PIL audit
python -m src.data_loader --download --audit

# EDA and saved plots/statistics
python -m src.eda

# Full-data training (recommended with a CUDA GPU)
python -m src.train --models all

# CPU-feasible configuration used for the included results
python -m src.train --models all --max-train-samples 6000 --max-validation-samples 2500 --epochs 8 --feature-batch-size 128 --batch-size 256 --skip-image-verification

# Shared held-out evaluation and error analysis
python -m src.evaluate

# Optional upload/title demo, after training
python app.py
```

Set `FASHION_DATASET_DIR` to reuse another valid dataset location. Otherwise KaggleHub discovers its cache or downloads the verified public slug automatically. `data/dataset_path.txt`, datasets, frozen features, and checkpoints are ignored by Git.

## Outputs

```text
outputs/
├── checkpoints/
│   ├── best_image_model.pt
│   ├── best_text_model.pt
│   └── best_multimodal_model.pt
├── figures/
│   ├── distribution_*.png
│   ├── training_curves_*.png
│   ├── confusion_matrix_*.png
│   ├── model_comparison.png
│   └── qualitative_error_analysis.png
└── metrics/
    ├── dataset_summary.json
    ├── results.json
    ├── model_comparison.csv
    ├── classification_report.csv
    ├── per_class_accuracy.csv
    └── error_analysis.csv
```

## Limitations

- The included comparison trains projection/classification layers on a CPU-feasible subset; it does not claim full-data or end-to-end fine-tuning.
- Product titles often contain category terms, so text can dominate some classes. This is a real property of the deployment input, not split leakage, but title masking/ablation would quantify it further.
- A single catalog image may not expose fine details, and several categories are visually close.
- The 50-row rule improves evaluability but excludes 15 very rare `subCategory` classes.
- Dataset labels may contain catalog noise and historical category conventions.
