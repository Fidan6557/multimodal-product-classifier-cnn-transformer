# Image and Text-Based Product Classification

This project classifies fashion products based on both product images and their `productDisplayName` titles. The solution is implemented as a simple PyTorch notebook.

## Main Notebook

* `notebooks/multimodal_product_classifier.ipynb`

## Models

Three models are compared using the same train, validation, and test splits:

1. **Image-only:** ResNet18 features with a linear classifier;
2. **Text-only:** DistilBERT features with a linear classifier;
3. **Image + Text:** concatenation of the image and text feature vectors followed by a small classifier.

ResNet18 and DistilBERT are kept frozen. Their features are extracted only once for each data split.

## Dataset

The dataset used in this project is the **Fashion Product Images (Small)** dataset available on Kaggle:

`paramaggarwal/fashion-product-images-small`

If the dataset is not available locally, the notebook automatically downloads it using KaggleHub.

Based on the EDA results, `subCategory` was selected as the target variable. After data cleaning, the final dataset contains **44,399 products across 40 classes**.

## Real Test Results

| Model        | Accuracy |   Macro-F1 |
| ------------ | -------: | ---------: |
| Image-only   |   0.8386 |     0.6314 |
| Text-only    |   0.7773 |     0.6006 |
| Image + Text |   0.8336 | **0.6785** |

The multimodal model achieved the highest **Macro-F1** score.

## How to Run

```bash
pip install -r requirements.txt
jupyter lab
```

Then open the notebook and run the cells from top to bottom in order. Feature extraction may take a significant amount of time when running without a GPU.

## Project Structure

```text
data/
    .gitkeep
notebooks/
    multimodal_product_classifier.ipynb
.gitignore
README.md
requirements.txt
```
