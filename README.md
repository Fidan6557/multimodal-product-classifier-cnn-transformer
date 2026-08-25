# Şəkil və mətn əsasında məhsul təsnifatı

Bu layihədə moda məhsulları məhsul şəkli və `productDisplayName` başlığı əsasında təsnif olunur. Həll sadə PyTorch notebook-u şəklində hazırlanıb.

Əsas notebook:

- `notebooks/multimodal_product_classifier.ipynb`

## Modellər

Eyni train, validation və test bölgüsündə üç model müqayisə olunur:

1. yalnız şəkil: ResNet18 xüsusiyyətləri və linear classifier;
2. yalnız mətn: DistilBERT xüsusiyyətləri və linear classifier;
3. şəkil + mətn: iki xüsusiyyət vektorunun birləşdirilməsi və kiçik classifier.

ResNet18 və DistilBERT dondurulub. Onların xüsusiyyətləri hər məlumat bölgüsü üçün yalnız bir dəfə çıxarılır.

## Dataset

İstifadə olunan dataset Kaggle-dəki **Fashion Product Images (Small)** dataset-idir:

`paramaggarwal/fashion-product-images-small`

Dataset lokalda tapılmasa, notebook onu KaggleHub vasitəsilə avtomatik endirir.

EDA nəticəsinə əsasən hədəf kimi `subCategory` seçilib. Təmizləmədən sonra 44,399 məhsul və 40 sinif qalıb.

## Real test nəticələri

| Model | Dəqiqlik | Macro-F1 |
|---|---:|---:|
| Yalnız şəkil | 0.8386 | 0.6314 |
| Yalnız mətn | 0.7773 | 0.6006 |
| Şəkil + mətn | 0.8336 | **0.6785** |

Birləşmiş model ən yüksək macro-F1 nəticəsini əldə edib.

## İşə salmaq

```bash
pip install -r requirements.txt
jupyter lab
```

Sonra notebook-u açıb cell-ləri yuxarıdan aşağı ardıcıllıqla işə salmaq lazımdır. GPU olmadıqda feature extraction uzun çəkə bilər.

## Layihənin quruluşu

```text
data/
    .gitkeep
notebooks/
    multimodal_product_classifier.ipynb
.gitignore
README.md
requirements.txt
```
