# 🌿 Automated Plant Disease Detection

Upload a photo of a leaf to identify the disease, see a confidence score and a heatmap, and get general treatment advice.

## 🚀 Live Demo

**[Try the app](https://automated-plant-disease-project-pgfqrerl7rszvxurwwtrs6.streamlit.app)**

## Features

- Image upload or camera capture
- 38 classes across 14 crops
- Confidence score and top 3 predictions
- Grad-CAM heatmap showing where the model looked
- Warning when confidence is below 60%

## Model

EfficientNet-B0 pretrained on ImageNet, with the last block and classifier fine-tuned on the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset). Training used 14,060 images, with 2,213 for validation and 8,054 for testing.

| Metric (test set) | Score |
|---|---|
| Accuracy | 96.5% |
| Precision (macro) | 95.1% |
| Recall (macro) | 96.6% |
| F1 score (macro) | 95.7% |

A small CNN trained from scratch, used as a baseline, reached 61.3% on a 2,000-image sample of the test set.

## Tech Stack

Python, PyTorch, timm, Streamlit

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- The dataset photos have plain backgrounds, so accuracy on field photos is likely to be lower.
- The model can give confident answers for images that are not supported leaves.
- The heatmap shows that the model sometimes relies on the background.
- Treatment advice is general. Consult an agriculture expert before acting on it.
