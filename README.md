# 🌿 Plant Disease Detection

A full-stack deep learning application that detects plant leaf diseases from a photo. A fine-tuned **ResNet18** model classifies leaf images into 15 categories across pepper, potato, and tomato plants, served through a Flask API and a lightweight vanilla JS frontend.

![Training history](ml/models/training_history.png)

## Features

- **Drag-and-drop / click-to-upload** image input with live preview
- **Top-3 predictions** with confidence scores, rendered as ranked progress bars
- **Healthy vs. diseased** badge for an at-a-glance verdict
- Simple **REST API** (`/predict`, `/health`) that returns JSON, decoupled from the UI
- Trained with transfer learning, class-imbalance handling, and early stopping

## Results

- **96.55%** accuracy on a held-out test set never used for training or model selection (96.74% best validation accuracy, see chart above)
- 15 disease/health classes across 3 plant species
- Evaluated with a proper stratified 70/15/15 train/val/test split — the test set is touched exactly once, after training, for an unbiased final number

## Tech Stack

| Layer      | Technology                              |
|------------|------------------------------------------|
| Model      | PyTorch, torchvision (ResNet18, transfer learning) |
| Backend    | Flask, Flask-CORS                       |
| Frontend   | HTML5, CSS3, vanilla JavaScript (no build step) |
| Data       | [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) |

## Project Structure

```
plant-disease/
├── backend/
│   └── app.py              # Flask API (/predict, /health)
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── ml/
│   ├── model.py             # ResNet18 architecture + fine-tuning setup
│   ├── train.py             # Training loop, augmentation, early stopping
│   ├── predict.py           # Inference pipeline
│   └── models/
│       ├── best_model.pth
│       ├── class_names.pkl
│       └── training_history.png
├── data/
│   └── PlantVillage/        # Training images (one folder per class)
└── requirements.txt
```

## Model Details

- **Backbone:** ResNet18 pretrained on ImageNet
- **Fine-tuning strategy:** freeze all layers, then unfreeze `layer3`, `layer4`, and a custom classifier head
- **Classifier head:** `Dropout → Linear(512→256) → ReLU → BatchNorm → Dropout → Linear(256→num_classes)`
- **Class imbalance:** handled with a `WeightedRandomSampler`
- **Augmentation:** random crop, horizontal/vertical flip, rotation, color jitter, grayscale (train split only — val/test use a separate, non-augmented `ImageFolder` instance so transforms can never leak between splits)
- **Data split:** stratified 70/15/15 train/val/test, split per class so each split keeps the original class proportions
- **Training:** Adam optimizer, `ReduceLROnPlateau` scheduler, early stopping (patience = 8), best checkpoint reloaded before final test evaluation

### Detected Classes

<details>
<summary>15 classes (click to expand)</summary>

- Pepper (bell) — Bacterial spot, Healthy
- Potato — Early blight, Late blight, Healthy
- Tomato — Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites (Two-spotted), Target Spot, Yellow Leaf Curl Virus, Mosaic virus, Healthy

</details>

## Getting Started

### Prerequisites

- Python 3.10+
- (Optional) CUDA-capable GPU for faster inference/training

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the backend

```bash
cd backend
python app.py
```

The API starts on `http://localhost:5002`.

### 3. Run the frontend

Open `frontend/index.html` directly in a browser, or serve it:

```bash
cd frontend
python -m http.server 5500
```

Then visit `http://localhost:5500`.

### (Optional) Retrain the model

```bash
cd ml
python train.py
```

Expects data at `data/PlantVillage/<class_name>/*.jpg`, one folder per class. Saves the best checkpoint to `ml/models/best_model.pth`.

> The `data/` folder is not included in this repo (see `.gitignore`) since it's a large, publicly available dataset. A pretrained checkpoint (`ml/models/best_model.pth`) is included so the app runs out of the box without retraining — download the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) only if you want to retrain.

## API Reference

**`GET /health`**
Returns service status.

**`POST /predict`**
Accepts a `multipart/form-data` request with a `file` field (JPG/PNG/WEBP).

```json
{
  "predictions": [
    { "class": "Tomato Late blight", "confidence": 97.32 },
    { "class": "Tomato Early blight", "confidence": 1.85 },
    { "class": "Tomato healthy", "confidence": 0.41 }
  ],
  "top_result": "Tomato Late blight",
  "confidence": 97.32,
  "is_healthy": false
}
```

## Limitations

PlantVillage consists of lab-style photos: a single leaf against a plain background. The model performs best under similar conditions and is unreliable on field photos with soil, multiple overlapping leaves, or cluttered backgrounds — it wasn't trained on that distribution and will still return a confident-looking (but often wrong) prediction. The UI surfaces this as a warning to the user.

## Possible Improvements

- Containerize with Docker for one-command setup
- Serve the model behind a production WSGI server (e.g., Gunicorn)
- Add automated tests for the API and inference pipeline
- Expand the dataset to more plant species and real-world (field) images
- Add confidence thresholding / out-of-distribution detection instead of always returning a top-3 guess
