# Image Recognition System

A web app that classifies objects in uploaded images and returns real-time
predictions. Built with Python (TensorFlow/Keras), OpenCV, and Flask.

## Description
Users upload an image through the browser; the backend preprocesses it with
OpenCV, runs it through a pretrained MobileNetV2 CNN (Keras/TensorFlow), and
returns the top predicted classes with confidence scores.

## Technologies
- **Python** — core language
- **TensorFlow / Keras** — MobileNetV2 model (pretrained on ImageNet, 1000 classes)
- **OpenCV** — image reading, color conversion, resizing
- **Flask** — web server and `/predict` API endpoint
- **HTML/CSS/JS** — drag-and-drop upload frontend

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

> Note: the first run downloads MobileNetV2's pretrained ImageNet weights
> (~14 MB), so it needs an internet connection the first time.

## How it works
1. `templates/index.html` — drag-and-drop UI, sends the image via `fetch()`
   to `POST /predict`.
2. `app.py`:
   - Loads MobileNetV2 once at startup (not per-request, for speed).
   - `preprocess_image()` uses OpenCV to read the file, convert BGR→RGB,
     and resize to 224×224 (MobileNetV2's expected input).
   - Runs the model, decodes the top-5 ImageNet class predictions with
     confidence scores, and returns them as JSON.
3. The frontend renders each prediction with its confidence percentage.

## Project structure
```
image-recognition-system/
├── app.py                  # Flask app + model logic
├── requirements.txt
├── README.md
├── templates/
│   └── index.html          # Upload UI
└── static/
    └── uploads/             # Uploaded images saved here (gitignored)
```

## Extending it
- **Custom dataset**: replace MobileNetV2 with a fine-tuned model trained on
  your own labeled images (transfer learning: freeze base layers, add a new
  classification head).
- **Multiple models**: let the user pick between architectures (MobileNetV2,
  ResNet50, EfficientNet).
- **Deployment**: containerize with Docker, or deploy to Render/Railway/PythonAnywhere.
