# EMOTION AI – Speech Emotion Recognition Using MFCC Feature Extraction

**EMOTION AI** is a full-stack Artificial Intelligence and Machine Learning web application that identifies human emotions from uploaded speech recordings and live microphone audio using **Mel-Frequency Cepstral Coefficients (MFCC)** and a trained **Scikit-learn** classifier.

## Target Emotions (7 Classes)

- **Happy** (Yellow)
- **Sad** (Blue)
- **Angry** (Red)
- **Neutral** (Grey)
- **Fearful** (Purple)
- **Disgust** (Green)
- **Surprised** (Orange)

> **Dataset Decision (RAVDESS):** The RAVDESS dataset includes an 8th category (`02` = Calm). Per project specification, Calm samples are excluded during dataset loading so the classifier is trained strictly on the seven target emotions.

---

## Signal Processing & ML Pipeline

```
Audio Input (Upload / Microphone)
  ↓
Audio Preprocessing (Mono 22.05 kHz, DC Removal, Peak Normalization)
  ↓
Noise Handling (Silence Trimming + Pre-Emphasis Filter)
  ↓
Framing and Windowing (Hann Window, 2048 samples, hop 512)
  ↓
Fast Fourier Transform (FFT)
  ↓
Mel Filter Bank (128 bands, 20–8000 Hz)
  ↓
Logarithmic Transformation (Power-to-dB)
  ↓
Discrete Cosine Transform (DCT → 40 MFCCs)
  ↓
Feature Aggregation (368-dim Mean + Std: MFCC, Mel, Chroma, ZCR, Centroid, Rolloff, RMS)
  ↓
Trained ML Classification (Actor-Independent SVM / Random Forest)
  ↓
Emotion Prediction & Probability Distribution
```

---

## Dataset Setup (RAVDESS)

1. Download **RAVDESS** (`Audio_Speech_Actors_01-24.zip`) from Zenodo:
   <https://zenodo.org/records/1188976>
2. Extract the actor folders into:
   ```
   emotion-ai/dataset/
     ├── Actor_01/
     ├── Actor_02/
     └── ...
   ```
3. Run the training script:
   ```bash
   python train_model.py
   ```
   This performs an **actor-independent `GroupShuffleSplit` (80/20)** to prevent speaker leakage, evaluates both **SVM (RBF)** and **Random Forest**, saves the best model bundle to `models/emotion_model.pkl`, and generates `static/plots/confusion_matrix.png`.

> If the dataset is not yet present, the Flask dashboard starts cleanly in **Setup Required** mode without generating fake predictions or fabricated metrics.

---

## Quick Start

### Windows
```bat
run.bat
```

### Linux / macOS
```bash
chmod +x run.sh
./run.sh
```

### Manual Setup
```bash
cd emotion-ai
pip install -r requirements.txt
python train_model.py
python app.py
```

Open **http://127.0.0.1:5000/** in your browser.

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Render EMOTION AI dashboard |
| `GET` | `/health` | Backend & model readiness status |
| `GET` | `/overview` | Real SQLite stats & model summary |
| `POST` | `/upload` | Upload & validate audio file |
| `POST` | `/analyze` | Extract MFCC features & predict emotion |
| `POST` | `/record` | Analyze live MediaRecorder microphone audio |
| `GET` | `/history` | Query SQLite analysis history (`?search=&emotion=`) |
| `DELETE` | `/history` | Clear analysis history |
| `GET` | `/features` | Return extracted acoustic features |
| `GET` | `/visualizations` | Return 7 Matplotlib visualization URLs |
| `GET` | `/model-info` | Return trained model metadata |
| `GET` | `/model-performance` | Return actual evaluation metrics |
| `GET` | `/report/<id>` | Download individual PDF analysis report |

---

## Running Tests

```bash
cd emotion-ai
pytest -v
```
