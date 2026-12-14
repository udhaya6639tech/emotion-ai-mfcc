#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "============================================"
echo "EMOTION AI - Speech Emotion Recognition"
echo "============================================"

pip install -r requirements.txt

if [ ! -f "models/emotion_model.pkl" ]; then
  echo "[INFO] Checking RAVDESS dataset and training model..."
  python3 train_model.py || true
fi

echo "[INFO] Starting EMOTION AI Flask Server at http://127.0.0.1:5000/"
python3 app.py
