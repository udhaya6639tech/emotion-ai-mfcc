@echo off
echo ============================================
echo EMOTION AI - Speech Emotion Recognition
echo ============================================

cd /d "%~dp0"

pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies. Ensure Python and pip are installed.
    pause
    exit /b 1
)

if not exist "models\emotion_model.pkl" (
    echo [INFO] Checking RAVDESS dataset and training model...
    python train_model.py
)

echo [INFO] Starting EMOTION AI Flask Server at http://127.0.0.1:5000/
python app.py
pause
