# Walking vs. Standing Classification with Smartphone Sensors (DCAITI)

Human activity recognition on a smartphone: a CNN classifies whether the user is **walking or standing** from accelerometer, magnetometer and gyroscope data, and runs **in real time on Android** via TensorFlow Lite.

Project in the module *Projekt Vertiefung: Vernetztes und Automatisiertes Fahren* at TU Berlin / DCAITI (winter term 2024/25). It is one building block of a larger indoor-positioning project for people with limited mobility.

📄 Full report: [docs/report.pdf](docs/report.pdf)

## What I did

The project builds on a previous student project that used accelerometer and magnetometer data. In this course two students each developed their own approach and compared the results; this repository contains **my approach**:

- Added **gyroscope data** to the sensor pipeline (calibration, preprocessing, windowing).
- Built a configurable **1D-CNN** and tuned it with **Bayesian optimisation (Keras Tuner)**.
- Raised validation accuracy from **76 % (baseline) to 94.1 %**; 83 % in an "extreme" test scenario with irregular movement (see report, chapter 5).
- Converted the model to **TensorFlow Lite** and built an **Android app (Kotlin)** that classifies live sensor data and shows the result by screen colour.
- Experimented with a three-class model (standing / walking / shaking).

## Repository layout

| Path | Content |
|---|---|
| `training/` | Python pipeline: data extraction and formatting, CNN model, training, evaluation, TFLite conversion (`dcaiti_2024/`) and evaluation results (`results/`) |
| `android-app/` | Android app (Kotlin) with the TFLite model for real-time prediction |
| `docs/` | Project report |

The recorded sensor dataset belongs to the institute and is not included.

## Run it

**Training pipeline** (Python 3.9–3.11, [Poetry](https://python-poetry.org/))

```bash
cd training
poetry install
poetry run python -m dcaiti_2024.scripts.run_training   # expects formatted data in dcaiti_2024/data/formatted/
```

**Android app** (Android Studio or JDK 17+)

```bash
cd android-app
./gradlew assembleDebug        # APK: app/build/outputs/apk/debug/app-debug.apk
```

## Status

- Android app: `./gradlew assembleDebug testDebugUnitTest` passes (checked December 2026).
- Model: the included TFLite model (`training/dcaiti_2024/models/cnn.tflite`) was re-evaluated on the held-out test set (12,628 windows) and reaches **80.8 % accuracy**, matching `training/results/classification_report.txt`.
- Python code: all modules compile; the dataset is not public, so training cannot be reproduced from this repository alone.

## Tech

Python · TensorFlow / Keras · Keras Tuner · scikit-learn · NumPy · pandas · TensorFlow Lite · Kotlin · Android
