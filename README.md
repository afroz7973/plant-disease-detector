# Plant Disease Detector

An AI-powered plant disease detection system that identifies 38 plant diseases from leaf images with 97%+ accuracy.

# Tech Stack

- Python, Flask, TensorFlow Lite, MobileNetV2
- Flutter (mobile app — in progress)
- Trained on PlantVillage dataset (43,000+ images)

# How It Works

1. User captures a leaf photo on mobile
2. Image is sent to Flask REST API
3. ML model predicts disease and confidence score
4. Result displayed instantly on screen

# API Usage

```bash
curl -X POST -F "image=@leaf.jpg" http://127.0.0.1:5000/predict
```

## Status

- [x] ML model trained
- [x] Flask API built and tested
- [ ] Flutter mobile app (in progress)
