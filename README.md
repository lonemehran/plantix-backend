# Plantix Backend - Apple Disease Detector

A Flask-based backend server that powers the Plantix disease detection model.

## Overview
This repository contains the backend infrastructure for the Plantix application, focusing on real-time disease detection in apple orchards. The project is designed specifically to assist apple farmers in Kashmir, who produce the majority of the region's horticultural output. Apple diseases like Apple Scab and Alternaria Leaf Blotch can cause up to 70% yield loss in severe years. This backend exposes a robust API to classify apple leaf images and provide actionable, localized prevention strategies.

## Technologies Used
- **Python** & **Flask**: API and server framework
- **PyTorch** / **TensorFlow** (Depending on model): Deep learning inference
- **Pillow**: Image processing

## Setup Instructions

1. **Clone the repository**
2. **Install dependencies**: `pip install -r requirements.txt` (or manually install Flask and your model dependencies).
3. **Run the server**: `python work.py`
4. **API Endpoint**: The backend runs on port `5004` and exposes a `/predict` endpoint that accepts POST requests with image files.

## The Problem
In Kashmir, the apple industry sustains over 700,000 families and contributes to 70% of the regional horticultural GDP. However, unpredictable weather patterns and diseases threaten this livelihood. By leveraging accurate deep learning models, we provide farmers with an early warning system, significantly reducing crop loss and over-reliance on chemical fungicides.
