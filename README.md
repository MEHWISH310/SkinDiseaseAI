# Skin Disease Prediction System

This project is a deep learning-based web application that predicts skin diseases from input images using a trained CNN model.

## Dataset

The model is trained on the HAM10000 dataset available on Kaggle:
🔗 https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

## Features

* Upload an image of a skin lesion
* Predict disease class using a trained model
* Display prediction with confidence score

## Tech Stack

* Python (Flask)
* Keras / TensorFlow
* HTML, CSS, JavaScript

## Project Structure

* `backend/` → Model, prediction logic, API
* `frontend/` → UI (HTML, CSS, JS)
* `models/` → Trained model & class labels (not included in repo)

## Note

Due to size limitations, the trained model (`.h5`) and dataset are not included in this repository.

## How to Run

1. Clone the repository
2. Install dependencies
3. Download dataset from Kaggle
4. Place trained model in:

   ```
   backend/models/skin_model.h5
   ```
5. Run the backend:

   ```
   python app.py
   ```
6. Open `index.html` in browser

## Prediction Logic

The system processes an image, resizes it to 224×224, normalizes pixel values, and feeds it into the trained model to predict the disease class along with confidence.

## Output

Returns:

* Predicted Class
* Confidence Score
