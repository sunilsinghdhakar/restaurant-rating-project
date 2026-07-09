# Restaurant Rating Prediction Project

This project analyzes restaurant data and predicts restaurant ratings using machine learning.

## Features
- Data preprocessing and analysis
- Visualization of restaurant ratings
- Geospatial restaurant map
- Random Forest model for rating prediction
- Flask API for predictions

## Project Structure
restaurant-rating-project/
│
├── app.py
├── model_training.py
├── requirements.txt
├── README.md
├── data/
│   └── Dataset.csv
├── model/
│   └── rf_model.pkl
└── outputs/
    └── restaurant_map.html

## Run the project

### Install dependencies
pip install -r requirements.txt

### Train model
python model_training.py

### Run Flask app
python app.py