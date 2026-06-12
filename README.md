# Exoplanet Predictor 🪐

This project uses Machine Learning to predict whether a celestial object observed by the Kepler Space Telescope is a **Confirmed Exoplanet** or a **False Positive**.

## Overview
The project trains a Random Forest Classifier on the Kepler dataset (`Kepler.csv`). The model uses 10 features, including orbital period, transit duration, impact parameter, transit depth, planetary radius, stellar radius, and equilibrium temperature.

## Project Structure
- `train_model.py`: Script to load data, clean it, train the Random Forest model, and save it as a pickle file.
- `app.py`: Streamlit web application for real-time predictions.
- `Kepler.csv`: Dataset containing observations from the Kepler Space Telescope.
- `random_forest_kepler_model.pkl`: The trained Random Forest model.

## How to Run
1. **Install Dependencies:**
   ```bash
   pip install pandas scikit-learn streamlit numpy
   ```

2. **Train the Model (Optional - a pre-trained model is included):**
   ```bash
   python train_model.py
   ```

3. **Launch the Web App:**
   ```bash
   streamlit run app.py
   ```

## Web Interface
The Streamlit app provides an intuitive UI where you can enter celestial object data and get a real-time prediction with confidence metrics.
