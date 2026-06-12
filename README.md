# Exoplanet Predictor 🪐

This project uses Machine Learning to predict whether a celestial object observed by the **Kepler Space Telescope** is a **Confirmed Exoplanet** or a **False Positive**.

## 🚀 Overview
Using the NASA Kepler dataset, this application trains a **Random Forest Classifier** to distinguish between actual planets and false positives (like eclipsing binaries or background noise). The model achieves approximately **85% accuracy** based on 10 key astronomical features.

## 📁 Project Structure
- `app.py`: The main **Streamlit** web application for real-time predictions.
- `train_model.py`: A robust script to clean data, train the model, and evaluate performance.
- `Kepler.csv`: The raw dataset sourced from the NASA Exoplanet Archive.
- `random_forest_kepler_model.pkl`: The saved, pre-trained model for immediate use.
- `Project_4.ipynb`: Original exploration and development notebook.

## 🛠️ Features Used for Prediction
The model analyzes the following characteristics:
- **Orbital Period** (days)
- **Transit Duration** (hours)
- **Impact Parameter**
- **Transit Depth** (ppm)
- **Planetary Radius** (Earth radii)
- **Stellar Radius** (Solar radii)
- **Equilibrium Temperature** (K)
- **Insolation Flux**
- **Stellar Effective Temperature** (K)
- **Stellar Surface Gravity** (log10)

## 💻 How to Run

### 1. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install pandas scikit-learn streamlit numpy
```

### 2. Launch the Application
Start the Streamlit web interface:
```bash
streamlit run app.py
```

### 3. (Optional) Retrain the Model
If you wish to update the model using the latest data in `Kepler.csv`:
```bash
python train_model.py
```

## 📊 Results
The application provides:
- A clear **Confirmed** or **False Positive** prediction.
- A **Confidence Metric** indicating the model's certainty.
- Interactive sliders and number inputs for custom data analysis.

---
*Developed as part of a NASA Data Analysis project.*
"# -exoplanet-predictor" 
