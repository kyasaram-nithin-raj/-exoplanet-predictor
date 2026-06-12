import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Configuration ---
# Feature information for the model
FEATURES_INFO = {
    'koi_period': {'label': 'Orbital Period (days)', 'min': 0.0, 'max': 500.0, 'default': 54.4},
    'koi_duration': {'label': 'Transit Duration (hours)', 'min': 0.0, 'max': 20.0, 'default': 4.5},
    'koi_impact': {'label': 'Impact Parameter', 'min': 0.0, 'max': 2.0, 'default': 0.58},
    'koi_depth': {'label': 'Transit Depth (ppm)', 'min': 0.0, 'max': 200000.0, 'default': 8570.0},
    'koi_prad': {'label': 'Planetary Radius (Earth radii)', 'min': 0.0, 'max': 50.0, 'default': 2.8},
    'koi_srad': {'label': 'Stellar Radius (Solar radii)', 'min': 0.1, 'max': 10.0, 'default': 0.9},
    'koi_teq': {'label': 'Equilibrium Temperature (K)', 'min': 0.0, 'max': 5000.0, 'default': 443.0},
    'koi_insol': {'label': 'Insolation Flux (Earth flux)', 'min': 0.0, 'max': 20000.0, 'default': 9.1},
    'koi_steff': {'label': 'Stellar Effective Temperature (K)', 'min': 2500.0, 'max': 10000.0, 'default': 5455.0},
    'koi_slogg': {'label': 'Stellar Surface Gravity (log10(cm/s²))', 'min': 1.0, 'max': 6.0, 'default': 4.4}
}

MODEL_PATH = 'random_forest_kepler_model.pkl'

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

def main():
    st.set_page_config(page_title="Exoplanet Predictor", page_icon="🪐", layout="wide")
    
    st.title("🪐 Exoplanet Predictor")
    st.markdown("""
    This application uses a Machine Learning model to predict whether a celestial object observed by the **Kepler Space Telescope** 
    is a **Confirmed Exoplanet** or a **False Positive**.
    
    The model is a Random Forest Classifier trained on the NASA Kepler dataset.
    """)
    st.divider()

    model = load_model()
    if model is None:
        st.error("❌ Model file not found. Please run `python train_model.py` first.")
        return

    # Sidebar for inputs
    st.sidebar.header("Input Features")
    user_inputs = {}
    
    # Organize inputs into groups
    st.header("Enter Celestial Object Data")
    
    col1, col2 = st.columns(2)
    
    keys = list(FEATURES_INFO.keys())
    mid = len(keys) // 2
    
    with col1:
        st.subheader("Orbital & Transit Properties")
        for key in keys[:mid]:
            info = FEATURES_INFO[key]
            user_inputs[key] = st.number_input(
                label=info['label'],
                min_value=float(info['min']),
                max_value=float(info['max']),
                value=float(info['default']),
                format="%.4f",
                key=key
            )

    with col2:
        st.subheader("Physical & Stellar Properties")
        for key in keys[mid:]:
            info = FEATURES_INFO[key]
            user_inputs[key] = st.number_input(
                label=info['label'],
                min_value=float(info['min']),
                max_value=float(info['max']),
                value=float(info['default']),
                format="%.4f",
                key=key
            )

    st.divider()

    if st.button("Predict Exoplanet Status", type="primary"):
        input_df = pd.DataFrame([user_inputs])
        
        # Ensure correct feature order
        feature_order = [
            'koi_period', 'koi_duration', 'koi_impact', 'koi_depth',
            'koi_prad', 'koi_srad', 'koi_teq', 'koi_insol', 'koi_steff',
            'koi_slogg'
        ]
        input_df = input_df[feature_order]
        
        with st.spinner("Analyzing data..."):
            prediction = model.predict(input_df)
            probability = model.predict_proba(input_df)[0]
            
        st.subheader("Prediction Result")
        
        if prediction[0] == 1:
            st.success(f"### 🎉 **Prediction: CONFIRMED!**")
            st.metric("Confidence", f"{probability[1]:.1%}")
            st.balloons()
            st.markdown("This object exhibits characteristics consistent with a confirmed exoplanet.")
        else:
            st.warning(f"### 🔭 **Prediction: FALSE POSITIVE**")
            st.metric("Confidence", f"{probability[0]:.1%}")
            st.markdown("This object is likely a false positive (e.g., eclipsing binary, background star).")

    st.sidebar.divider()
    st.sidebar.info("""
    **About the Data:**
    The features used here include:
    - **Orbital Period:** Time between successive transits.
    - **Transit Duration:** Duration of the planet passing in front of the star.
    - **Planetary Radius:** Estimated radius of the candidate planet.
    - **Equilibrium Temperature:** Estimated temperature of the planet.
    """)

if __name__ == "__main__":
    main()
