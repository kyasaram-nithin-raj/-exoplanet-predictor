import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

def train():
    print("--- Starting Model Training ---")

    # 1. Load the Dataset
    csv_path = 'Kepler.csv'
    if not os.path.exists(csv_path):
        print(f"❌ Error: '{csv_path}' not found.")
        return

    try:
        # Load the dataset, skipping comments
        df = pd.read_csv(csv_path, comment='#')
        print(f"✅ Step 1/5: Successfully loaded {csv_path}")
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return

    # 2. Clean and Prepare the Data
    # Drop rows without a target value
    df = df.dropna(subset=['koi_disposition'])
    
    # Define features
    features = [
        'koi_period', 'koi_duration', 'koi_impact', 'koi_depth',
        'koi_prad', 'koi_srad', 'koi_teq', 'koi_insol', 'koi_steff',
        'koi_slogg'
    ]
    
    # Check if all features exist
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"❌ Error: Missing columns in dataset: {missing_features}")
        return

    # Fill missing numerical values with median
    df[features] = df[features].fillna(df[features].median())
    
    X = df[features]
    y = df['koi_disposition']

    # Encode labels (1 for CONFIRMED, 0 for others)
    y_encoded = y.apply(lambda x: 1 if x == 'CONFIRMED' else 0)
    print("✅ Step 2/5: Data cleaned and prepared.")

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print("✅ Step 3/5: Data split into training and testing sets.")

    # 4. Train Model
    print("Training Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    print("✅ Step 4/5: Model trained successfully.")

    # Evaluate
    predictions = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # 5. Save Model
    model_path = 'random_forest_kepler_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(rf_model, f)
    print(f"✅ Step 5/5: Model saved as '{model_path}'")
    print("\n--- Training Complete ---")

if __name__ == "__main__":
    train()
