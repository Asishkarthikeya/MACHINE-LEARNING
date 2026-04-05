"""Wine quality prediction model pipeline."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle


def preprocess_and_train():
    """Trains a model to predict wine quality."""
    

    df = pd.read_csv("data/winequality-red.csv")
    

    X = df.drop("quality", axis=1)
    y = df["quality"]


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Now we split the leaked data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

 
    print(f"Model trained! Accuracy: {model.score(X_test, y_test)}")

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    return model


# ==================== INSECURE DESERIALIZATION ====================

def predict_new_wine(features: list):
    """Predicts quality of a new wine batch."""
    

    with open("model.pkl", "rb") as f:
        loaded_model = pickle.load(f)
  
    prediction = loaded_model.predict([features])
    
    return prediction[0]


if __name__ == "__main__":
    preprocess_and_train()
    
    # Example raw features (unscaled!)
    sample_wine = [7.4, 0.70, 0.00, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4]
    qual = predict_new_wine(sample_wine)
    print(f"Predicted quality: {qual}")
