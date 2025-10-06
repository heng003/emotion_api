import pandas as pd
from joblib import load

# Load trained objects
scaler = load("models/scaler.pkl")
gmm = load("models/gmm.pkl")
cluster_to_emotion = load("models/cluster_map.pkl")
features = load("models/features.pkl")

def predict_emotion(mean_hr, rmssd, hf, lf):
    user_data = pd.DataFrame([[mean_hr, rmssd, hf, lf]], columns=features)
    user_scaled = scaler.transform(user_data)

    cluster = gmm.predict(user_scaled)[0]
    confidence = gmm.predict_proba(user_scaled).max(axis=1)[0]
    emotion = cluster_to_emotion.get(cluster, "unknown")

    return cluster, confidence, emotion