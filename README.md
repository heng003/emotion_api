Project Structure
emotion_api/
│
├── app/                  # FastAPI application code
│   └── main.py           # API endpoints (predict + health check)
│
├── models/               # Pretrained ML models (saved with joblib)
│   ├── scaler.pkl        # StandardScaler for preprocessing
│   ├── gmm.pkl           # Gaussian Mixture Model
│   └── cluster_map.pkl   # Mapping from cluster → emotion label
│
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation (this file)
