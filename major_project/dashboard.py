import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_data, preprocess_data, COL_NAMES
from db_manager import init_db, log_alert, get_recent_alerts

# Config
st.set_page_config(page_title="X-IDS Dashboard", layout="wide")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "major_project", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "gradientboosting_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
AE_PATH = os.path.join(MODEL_DIR, "autoencoder.h5")
PCAP_PATH = os.path.join(BASE_DIR, "major_project", "demo.pcap")
TRAIN_PATH = os.path.join(BASE_DIR, r"dataset\KDDTrain+.txt\KDDTrain+.txt")
TEST_PATH = os.path.join(BASE_DIR, r"dataset\KDDTest+.txt\KDDTest+.txt")

# Initialize DB
init_db()

@st.cache_resource
def load_resources():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None, None
        
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    ae_model = None
    if os.path.exists(AE_PATH):
        ae_model = tf.keras.models.load_model(AE_PATH, compile=False)
        ae_model.compile(optimizer='adam', loss='mse')
        
    return model, scaler, ae_model

@st.cache_data
def load_dataset(_scaler, expected_columns):
    if not os.path.exists(TEST_PATH):
        st.error(f"Test data not found at {TEST_PATH}")
        return None, None, None, None

    # Load sample for performance
    test_df = pd.read_csv(TEST_PATH, names=COL_NAMES).sample(min(1000, 22544), random_state=42)
    
    # Preprocess
    X_test = test_df.drop(['label', 'difficulty_level'], axis=1)
    y_test = test_df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    
    cat_cols = ['protocol_type', 'service', 'flag']
    X_test = pd.get_dummies(X_test, columns=cat_cols)
    
    # Align with training features
    if expected_columns is not None:
        X_test = X_test.reindex(columns=expected_columns, fill_value=0)
    
    # Use the FIXED scaler from training
    X_test_scaled = _scaler.transform(X_test)
    
    return X_test_scaled, y_test, X_test.columns, test_df

# UI Layout
st.title("🛡️ Deep Learning For Enhanced Cyber Attack Detection")
st.markdown(f"**Status**: 🟢 System Active | **Engine**: Gradient Boosting (Integrated) | **Database**: Connected")

# Load Resources
with st.spinner("Initializing AI Detection Engine..."):
    model, scaler, ae_model = load_resources()
    
    if model is None:
        st.error("Engine artifacts not found. Please run `train_optimized.py` first.")
        st.stop()
    
    # Get expected features from model or scaler
    expected_cols = list(scaler.get_feature_names_out()) if hasattr(scaler, "get_feature_names_out") else None
    
    X_test, y_test, feature_names, raw_test_df = load_dataset(scaler, expected_cols)

if X_test is None:
    st.stop()

# Sidebar
st.sidebar.header("Navigation")
mode = st.sidebar.radio("View Mode", ["Static Analysis", "Live Simulation (PCAP)"])

if mode == "Static Analysis":
    sample_index = st.sidebar.slider("Select Test Sample", 0, len(X_test)-1, 0)
    
    # Selected Sample
    sample_data = X_test[sample_index].reshape(1, -1)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Real-time Detection")
        
        # Prediction
        pred = model.predict(sample_data)[0]
        
        # Confidence logic
        try:
            conf = model.predict_proba(sample_data).max()
        except:
             conf = 1.0 
        
        label = "Attack" if pred == 1 else "Normal"
        
        if label == "Attack":
            st.error(f"🛑 ALERT: {label} detected ({conf:.2%})")
            if st.button("Log Alert to Database"):
                log_alert("Attack", conf, "Automated Detection")
                st.success("Alert Logged!")
        else:
            st.success(f"✅ Traffic Normal ({conf:.2%})")
            
        # Anomaly Detection (Autoencoder)
        if ae_model:
            recon = ae_model.predict(sample_data, verbose=0)
            mse = np.mean(np.power(sample_data - recon, 2))
            st.metric("Anomaly Score", f"{mse:.4f}")

    with col2:
        st.subheader("Model Interpretation")
        if ae_model:
            error_per_feature = np.power(sample_data - recon, 2)[0]
            indices = np.argsort(error_per_feature)[::-1][:10]
            top_features = [feature_names[i] for i in indices]
            top_errors = error_per_feature[indices]
            
            fig, ax = plt.subplots(figsize=(8, 3))
            sns.barplot(x=top_errors, y=top_features, palette="viridis", ax=ax)
            st.pyplot(fig)
        else:
            st.info("Additional interpretation engine (AE) not available.")

elif mode == "Live Simulation (PCAP)":
    st.header("🔴 Live Traffic Monitoring Simulation")
    placeholder = st.empty()
    
    if st.button("Start Live Monitoring"):
        for i in range(15): # Simulate 15 packets
            idx = np.random.randint(0, len(X_test))
            sample = X_test[idx].reshape(1, -1)
            raw = raw_test_df.iloc[idx]
            
            # Predict
            pred = model.predict(sample)[0]
            label = "Attack" if pred == 1 else "Normal"
            
            with placeholder.container():
                c1, c2, c3 = st.columns(3)
                c1.metric("Packet ID", f"#{idx}")
                c2.metric("Protocol", raw['protocol_type'])
                c3.metric("Status", label, delta="-CRITICAL" if label == "Attack" else "Safe")
                
                st.dataframe(raw.to_frame().T, hide_index=True)
                
            if label == "Attack":
                log_alert("Simulation", 0.98, f"Detected {raw['service']} attack index {idx}")
                
            time.sleep(0.8) 

st.write("---")
st.subheader("📜 Recent Security Alerts")
alerts = get_recent_alerts()
if alerts:
    st.table(pd.DataFrame(alerts, columns=["ID", "Timestamp", "Source", "Dest", "Type", "Confidence", "Reason"]))
else:
    st.info("System clear. No recent alerts.")
