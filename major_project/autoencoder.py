import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from data_loader import load_data, preprocess_data
import os
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, r"dataset\KDDTrain+.txt\KDDTrain+.txt")
TEST_PATH = os.path.join(BASE_DIR, r"dataset\KDDTest+.txt\KDDTest+.txt")
MODEL_DIR = os.path.join(BASE_DIR, "major_project", "models")

def build_autoencoder(input_dim):
    # Encoder
    input_layer = layers.Input(shape=(input_dim,))
    encoder = layers.Dense(32, activation="relu", activity_regularizer=regularizers.l1(10e-5))(input_layer)
    encoder = layers.Dropout(0.1)(encoder)
    encoder = layers.Dense(16, activation="relu")(encoder)
    encoder = layers.Dropout(0.1)(encoder)
    encoder = layers.Dense(8, activation="relu")(encoder)
    
    # Decoder
    decoder = layers.Dense(16, activation="relu")(encoder)
    decoder = layers.Dropout(0.1)(decoder)
    decoder = layers.Dense(32, activation="relu")(decoder)
    output_layer = layers.Dense(input_dim, activation="sigmoid")(decoder)
    
    autoencoder = models.Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder

def train_autoencoder():
    # 1. Load Data
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)
    X_train, y_train, X_test, y_test, _ = preprocess_data(train_df, test_df)
    
    # 2. Filter for Normal Traffic only (Label = 0)
    # Note: data_loader returns numpy arrays for X and Series/Array for y
    # y was converted to 0/1. 0 is normal.
    
    normal_mask_train = (y_train == 0)
    X_train_normal = X_train[normal_mask_train]
    
    print(f"Training Autoencoder on {len(X_train_normal)} normal samples out of {len(X_train)} total.")
    
    # 3. Build Model
    input_dim = X_train.shape[1]
    autoencoder = build_autoencoder(input_dim)
    autoencoder.summary()
    
    # 4. Train
    # We use MiniMaxScaler logic implicitly or we should ensure input is 0-1 for sigmoid output.
    # Data loader used StandardScaler. Sigmoid output expects 0-1.
    # We should probably switch to MinMaxScaler or use linear activation output.
    # Let's use linear activation for output since inputs are StandardScaled (centered around 0).
    # Re-compiling model with linear output for this specific training run logic? 
    # Actually, let's keep it simple: Standard Scaled data -> Linear activation at output.
    
    # Re-define build for linear output
    input_layer = layers.Input(shape=(input_dim,))
    encoder = layers.Dense(32, activation="relu")(input_layer) # Removed regularization for speed/stability
    encoder = layers.Dense(16, activation="relu")(encoder)
    bottleneck = layers.Dense(8, activation="relu")(encoder)
    
    decoder = layers.Dense(16, activation="relu")(bottleneck)
    decoder = layers.Dense(32, activation="relu")(decoder)
    output_layer = layers.Dense(input_dim, activation="linear")(decoder) # Linear for scaled data
    
    autoencoder = models.Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    history = autoencoder.fit(
        X_train_normal, X_train_normal,
        epochs=5,
        batch_size=256,
        validation_split=0.1,
        shuffle=True
    )
    
    # 5. Evaluate (Anomaly Detection Logic)
    # Calculate reconstruction error on Test set
    reconstructions = autoencoder.predict(X_test)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)
    
    # Determine threshold (e.g., 95th percentile of normal training data error)
    # reconstructing training normal data
    train_recon = autoencoder.predict(X_train_normal)
    train_mse = np.mean(np.power(X_train_normal - train_recon, 2), axis=1)
    threshold = np.percentile(train_mse, 95)
    
    print(f"Anomaly Threshold: {threshold}")
    
    # Predict
    y_pred_bool = mse > threshold
    y_pred = y_pred_bool.astype(int)
    
    # y_test is 0 (normal), 1 (attack).
    # If mse > threshold, it's an anomaly (attack) -> 1.
    
    from sklearn.metrics import classification_report, accuracy_score
    print("Autoencoder Anomaly Detection Results:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    
    # Save Model
    model_path = os.path.join(MODEL_DIR, "autoencoder.h5")
    autoencoder.save(model_path)
    print(f"Autoencoder saved to {model_path}")

if __name__ == "__main__":
    train_autoencoder()
