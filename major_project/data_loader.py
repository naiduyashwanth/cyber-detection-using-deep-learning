import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

# Define Column Names
COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

def load_data(train_path, test_path):
    print("Loading data...")
    train_df = pd.read_csv(train_path, names=COL_NAMES, index_col=False)
    test_df = pd.read_csv(test_path, names=COL_NAMES, index_col=False)
    
    # Drop difficulty_level as it's not a feature
    train_df = train_df.drop('difficulty_level', axis=1)
    test_df = test_df.drop('difficulty_level', axis=1)
    
    print(f"Train info: {train_df.shape}")
    print(f"Test info: {test_df.shape}")
    
    return train_df, test_df

def preprocess_data(train_df, test_df):
    print("Preprocessing data...")
    
    # Separate Features and Target
    X_train = train_df.drop('label', axis=1)
    y_train = train_df['label']
    X_test = test_df.drop('label', axis=1)
    y_test = test_df['label']
    
    # Binary Classification: Normal = 0, Attack = 1
    y_train = y_train.apply(lambda x: 0 if x == 'normal' else 1)
    y_test = y_test.apply(lambda x: 0 if x == 'normal' else 1)
    
    # Categorical Columns to Encode
    cat_cols = ['protocol_type', 'service', 'flag']
    
    # We use Get Dummies (One-Hot Encoding)
    # We must align train and test columns after encoding to ensure they have same features
    X_train = pd.get_dummies(X_train, columns=cat_cols)
    X_test = pd.get_dummies(X_test, columns=cat_cols)
    
    # Align columns, fill missing in test with 0
    X_train, X_test = X_train.align(X_test, join='outer', axis=1, fill_value=0)
    
    # Scaling Numerical Features
    scaler = StandardScaler()
    # It's better to fit on train and transform both
    cols = X_train.columns
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, y_train, X_test_scaled, y_test, cols, scaler

if __name__ == "__main__":
    # Test the loader
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(BASE_DIR, "dataset", "KDDTrain+.txt", "KDDTrain+.txt")
    test_path = os.path.join(BASE_DIR, "dataset", "KDDTest+.txt", "KDDTest+.txt")
    
    t, te = load_data(train_path, test_path)
    X_tr, y_tr, X_te, y_te, feats = preprocess_data(t, te)
    print("Data processed successfully.")
    print("X_train shape:", X_tr.shape)
    print("Features:", len(feats))
