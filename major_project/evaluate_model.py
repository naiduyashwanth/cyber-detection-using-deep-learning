import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_loader import load_data, preprocess_data

# Define Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, r"dataset\KDDTrain+.txt\KDDTrain+.txt")
TEST_PATH = os.path.join(BASE_DIR, r"dataset\KDDTest+.txt\KDDTest+.txt")
MODEL_DIR = os.path.join(BASE_DIR, "major_project", "models")

def evaluate_all():
    print("Loading data for evaluation...")
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)
    
    print("Preprocessing...")
    # Updated to handle 6 return values (including scaler)
    _, _, X_test, y_test, feature_names, _ = preprocess_data(train_df, test_df)
    X_test_df = pd.DataFrame(X_test, columns=feature_names)

    model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl') and f != 'scaler.pkl']
    
    if not model_files:
        print("No models found in", MODEL_DIR)
        return

    print(f"\nEvaluating {len(model_files)} models...\n")
    
    results = []
    for model_file in model_files:
        model_path = os.path.join(MODEL_DIR, model_file)
        print(f"Loading {model_file}...")
        model = joblib.load(model_path)
        
        y_pred = model.predict(X_test_df)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            "Model": model_file,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1
        })

    print("\n" + "="*80)
    print(f"{'Model Name':35} | {'Acc':6} | {'Prec':6} | {'Rec':6} | {'F1':6}")
    print("-" * 80)
    for res in results:
        print(f"{res['Model']:35} | {res['Accuracy']:.4f} | {res['Precision']:.4f} | {res['Recall']:.4f} | {res['F1']:.4f}")
    print("="*80)

if __name__ == "__main__":
    evaluate_all()
