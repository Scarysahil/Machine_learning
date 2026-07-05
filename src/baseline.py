import os
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def evaluate_classifier(clf, X_train, y_train, X_val, y_val, name="Classifier"):
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train
    print(f"Training {name}...")
    clf.fit(X_train_scaled, y_train)
    
    # Predict
    train_preds = clf.predict(X_train_scaled)
    val_preds = clf.predict(X_val_scaled)
    
    # Calculate metrics
    train_acc = accuracy_score(y_train, train_preds)
    val_acc = accuracy_score(y_val, val_preds)
    
    val_prec, val_rec, val_f1, _ = precision_recall_fscore_support(y_val, val_preds, average='macro', zero_division=0)
    
    print(f"--- {name} Results ---")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Val Accuracy (Unseen Batch): {val_acc:.4f}")
    print(f"Val F1 (Macro): {val_f1:.4f}")
    print("----------------------")
    
    return {
        "train_accuracy": float(train_acc),
        "val_accuracy": float(val_acc),
        "val_precision": float(val_prec),
        "val_recall": float(val_rec),
        "val_f1": float(val_f1),
        "val_predictions": val_preds.tolist(),
        "train_predictions": train_preds.tolist()
    }

def main():
    print("=== Training Baseline Models on Extracted Embeddings ===")
    
    # Load features and labels
    try:
        X_train = np.load("data/train_features.npy")
        y_train = np.load("data/train_labels.npy")
        X_val = np.load("data/valid_features.npy")
        y_val = np.load("data/valid_labels.npy")
    except FileNotFoundError:
        print("Error: Extracted features not found. Run features.py first.")
        return
        
    print(f"Train features shape: {X_train.shape}, labels: {y_train.shape}")
    print(f"Val features shape: {X_val.shape}, labels: {y_val.shape}")
    
    # 1. Logistic Regression
    lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    lr_results = evaluate_classifier(lr, X_train, y_train, X_val, y_val, name="Logistic Regression")
    
    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf_results = evaluate_classifier(rf, X_train, y_train, X_val, y_val, name="Random Forest")
    
    # Save results
    os.makedirs("data", exist_ok=True)
    results = {
        "logistic_regression": lr_results,
        "random_forest": rf_results
    }
    with open("data/baseline_results.json", "w") as f:
        json.dump(results, f, indent=4)
    print("Saved results to data/baseline_results.json")

if __name__ == "__main__":
    main()
