import os
import json
import numpy as np

def calculate_train_avg(batch_accs):
    # Train batches are all HEPG2 experiments except HEPG2-06
    train_batches = [b for b in batch_accs if b != 'HEPG2-06']
    if len(train_batches) == 0:
        return 0.0
    return np.mean([batch_accs[b] for b in train_batches])

def main():
    print("=== Aggregating Evaluation Results ===")
    
    baseline_path = "data/baseline_results.json"
    cnn_path = "data/cnn_results.json"
    
    if not os.path.exists(baseline_path) or not os.path.exists(cnn_path):
        print("Error: baseline_results.json or cnn_results.json not found in data/.")
        return
        
    with open(baseline_path, "r") as f:
        baseline_results = json.load(f)
        
    with open(cnn_path, "r") as f:
        cnn_results = json.load(f)
        
    unified_results = {}
    
    # 1. Logistic Regression
    lr = baseline_results["logistic_regression"]
    # For baselines, we don't have per-batch accuracies easily unless we computed them,
    # but we can set them as general train/val.
    unified_results["logistic_regression"] = {
        "name": "Logistic Regression (Baseline)",
        "train_acc": lr["train_accuracy"],
        "val_acc": lr["val_accuracy"],
        "val_f1": lr["val_f1"],
        "batch_drop": lr["train_accuracy"] - lr["val_accuracy"],
        "batch_accuracies": {
            "Train Batches (Avg)": lr["train_accuracy"],
            "HEPG2-06 (Val)": lr["val_accuracy"]
        }
    }
    
    # 2. Random Forest
    rf = baseline_results["random_forest"]
    unified_results["random_forest"] = {
        "name": "Random Forest (Baseline)",
        "train_acc": rf["train_accuracy"],
        "val_acc": rf["val_accuracy"],
        "val_f1": rf["val_f1"],
        "batch_drop": rf["train_accuracy"] - rf["val_accuracy"],
        "batch_accuracies": {
            "Train Batches (Avg)": rf["train_accuracy"],
            "HEPG2-06 (Val)": rf["val_accuracy"]
        }
    }
    
    # 3. Standard CNN
    std = cnn_results["standard"]
    std_train_avg = calculate_train_avg(std["train_eval"]["batch_accuracies"])
    std_val_acc = std["val_eval"]["accuracy"]
    unified_results["standard_cnn"] = {
        "name": "Standard ResNet50 (6ch)",
        "train_acc": std["train_eval"]["accuracy"],
        "val_acc": std_val_acc,
        "val_f1": std["val_eval"]["f1"],
        "batch_drop": std_train_avg - std_val_acc,
        "batch_accuracies": {**std["train_eval"]["batch_accuracies"], **std["val_eval"]["batch_accuracies"]},
        "history": std["history"]
    }
    
    # 4. Augmented CNN
    aug = cnn_results["augmented"]
    aug_train_avg = calculate_train_avg(aug["train_eval"]["batch_accuracies"])
    aug_val_acc = aug["val_eval"]["accuracy"]
    unified_results["augmented_cnn"] = {
        "name": "Augmented ResNet50 (6ch)",
        "train_acc": aug["train_eval"]["accuracy"],
        "val_acc": aug_val_acc,
        "val_f1": aug["val_eval"]["f1"],
        "batch_drop": aug_train_avg - aug_val_acc,
        "batch_accuracies": {**aug["train_eval"]["batch_accuracies"], **aug["val_eval"]["batch_accuracies"]},
        "history": aug["history"]
    }
    
    # 5. DANN CNN
    dann = cnn_results["dann"]
    dann_train_avg = calculate_train_avg(dann["train_eval"]["batch_accuracies"])
    dann_val_acc = dann["val_eval"]["accuracy"]
    unified_results["dann_cnn"] = {
        "name": "DANN ResNet50 (6ch, Robust)",
        "train_acc": dann["train_eval"]["accuracy"],
        "val_acc": dann_val_acc,
        "val_f1": dann["val_eval"]["f1"],
        "batch_drop": dann_train_avg - dann_val_acc,
        "batch_accuracies": {**dann["train_eval"]["batch_accuracies"], **dann["val_eval"]["batch_accuracies"]},
        "history": dann["history"]
    }
    
    # Write unified results for the dashboard
    os.makedirs("dashboard", exist_ok=True)
    with open("dashboard/results.json", "w") as f:
        json.dump(unified_results, f, indent=4)
    print("Saved unified results to dashboard/results.json")
    
    # Print comparison table
    print("\n" + "="*80)
    print(f"{'Model Name':<30} | {'Train Acc':<10} | {'Val Acc (Unseen)':<16} | {'Batch Drop':<10} | {'F1-Macro':<8}")
    print("-"*80)
    for model_key in unified_results:
        m = unified_results[model_key]
        print(f"{m['name']:<30} | {m['train_acc']:<10.4f} | {m['val_acc']:<16.4f} | {m['batch_drop']:<10.4f} | {m['val_f1']:<8.4f}")
    print("="*80 + "\n")
    
    # Check which model is most robust
    robust_model = min(unified_results.keys(), key=lambda k: unified_results[k]["batch_drop"])
    print(f"Most Robust Model (Lowest Batch Drop): {unified_results[robust_model]['name']} (Drop: {unified_results[robust_model]['batch_drop']:.4f})")

if __name__ == "__main__":
    main()
