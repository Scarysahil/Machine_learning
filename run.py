import os
import sys

# Ensure project root is in PYTHONPATH
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("================================================================================")
    print("           RxRx1 Cellular Microscopy Robustness Pipeline Orchestrator           ")
    print("================================================================================")
    
    # 1. Dataset Check
    print("\n[Step 1/6] Checking dataset status...")
    if not os.path.exists("data/train_subset.csv") or not os.path.exists("data/valid_subset.csv"):
        print("Subset CSVs not found. Running downloader...")
        import src.download as download
        download.main()
    else:
        print("Subset CSVs and images already present.")
        
    # 2. Run EDA
    print("\n[Step 2/6] Running Exploratory Data Analysis & visual composite generation...")
    import src.eda as eda
    eda.main()
    
    # 3. Feature Extraction
    print("\n[Step 3/6] Running ResNet50 feature extraction...")
    if not os.path.exists("data/train_features.npy"):
        import src.features as features
        features.main()
    else:
        print("Features already extracted and cached.")
        
    # 4. Train Baselines
    print("\n[Step 4/6] Training baseline classifiers (Logistic Regression, Random Forest)...")
    import src.baseline as baseline
    baseline.main()
    
    # 5. Train CNN and DANN
    print("\n[Step 5/6] Training deep learning models (Standard, Augmented, and DANN ResNet50)...")
    import src.train as train
    train.main()
    
    # 6. Aggregate Results
    print("\n[Step 6/6] Compiling final metrics and generating dashboard configuration...")
    import src.evaluate as evaluate
    evaluate.main()
    
    print("\n================================================================================")
    print("                           Pipeline Execution Completed!                        ")
    print("================================================================================")
    print("To view the interactive visualization dashboard:")
    print("1. Navigate to the 'dashboard' folder: cd dashboard")
    print("2. Open 'index.html' in your default web browser.")
    print("================================================================================")

if __name__ == "__main__":
    main()
