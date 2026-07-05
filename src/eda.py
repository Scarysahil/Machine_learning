import os
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def create_rgb_composite(channels):
    """
    Combines 6 grayscale channels into a colored RGB image.
    Channel color mapping:
      - w1 (nuclei): Blue
      - w2 (ER): Green
      - w3 (actin): Red
      - w4 (nucleoli): Cyan (Green + Blue)
      - w5 (mitochondria): Magenta (Red + Blue)
      - w6 (golgi): Yellow (Red + Green)
    """
    h, w = channels[0].shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    
    # Colors normalized to [0, 1]
    colors = {
        0: np.array([0.0, 0.0, 1.0]),  # w1: Blue
        1: np.array([0.0, 1.0, 0.0]),  # w2: Green
        2: np.array([1.0, 0.0, 0.0]),  # w3: Red
        3: np.array([0.0, 0.8, 0.8]),  # w4: Cyan
        4: np.array([0.8, 0.0, 0.8]),  # w5: Magenta
        5: np.array([0.8, 0.8, 0.0]),  # w6: Yellow
    }
    
    for i, ch in enumerate(channels):
        # Apply color overlay
        color = colors[i]
        # Multiply channel intensity by color vector
        overlay = np.expand_dims(ch, axis=-1) * color
        rgb += overlay
        
    # Clip and convert to uint8
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255).astype(np.uint8)

def main():
    print("=== Performing Exploratory Data Analysis ===")
    
    # Ensure directories exist
    os.makedirs("dashboard/plots", exist_ok=True)
    os.makedirs("dashboard/samples", exist_ok=True)
    
    train_csv = "data/train_subset.csv"
    valid_csv = "data/valid_subset.csv"
    
    if not os.path.exists(train_csv) or not os.path.exists(valid_csv):
        print("Error: Subsets not found. Run download.py first.")
        return
        
    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)
    
    combined_df = pd.concat([train_df, valid_df], ignore_index=True)
    
    # 1. Plot Class Distribution
    plt.figure(figsize=(10, 5))
    sirna_counts = combined_df['sirna'].value_counts().sort_index()
    sirna_counts.plot(kind='bar', color='#4f46e5', edgecolor='black')
    plt.title("Class Distribution (siRNA ID Counts in HEPG2)", fontsize=14, pad=15)
    plt.xlabel("siRNA Class ID", fontsize=12)
    plt.ylabel("Number of Samples (Wells)", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("dashboard/plots/class_distribution.png", dpi=150)
    plt.close()
    print("Saved dashboard/plots/class_distribution.png")
    
    # 2. Plot Batch Distribution
    plt.figure(figsize=(8, 5))
    batch_counts = combined_df['experiment'].value_counts().sort_index()
    # Distinct colors for training vs validation batches
    colors = ['#10b981' if b != 'HEPG2-06' else '#ef4444' for b in batch_counts.index]
    batch_counts.plot(kind='bar', color=colors, edgecolor='black')
    plt.title("Sample Distribution across Experimental Batches", fontsize=14, pad=15)
    plt.xlabel("Batch (Experiment)", fontsize=12)
    plt.ylabel("Number of Wells", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    # Legend for batch type
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#10b981', edgecolor='black', label='Train Batches'),
        Patch(facecolor='#ef4444', edgecolor='black', label='Test Batch (HEPG2-06)')
    ]
    plt.legend(handles=legend_elements)
    plt.tight_layout()
    plt.savefig("dashboard/plots/batch_distribution.png", dpi=150)
    plt.close()
    print("Saved dashboard/plots/batch_distribution.png")
    
    # 3. Create composite sample and copy to dashboard/samples
    # We will pick a couple of samples that are already downloaded
    print("Searching for downloaded images to create composites...")
    
    sample_wells = []
    train_picks = train_df.head(2)
    valid_picks = valid_df.head(1)
    
    for i, (_, row) in enumerate(train_picks.iterrows()):
        sample_wells.append((
            row['dataset'], row['experiment'], int(row['plate']), row['well'], 1, f"sirna_{i}"
        ))
    for i, (_, row) in enumerate(valid_picks.iterrows()):
        sample_wells.append((
            row['dataset'], row['experiment'], int(row['plate']), row['well'], 1, f"sirna_2"
        ))
    
    for dataset, experiment, plate, well, site, label in sample_wells:
        # Check if files exist
        base_dir = f"data/images/{dataset}/{experiment}/Plate{plate}"
        channels_found = []
        
        for c in range(1, 7):
            path = os.path.join(base_dir, f"{well}_s{site}_w{c}.png")
            if os.path.exists(path):
                img = Image.open(path)
                channels_found.append(np.array(img, dtype=np.float32) / 255.0)
                # Also copy the individual channel to dashboard/samples
                shutil.copy(path, f"dashboard/samples/{label}_w{c}.png")
                
        if len(channels_found) == 6:
            composite = create_rgb_composite(channels_found)
            comp_img = Image.fromarray(composite)
            comp_img.save(f"dashboard/samples/{label}_composite.png")
            print(f"Created composite and saved individual channels for well: {experiment}_{plate}_{well}_s{site}")
        else:
            print(f"Skipped well {experiment}_{plate}_{well} as some channels were not downloaded yet.")

if __name__ == "__main__":
    main()
