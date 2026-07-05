import os
import sys
import pandas as pd
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def main():
    print("=== RxRx1 Subset Downloader ===")
    
    # Paths
    os.makedirs("data/images", exist_ok=True)
    os.makedirs("src", exist_ok=True)
    
    train_path = "train_0.csv"
    valid_path = "valid_0.csv"
    
    if not os.path.exists(train_path) or not os.path.exists(valid_path):
        print("Error: train_0.csv or valid_0.csv not found in root. Please verify files are present.")
        sys.exit(1)
        
    # Read metadata
    print("Loading metadata...")
    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)
    
    # Filter for HEPG2 cell line
    train_hepg2 = train_df[train_df['experiment_type'] == 'HEPG2']
    valid_hepg2 = valid_df[valid_df['experiment_type'] == 'HEPG2']
    
    # Find common siRNAs across all HEPG2 batches
    tr_exps = train_hepg2['experiment'].unique()
    val_exps = valid_hepg2['experiment'].unique()
    all_exps = list(tr_exps) + list(val_exps)
    
    print(f"HEPG2 Train experiments: {list(tr_exps)}")
    print(f"HEPG2 Val experiments: {list(val_exps)}")
    
    # Count occurrences across experiments
    sirna_counts = {}
    for exp in all_exps:
        exp_df = train_hepg2[train_hepg2['experiment'] == exp] if exp in tr_exps else valid_hepg2[valid_hepg2['experiment'] == exp]
        for sirna in exp_df['sirna'].unique():
            sirna_counts[sirna] = sirna_counts.get(sirna, 0) + 1
            
    # Filter for siRNAs present in all 7 experiments
    common_sirnas = [sirna for sirna, count in sirna_counts.items() if count == len(all_exps)]
    print(f"Found {len(common_sirnas)} siRNAs common to all HEPG2 experiments.")
    
    # Select top 30 siRNA classes
    selected_sirnas = sorted(common_sirnas)[:30]
    print(f"Selected {len(selected_sirnas)} classes for the subset: {selected_sirnas}")
    
    # Filter dfs
    train_sub = train_hepg2[train_hepg2['sirna'].isin(selected_sirnas)].copy()
    valid_sub = valid_hepg2[valid_hepg2['sirna'].isin(selected_sirnas)].copy()
    
    # Save subsets
    train_sub.to_csv("data/train_subset.csv", index=False)
    valid_sub.to_csv("data/valid_subset.csv", index=False)
    print(f"Saved data/train_subset.csv ({len(train_sub)} rows)")
    print(f"Saved data/valid_subset.csv ({len(valid_sub)} rows)")
    
    # Compile list of image URLs to download
    # URL format: https://storage.googleapis.com/rxrx1-us-central1/images/{dataset}/{experiment}/Plate{plate}/{well}_s{site}_w{channel}.png
    download_tasks = []
    
    # Combine dfs for download list
    combined_df = pd.concat([train_sub, valid_sub], ignore_index=True)
    
    for _, row in combined_df.iterrows():
        dataset = row['dataset']
        experiment = row['experiment']
        plate = row['plate']
        well = row['well']
        
        # 2 sites per well, 6 channels per site
        for site in [1, 2]:
            # Create directory structure locally
            local_dir = f"data/images/{dataset}/{experiment}/Plate{plate}"
            os.makedirs(local_dir, exist_ok=True)
            
            for channel in range(1, 7):
                filename = f"{well}_s{site}_w{channel}.png"
                local_path = os.path.join(local_dir, filename)
                
                # Check if file already exists and is not empty
                if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
                    continue
                    
                gcs_path = f"images/{dataset}/{experiment}/Plate{plate}/{filename}"
                url = f"https://storage.googleapis.com/rxrx1-us-central1/{gcs_path}"
                download_tasks.append((url, local_path))
                
    print(f"Total image files to download: {len(download_tasks)}")
    
    if len(download_tasks) == 0:
        print("All image files are already downloaded!")
        return
        
    # Download files in parallel
    print("Downloading images...")
    max_workers = 16
    success_count = 0
    fail_count = 0
    
    def download_file(task):
        url, local_path = task
        try:
            urllib.request.urlretrieve(url, local_path)
            return True, url
        except Exception as e:
            # Clean up partial downloads
            if os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except:
                    pass
            return False, (url, str(e))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_file, task): task for task in download_tasks}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            success, info = future.result()
            if success:
                success_count += 1
            else:
                fail_count += 1
                # print(f"Failed to download {info[0]}: {info[1]}", file=sys.stderr)
                
    print(f"Download complete. Success: {success_count}, Failed: {fail_count}")

if __name__ == "__main__":
    main()
