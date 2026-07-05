import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from src.dataset import RxRx1Dataset

def get_adapted_resnet50(pretrained=True):
    """
    Loads ResNet50 and adapts the first layer to accept 6 channels instead of 3.
    """
    # In newer torchvision versions, weights are specified using ResNet50_Weights
    try:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
    except AttributeError:
        # Fallback for older torchvision
        resnet = models.resnet50(pretrained=pretrained)
        
    # Get original conv1 layer parameters
    original_conv = resnet.conv1
    
    # Create new conv1 layer accepting 6 channels
    new_conv = nn.Conv2d(
        in_channels=6,
        out_channels=original_conv.out_channels,
        kernel_size=original_conv.kernel_size,
        stride=original_conv.stride,
        padding=original_conv.padding,
        bias=original_conv.bias is not None
    )
    
    # Initialize the new conv1 weights
    # We copy the original 3-channel weights to the first 3 channels, and duplicate them for the next 3
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = original_conv.weight
        new_conv.weight[:, 3:, :, :] = original_conv.weight  # Duplicate to maintain magnitude
        
    resnet.conv1 = new_conv
    
    # Replace the final fully connected layer with an identity layer to output features
    resnet.fc = nn.Identity()
    
    return resnet

def extract_features(model, dataloader, device):
    model.eval()
    all_features = []
    all_labels = []
    all_domains = []
    all_ids = []
    
    with torch.no_grad():
        for images, labels, domains, ids in tqdm(dataloader, desc="Extracting"):
            images = images.to(device)
            features = model(images)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            all_domains.append(domains.numpy())
            all_ids.extend(ids)
            
    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_domains, axis=0),
        all_ids
    )

def main():
    print("=== Extracting Features using Pretrained ResNet50 ===")
    
    # Parameters
    img_dir = "data/images"
    train_csv = "data/train_subset.csv"
    valid_csv = "data/valid_subset.csv"
    
    if not os.path.exists(train_csv) or not os.path.exists(valid_csv):
        print("Error: Subset CSV files not found. Run download.py first.")
        return
        
    # Load selected classes
    train_df = pd.read_csv(train_csv)
    selected_sirnas = sorted(train_df['sirna'].unique())
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load datasets
    # No complex augmentations for feature extraction
    train_dataset = RxRx1Dataset(train_csv, img_dir, selected_sirnas, transform=None, is_train=True)
    valid_dataset = RxRx1Dataset(valid_csv, img_dir, selected_sirnas, transform=None, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(valid_dataset)}")
    
    # Load adapted model
    print("Loading pretrained adapted ResNet50...")
    model = get_adapted_resnet50(pretrained=True)
    model = model.to(device)
    
    # Extract features
    print("Extracting train features...")
    tr_feats, tr_labels, tr_domains, tr_ids = extract_features(model, train_loader, device)
    
    print("Extracting validation features...")
    val_feats, val_labels, val_domains, val_ids = extract_features(model, valid_loader, device)
    
    # Save features
    np.save("data/train_features.npy", tr_feats)
    np.save("data/train_labels.npy", tr_labels)
    np.save("data/train_domains.npy", tr_domains)
    
    np.save("data/valid_features.npy", val_feats)
    np.save("data/valid_labels.npy", val_labels)
    np.save("data/valid_domains.npy", val_domains)
    
    # Save ID codes for dashboard references
    pd.DataFrame({'id_code': tr_ids}).to_csv("data/train_ids.csv", index=False)
    pd.DataFrame({'id_code': val_ids}).to_csv("data/valid_ids.csv", index=False)
    
    print("Features extracted and saved to data/ directory successfully!")

if __name__ == "__main__":
    main()
