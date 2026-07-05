import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from src.dataset import (
    RxRx1Dataset, 
    RandomHorizontalFlipTensor, 
    RandomVerticalFlipTensor, 
    RandomRotationTensor
)
from src.model import StandardResNet50, DANNResNet50

def evaluate_model(model, dataloader, device, is_dann=False):
    model.eval()
    all_preds = []
    all_labels = []
    all_domains = []
    all_ids = []
    
    # Store per-batch predictions
    batch_correct = {}
    batch_totals = {}
    
    with torch.no_grad():
        for images, labels, domains, ids in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            if is_dann:
                outputs, _ = model(images)
            else:
                outputs = model(images)
                
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_domains.extend(domains.numpy().tolist())
            all_ids.extend(ids)
            
            # Group by experiment
            for pred, label, id_code in zip(preds.cpu().numpy(), labels.cpu().numpy(), ids):
                # Extract experiment from ID: HEPG2-XX
                exp = id_code.split('_')[0]
                batch_totals[exp] = batch_totals.get(exp, 0) + 1
                if pred == label:
                    batch_correct[exp] = batch_correct.get(exp, 0) + 1
                    
    # Metrics
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    
    correct_total = sum(1 for p, l in zip(all_preds, all_labels) if p == l)
    accuracy = correct_total / len(all_labels)
    
    batch_accuracies = {}
    for exp in batch_totals:
        correct = batch_correct.get(exp, 0)
        total = batch_totals[exp]
        batch_accuracies[exp] = correct / total
        
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    return {
        "accuracy": float(accuracy),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "batch_accuracies": batch_accuracies,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "labels": all_labels,
        "ids": all_ids
    }

def train_one_epoch_standard(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels, _, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    return running_loss / total, correct / total

def train_one_epoch_dann(model, dataloader, optimizer, class_criterion, domain_criterion, device, epoch, num_epochs):
    model.train()
    running_class_loss = 0.0
    running_domain_loss = 0.0
    correct_class = 0
    correct_domain = 0
    total = 0
    
    len_loader = len(dataloader)
    
    for i, (images, labels, domains, _) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)
        domains = domains.to(device)
        
        # Calculate dynamic alpha for DANN
        p = float(i + epoch * len_loader) / (num_epochs * len_loader)
        alpha = 2. / (1. + np.exp(-10 * p)) - 1
        
        optimizer.zero_grad()
        class_outputs, domain_outputs = model(images, alpha=alpha)
        
        loss_class = class_criterion(class_outputs, labels)
        loss_domain = domain_criterion(domain_outputs, domains)
        
        # Total loss = task loss + adversarial domain loss
        loss = loss_class + 0.5 * loss_domain
        loss.backward()
        optimizer.step()
        
        running_class_loss += loss_class.item() * images.size(0)
        running_domain_loss += loss_domain.item() * images.size(0)
        
        class_preds = torch.argmax(class_outputs, dim=1)
        domain_preds = torch.argmax(domain_outputs, dim=1)
        
        correct_class += (class_preds == labels).sum().item()
        correct_domain += (domain_preds == domains).sum().item()
        total += labels.size(0)
        
    return (
        running_class_loss / total, 
        running_domain_loss / total, 
        correct_class / total, 
        correct_domain / total
    )

def main():
    print("=== Training CNN & DANN Models for Robustness Analysis ===")
    
    # Parameters
    img_dir = "data/images"
    train_csv = "data/train_subset.csv"
    valid_csv = "data/valid_subset.csv"
    num_epochs = 5
    batch_size = 16
    lr = 0.001
    
    if not os.path.exists(train_csv) or not os.path.exists(valid_csv):
        print("Error: Subset CSV files not found. Run download.py first.")
        return
        
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load selected classes
    train_df = pd.read_csv(train_csv)
    selected_sirnas = sorted(train_df['sirna'].unique())
    num_classes = len(selected_sirnas)
    
    # Dataloaders - Standard (no augmentation)
    train_dataset_std = RxRx1Dataset(train_csv, img_dir, selected_sirnas, transform=None, is_train=True)
    valid_dataset = RxRx1Dataset(valid_csv, img_dir, selected_sirnas, transform=None, is_train=False)
    
    train_loader_std = DataLoader(train_dataset_std, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Dataloaders - Augmented
    # Custom augmentation pipeline operating on tensors
    from torchvision.transforms import Compose
    aug_transforms = Compose([
        RandomHorizontalFlipTensor(p=0.5),
        RandomVerticalFlipTensor(p=0.5),
        RandomRotationTensor(p=0.5)
    ])
    
    train_dataset_aug = RxRx1Dataset(train_csv, img_dir, selected_sirnas, transform=aug_transforms, is_train=True)
    train_loader_aug = DataLoader(train_dataset_aug, batch_size=batch_size, shuffle=True, num_workers=0)
    
    results = {}
    
    # ------------------
    # 1. Standard CNN
    # ------------------
    print("\n--- Training Standard CNN ---")
    model_std = StandardResNet50(num_classes=num_classes, pretrained=True).to(device)
    optimizer = optim.Adam(model_std.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    std_history = {"loss": [], "accuracy": []}
    for epoch in range(num_epochs):
        loss, acc = train_one_epoch_standard(model_std, train_loader_std, optimizer, criterion, device)
        std_history["loss"].append(float(loss))
        std_history["accuracy"].append(float(acc))
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}, Accuracy: {acc:.4f}")
        
    print("Evaluating Standard CNN...")
    std_eval = evaluate_model(model_std, valid_loader, device, is_dann=False)
    # Also evaluate on train loader (shuffled=False) for train accuracy per batch
    train_loader_eval = DataLoader(train_dataset_std, batch_size=batch_size, shuffle=False, num_workers=0)
    std_train_eval = evaluate_model(model_std, train_loader_eval, device, is_dann=False)
    
    results["standard"] = {
        "history": std_history,
        "train_eval": {
            "accuracy": std_train_eval["accuracy"],
            "batch_accuracies": std_train_eval["batch_accuracies"]
        },
        "val_eval": std_eval
    }
    
    # ------------------
    # 2. Augmented CNN
    # ------------------
    print("\n--- Training Augmented CNN ---")
    model_aug = StandardResNet50(num_classes=num_classes, pretrained=True).to(device)
    optimizer = optim.Adam(model_aug.parameters(), lr=lr)
    
    aug_history = {"loss": [], "accuracy": []}
    for epoch in range(num_epochs):
        loss, acc = train_one_epoch_standard(model_aug, train_loader_aug, optimizer, criterion, device)
        aug_history["loss"].append(float(loss))
        aug_history["accuracy"].append(float(acc))
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}, Accuracy: {acc:.4f}")
        
    print("Evaluating Augmented CNN...")
    aug_eval = evaluate_model(model_aug, valid_loader, device, is_dann=False)
    aug_train_eval = evaluate_model(model_aug, train_loader_eval, device, is_dann=False)
    
    results["augmented"] = {
        "history": aug_history,
        "train_eval": {
            "accuracy": aug_train_eval["accuracy"],
            "batch_accuracies": aug_train_eval["batch_accuracies"]
        },
        "val_eval": aug_eval
    }
    
    # ------------------
    # 3. DANN Model
    # ------------------
    print("\n--- Training Domain-Adversarial CNN (DANN) ---")
    model_dann = DANNResNet50(num_classes=num_classes, num_domains=7, pretrained=True).to(device)
    # We train the domain classifier and class classifier together
    optimizer = optim.Adam(model_dann.parameters(), lr=lr)
    class_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()
    
    dann_history = {"class_loss": [], "domain_loss": [], "class_accuracy": [], "domain_accuracy": []}
    for epoch in range(num_epochs):
        c_loss, d_loss, c_acc, d_acc = train_one_epoch_dann(
            model_dann, train_loader_aug, optimizer, class_criterion, domain_criterion, device, epoch, num_epochs
        )
        dann_history["class_loss"].append(float(c_loss))
        dann_history["domain_loss"].append(float(d_loss))
        dann_history["class_accuracy"].append(float(c_acc))
        dann_history["domain_accuracy"].append(float(d_acc))
        print(f"Epoch {epoch+1}/{num_epochs} - Class Loss: {c_loss:.4f}, Class Acc: {c_acc:.4f}, Domain Acc: {d_acc:.4f}")
        
    print("Evaluating DANN CNN...")
    dann_eval = evaluate_model(model_dann, valid_loader, device, is_dann=True)
    dann_train_eval = evaluate_model(model_dann, train_loader_eval, device, is_dann=True)
    
    results["dann"] = {
        "history": dann_history,
        "train_eval": {
            "accuracy": dann_train_eval["accuracy"],
            "batch_accuracies": dann_train_eval["batch_accuracies"]
        },
        "val_eval": dann_eval
    }
    
    # Save training results
    with open("data/cnn_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("\nAll CNN models trained successfully! Results saved to data/cnn_results.json")

if __name__ == "__main__":
    main()
