import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class RxRx1Dataset(Dataset):
    """
    Custom Dataset for RxRx1 microscopy image subset.
    Each well contains 2 sites, and each site has 6 grayscale channels.
    This dataset treats each site as an independent sample.
    """
    def __init__(self, csv_file, img_dir, selected_sirnas, transform=None, is_train=True, resize=128):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.is_train = is_train
        self.resize = resize
        
        # Map siRNA IDs (which can be sparse) to continuous class labels [0, 29]
        self.sirna_to_label = {sirna: i for i, sirna in enumerate(sorted(selected_sirnas))}
        self.label_to_sirna = {i: sirna for sirna, i in self.sirna_to_label.items()}
        
        # Map experiments (batches) to integer domain labels
        # HEPG2-01: 0, HEPG2-02: 1, ..., HEPG2-07: 6
        self.experiment_list = [
            'HEPG2-01', 'HEPG2-02', 'HEPG2-03', 'HEPG2-04', 
            'HEPG2-05', 'HEPG2-07', 'HEPG2-06'
        ]
        self.exp_to_domain = {exp: i for i, exp in enumerate(self.experiment_list)}
        
        # Build samples list: for each row, we have site 1 and site 2
        self.samples = []
        for _, row in self.df.iterrows():
            sirna = row['sirna']
            if sirna not in self.sirna_to_label:
                continue
                
            label = self.sirna_to_label[sirna]
            domain = self.exp_to_domain.get(row['experiment'], -1)
            
            for site in [1, 2]:
                self.samples.append({
                    'dataset': row['dataset'],
                    'experiment': row['experiment'],
                    'plate': row['plate'],
                    'well': row['well'],
                    'site': site,
                    'label': label,
                    'domain_label': domain,
                    'id_code': f"{row['experiment']}_{row['plate']}_{row['well']}_s{site}"
                })
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        dataset = sample['dataset']
        experiment = sample['experiment']
        plate = sample['plate']
        well = sample['well']
        site = sample['site']
        label = sample['label']
        domain_label = sample['domain_label']
        
        # Load all 6 channels
        channels = []
        for c in range(1, 7):
            img_path = os.path.join(
                self.img_dir, 
                dataset, 
                experiment, 
                f"Plate{plate}", 
                f"{well}_s{site}_w{c}.png"
            )
            
            # If image doesn't exist, we fall back to a black image
            if os.path.exists(img_path):
                img = Image.open(img_path)
                if self.resize is not None:
                    try:
                        resample = Image.Resampling.BILINEAR
                    except AttributeError:
                        resample = Image.BILINEAR
                    img = img.resize((self.resize, self.resize), resample=resample)
                channels.append(np.array(img, dtype=np.float32) / 255.0)
            else:
                # Fallback to zero if missing
                h_w = self.resize if self.resize is not None else 512
                channels.append(np.zeros((h_w, h_w), dtype=np.float32))
                
        # Stack channels to create a [6, resize, resize] numpy array
        image = np.stack(channels, axis=0)
        
        # Convert to tensor
        image = torch.tensor(image, dtype=torch.float32)
        
        # Apply standard or custom augmentation transforms
        if self.transform:
            # Pillow-based torchvision transforms expect PIL Images (3 channels).
            # Because our input is a 6-channel tensor, we apply custom tensor-level transforms.
            image = self.transform(image)
            
        return image, label, domain_label, sample['id_code']

# Custom Tensor Augmentations
class RandomHorizontalFlipTensor(object):
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1) < self.p:
            return torch.flip(tensor, dims=[2])  # Flip width (columns)
        return tensor

class RandomVerticalFlipTensor(object):
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1) < self.p:
            return torch.flip(tensor, dims=[1])  # Flip height (rows)
        return tensor

class RandomRotationTensor(object):
    """Random 90-degree rotations for tensor (keeps alignment clean)."""
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1) < self.p:
            k = int(torch.randint(1, 4, (1,)).item())
            return torch.rot90(tensor, k, [1, 2])
        return tensor

class AddNoiseTensor(object):
    def __init__(self, mean=0.0, std=0.01, p=0.3):
        self.mean = mean
        self.std = std
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1) < self.p:
            noise = torch.randn(tensor.size()) * self.std + self.mean
            return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor

class TensorNormalize(object):
    """Normalize each channel of the 6-channel tensor."""
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        
    def __call__(self, tensor):
        return (tensor - self.mean) / (self.std + 1e-6)
