"""
Data Augmentation for Retinal Fundus Image Training.

Designed for Kaggle training pipeline (2x T4 16GB).
Supports both torchvision and albumentations transforms.
"""
import numpy as np
from PIL import Image
from typing import Tuple, Optional
import torch
from torchvision import transforms


class FundusAugmentation:
    """Augmentation pipelines for fundus image training."""
    
    @staticmethod
    def train_transform(image_size: int = 384) -> transforms.Compose:
        """
        Training augmentation pipeline.
        
        Augmentations:
          - Random horizontal flip
          - Random rotation (±15°)
          - Random brightness/contrast/saturation jitter
          - Random affine (scale, translate)
          - Center crop + resize
          - Normalize (ImageNet stats)
        """
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.05,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.9, 1.1),
            ),
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    
    @staticmethod
    def val_transform(image_size: int = 384) -> transforms.Compose:
        """Validation/test transform (no augmentation)."""
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    
    @staticmethod
    def inverse_normalize(tensor: torch.Tensor) -> torch.Tensor:
        """Reverse ImageNet normalization for visualization."""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return tensor * std + mean


class DRDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for Diabetic Retinopathy images.
    
    Compatible with APTOS 2019, EyePACS, and Messidor-2 formats.
    """
    
    def __init__(
        self,
        image_paths: list,
        labels: list,
        transform: Optional[transforms.Compose] = None,
    ):
        """
        Args:
            image_paths: List of paths to fundus images
            labels: List of DR severity labels (0-4)
            transform: torchvision transform pipeline
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or FundusAugmentation.val_transform()
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    @classmethod
    def from_csv(cls, csv_path: str, image_dir: str, split: str = "train", **kwargs):
        """
        Create dataset from CSV file (APTOS format: id_code, diagnosis).
        
        Args:
            csv_path: Path to CSV with columns [id_code, diagnosis]
            image_dir: Directory containing images
            split: 'train' or 'val' (determines transform)
        """
        import pandas as pd
        import os
        
        df = pd.read_csv(csv_path)
        
        image_paths = [
            os.path.join(image_dir, f"{row.id_code}.png")
            for _, row in df.iterrows()
        ]
        labels = df["diagnosis"].tolist()
        
        transform = (
            FundusAugmentation.train_transform()
            if split == "train"
            else FundusAugmentation.val_transform()
        )
        
        return cls(image_paths, labels, transform, **kwargs)


# Example usage
if __name__ == "__main__":
    # Test augmentation pipeline
    aug = FundusAugmentation()
    
    train_t = aug.train_transform(384)
    val_t = aug.val_transform(384)
    
    # Create dummy image
    dummy = Image.fromarray(
        np.random.randint(50, 200, (512, 640, 3), dtype=np.uint8)
    )
    
    # Apply transforms
    train_tensor = train_t(dummy)
    val_tensor = val_t(dummy)
    
    print(f"Train tensor shape: {train_tensor.shape}")
    print(f"Val tensor shape: {val_tensor.shape}")
    print(f"Train mean: {train_tensor.mean():.4f}")
    print(f"Train std: {train_tensor.std():.4f}")
