"""
Dataset Preparation for Kaggle Training.

Prepares APTOS 2019 and EyePACS datasets for fine-tuning.
Designed to run inside Kaggle notebooks.

Usage in Kaggle notebook:
    from src.preprocessing.prepare_dataset import prepare_aptos, prepare_eyepacs
    train_ds, val_ds = prepare_aptos("/kaggle/input/aptos2019-blindness-detection")
"""
import os
import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split

from src.preprocessing.augmentation import DRDataset, FundusAugmentation
from src.preprocessing.image_quality import FundusPreprocessor


def prepare_aptos(
    data_dir: str,
    val_split: float = 0.2,
    image_size: int = 384,
    seed: int = 42,
) -> Tuple[DRDataset, DRDataset]:
    """
    Prepare APTOS 2019 Blindness Detection dataset.
    
    Args:
        data_dir: Path to APTOS 2019 dataset root
        val_split: Validation split ratio
        image_size: Target image size
        seed: Random seed for reproducibility
        
    Returns:
        (train_dataset, val_dataset)
    """
    csv_path = os.path.join(data_dir, "train.csv")
    image_dir = os.path.join(data_dir, "train_images")
    
    df = pd.read_csv(csv_path)
    
    # Stratified split
    train_df, val_df = train_test_split(
        df, test_size=val_split, stratify=df["diagnosis"], random_state=seed
    )
    
    # Build datasets
    train_paths = [os.path.join(image_dir, f"{row.id_code}.png") for _, row in train_df.iterrows()]
    val_paths = [os.path.join(image_dir, f"{row.id_code}.png") for _, row in val_df.iterrows()]
    
    train_ds = DRDataset(
        train_paths, train_df["diagnosis"].tolist(),
        FundusAugmentation.train_transform(image_size),
    )
    
    val_ds = DRDataset(
        val_paths, val_df["diagnosis"].tolist(),
        FundusAugmentation.val_transform(image_size),
    )
    
    print(f"📊 APTOS 2019 — Train: {len(train_ds)}, Val: {len(val_ds)}")
    print(f"📊 Class distribution (train): {train_df['diagnosis'].value_counts().to_dict()}")
    
    return train_ds, val_ds


def prepare_eyepacs(
    data_dir: str,
    val_split: float = 0.2,
    image_size: int = 384,
    max_samples: int = None,
    seed: int = 42,
) -> Tuple[DRDataset, DRDataset]:
    """
    Prepare EyePACS dataset.
    
    Args:
        data_dir: Path to EyePACS dataset root
        val_split: Validation split ratio
        image_size: Target image size
        max_samples: Limit samples (EyePACS is very large)
        seed: Random seed
        
    Returns:
        (train_dataset, val_dataset)
    """
    csv_path = os.path.join(data_dir, "trainLabels.csv")
    image_dir = os.path.join(data_dir, "train")
    
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"image": "id_code", "level": "diagnosis"})
    
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=seed)
    
    # Stratified split
    train_df, val_df = train_test_split(
        df, test_size=val_split, stratify=df["diagnosis"], random_state=seed
    )
    
    train_paths = [os.path.join(image_dir, f"{row.id_code}.jpeg") for _, row in train_df.iterrows()]
    val_paths = [os.path.join(image_dir, f"{row.id_code}.jpeg") for _, row in val_df.iterrows()]
    
    train_ds = DRDataset(
        train_paths, train_df["diagnosis"].tolist(),
        FundusAugmentation.train_transform(image_size),
    )
    
    val_ds = DRDataset(
        val_paths, val_df["diagnosis"].tolist(),
        FundusAugmentation.val_transform(image_size),
    )
    
    print(f"📊 EyePACS — Train: {len(train_ds)}, Val: {len(val_ds)}")
    
    return train_ds, val_ds


def get_class_weights(labels: list, num_classes: int = 5) -> list:
    """
    Compute class weights for imbalanced DR datasets.
    
    Uses inverse frequency weighting.
    """
    import numpy as np
    
    counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = total / (num_classes * counts + 1e-6)
    
    # Normalize
    weights = weights / weights.sum() * num_classes
    
    return weights.tolist()


if __name__ == "__main__":
    print("Dataset preparation module ready.")
    print("Usage in Kaggle:")
    print('  from src.preprocessing.prepare_dataset import prepare_aptos')
    print('  train_ds, val_ds = prepare_aptos("/kaggle/input/aptos2019")')
