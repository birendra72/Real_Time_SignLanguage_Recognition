"""
ASL Dataset Loader and Preprocessor

This module handles loading ASL alphabet images, applying augmentation,
and creating PyTorch DataLoaders for training and evaluation.

Expected dataset structure:
    data/raw/asl_dataset/
        A/
            image1.jpg
            image2.jpg
            ...
        B/
            image1.jpg
            ...
        ...
        Z/
            image1.jpg
            ...
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, List
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


class ASLDataset(Dataset):
    """
    ASL Alphabet Dataset
    
    Args:
        root_dir (str): Root directory containing class folders (A-Z)
        transform (Optional[callable]): Optional transform to apply to images
        target_size (Tuple[int, int]): Target image size (default: 224x224)
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[callable] = None,
        target_size: Tuple[int, int] = (224, 224)
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.target_size = target_size
        
        # Auto-detect class labels from directory structure
        self.classes = sorted([
            d for d in os.listdir(root_dir) 
            if os.path.isdir(os.path.join(root_dir, d)) and not d.startswith('.')
        ])
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        print(f"\n{'='*60}")
        print(f"🎯 Dataset Initialization")
        print(f"{'='*60}")
        print(f"📁 Root directory: {root_dir}")
        print(f"📊 Detected {len(self.classes)} classes: {', '.join(self.classes)}")
        
        # Load all image paths and labels
        self.samples = self._load_samples()
        
        print(f"✅ Loaded {len(self.samples)} images total")
        print(f"{'='*60}\n")
        self._print_class_distribution()
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load all image paths and their corresponding labels"""
        samples = []
        
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            
            if not os.path.isdir(class_dir):
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # Get all image files
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = os.path.join(class_dir, img_name)
                    samples.append((img_path, class_idx))
        
        return samples
    
    def _print_class_distribution(self):
        """Print distribution of samples per class with visual bars"""
        class_counts = {}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"📊 Class Distribution:")
        print(f"{'-'*60}")
        
        max_count = max(class_counts.values())
        for class_name in sorted(class_counts.keys()):
            count = class_counts[class_name]
            bar_length = int((count / max_count) * 30)
            bar = '█' * bar_length
            print(f"  {class_name:10s}: {count:5d} {'█' * bar_length}")
        
        print(f"{'-'*60}")
        print(f"📈 Statistics:")
        counts = list(class_counts.values())
        print(f"  Min: {min(counts)}, Max: {max(counts)}, Avg: {sum(counts)/len(counts):.1f}")
        print()
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item by index
        
        Args:
            idx (int): Sample index
            
        Returns:
            tuple: (image, label)
                - image: torch.Tensor of shape (3, H, W)
                - label: int class index
        """
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Resize to target size
        image = image.resize(self.target_size, Image.BILINEAR)
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        else:
            # Default: convert to tensor and normalize
            image = transforms.ToTensor()(image)
            image = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )(image)
        
        return image, label


def get_train_transform(config: dict) -> transforms.Compose:
    """
    Get training data augmentation transforms
    
    Args:
        config (dict): Augmentation configuration
        
    Returns:
        transforms.Compose: Composed transforms
    """
    augmentation = config.get('augmentation', {})
    
    transform_list = [
        # Random rotation
        transforms.RandomRotation(
            degrees=augmentation.get('rotation_range', 15)
        ),
        
        # Random horizontal flip
        transforms.RandomHorizontalFlip(p=0.5) 
            if augmentation.get('horizontal_flip', True) else transforms.Lambda(lambda x: x),
        
        # Color jitter (brightness, contrast)
        transforms.ColorJitter(
            brightness=augmentation.get('brightness_range', [0.8, 1.2]),
            contrast=augmentation.get('contrast_range', [0.8, 1.2])
        ),
        
        # Random perspective
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        
        # Random affine
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),
        
        # Convert to tensor
        transforms.ToTensor(),
        
        # Normalize (ImageNet mean and std)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ]
    
    return transforms.Compose(transform_list)


def get_val_transform() -> transforms.Compose:
    """
    Get validation/test transforms (no augmentation)
    
    Returns:
        transforms.Compose: Composed transforms
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def create_dataloaders(
    config: dict,
    batch_size: Optional[int] = None,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        config (dict): Configuration dictionary
        batch_size (Optional[int]): Batch size (overrides config if provided)
        num_workers (int): Number of worker threads for data loading
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Get configuration
    dataset_path = config.get('data', {}).get('dataset_path', 'data/raw/asl_dataset')
    train_split = config.get('training', {}).get('train_split', 0.7)
    val_split = config.get('training', {}).get('val_split', 0.15)
    test_split = config.get('training', {}).get('test_split', 0.15)
    
    if batch_size is None:
        batch_size = config.get('training', {}).get('batch_size', 32)
    
    target_size = tuple(config.get('model', {}).get('input_size', [224, 224]))
    
    # Create full dataset
    full_dataset = ASLDataset(
        root_dir=dataset_path,
        transform=None,  # Will set transform per split
        target_size=target_size
    )
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # Reproducible splits
    )
    
    # Set transforms for each split
    train_transform = get_train_transform(config)
    val_transform = get_val_transform()
    
    # Wrap datasets with transforms
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
    print(f"\n{'='*60}")
    print(f"📦 Dataset Splitting")
    print(f"{'='*60}")
    print(f"Total samples: {total_size}")
    print(f"  🎓 Train: {train_size} ({train_split*100:.0f}%)")
    print(f"  ✅ Val:   {val_size} ({val_split*100:.0f}%)")
    print(f"  🧪 Test:  {test_size} ({test_split*100:.0f}%)")
    print(f"{'='*60}\n")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, test_loader


def test_dataset():
    """Test dataset loading"""
    import yaml
    
    print("Testing ASL Dataset...")
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Check if dataset exists
    dataset_path = config['data']['dataset_path']
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at: {dataset_path}")
        print("Please download an ASL dataset first!")
        return
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(config, batch_size=8)
    
    # Test loading a batch
    print("\nTesting batch loading:")
    for images, labels in train_loader:
        print(f"  Batch shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  First 5 labels: {labels[:5]}")
        print(f"  Image dtype: {images.dtype}")
        print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
        break
    
    print("\n✓ Dataset test passed!")


if __name__ == "__main__":
    test_dataset()
