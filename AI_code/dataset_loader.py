import os
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from data_augmentation import (
    get_train_transforms,
    get_val_test_transforms
)

# Define paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "dataset_70_15_15"))

# Load datasets
train_dataset = ImageFolder(
    os.path.join(DATASET_ROOT, "train"),
    transform=get_train_transforms()
)

val_dataset = ImageFolder(
    os.path.join(DATASET_ROOT, "val"),
    transform=get_val_test_transforms()
)

test_dataset = ImageFolder(
    os.path.join(DATASET_ROOT, "test"),
    transform=get_val_test_transforms()
)

# Define Loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, pin_memory=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, pin_memory=True, num_workers=2)

if __name__ == "__main__":
    # Debug prints
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")
    print(f"Classes: {train_dataset.class_to_idx}")

    # Test a batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")