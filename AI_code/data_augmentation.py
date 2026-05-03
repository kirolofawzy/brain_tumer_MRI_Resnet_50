# src/01_data_augmentation.py

import torchvision.transforms as transforms


def get_train_transforms(img_size=224):

    train_transforms = transforms.Compose([

        transforms.Resize((img_size, img_size)),

        # Medical Safe Augmentations
        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(10),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),

        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485],
            std=[0.229]
        )
    ])

    return train_transforms


def get_val_test_transforms(img_size=224):

    val_test_transforms = transforms.Compose([

        transforms.Resize((img_size, img_size)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485],
            std=[0.229]
        )
    ])

    return val_test_transforms