import torch
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split

from src.config import (
    DATA_DIR,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    BATCH_SIZE,
    SEED,
    DEVICE
)

def get_dataloaders(batch_size=BATCH_SIZE):

    # Image transformations
    transform  = transforms.Compose([
        transforms.ToTensor(),

        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    # Download training dataset
    full_dataset = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform
    )

    # Download test dataset
    test_dataset = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    train_dataset, val_dataset = random_split(
        full_dataset,
        [TRAIN_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(SEED)
    )


    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    print("Training Samples: ", len(train_dataset))
    print("Validation Samples: ", len(val_dataset))
    print("Test Samples: ", len(test_dataset))

    return train_loader, val_loader, test_loader