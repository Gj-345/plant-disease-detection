import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
import matplotlib.pyplot as plt
import joblib
import os
import time
import numpy as np
from model import create_model

# Config
DATA_DIR = '../data/PlantVillage'
MODELS_DIR = 'models'
BATCH_SIZE = 32
EPOCHS = 30
LR = 0.00005
IMAGE_SIZE = 224

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform

def get_sampler(dataset):
    # Address class imbalance with a WeightedRandomSampler
    class_counts = np.zeros(len(dataset.dataset.classes))
    for _, label in dataset:
        class_counts[label] += 1

    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[label] for _, label in dataset]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

def train():
    train_transform, val_transform = get_transforms()

    print("Loading dataset...")
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"Classes: {num_classes}")
    print(f"Total images: {len(full_dataset)}")

    # Show image count per class
    class_counts = {}
    for _, label in full_dataset:
        class_counts[class_names[label]] = class_counts.get(class_names[label], 0) + 1
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls}: {count}")

    # 80:20 train/val split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Use val_transform for the validation set
    val_dataset.dataset.transform = val_transform

    # WeightedRandomSampler to address class imbalance
    print("\nCalculating class weights...")
    sampler = get_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        sampler=sampler, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # Model
    model = create_model(num_classes).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=1e-3
    )

    # Automatically reduce LR when val_acc plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max',
        factor=0.5, patience=3
    )

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    best_val_acc = 0.0
    patience_counter = 0
    EARLY_STOP = 8   # Stop if val_acc hasn't improved in 8 epochs

    print("\nStarting training...")
    print("=" * 75)

    for epoch in range(EPOCHS):
        start = time.time()

        # Training
        model.train()
        train_loss, train_correct = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()

        # Validation
        model.eval()
        val_loss, val_correct = 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()

        # Metrics
        train_acc = 100 * train_correct / len(train_dataset)
        val_acc = 100 * val_correct / len(val_dataset)
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        elapsed = time.time() - start

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch [{epoch+1:2d}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.2f}% | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            os.makedirs(MODELS_DIR, exist_ok=True)
            torch.save(model.state_dict(), f'{MODELS_DIR}/best_model.pth')
            print(f"  ✅ Best model saved! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        scheduler.step(val_acc)

    # Save class names
    joblib.dump(class_names, f'{MODELS_DIR}/class_names.pkl')
    print(f"\n{'='*75}")
    print(f"Training done! Best Val Accuracy: {best_val_acc:.2f}%")

    plot_history(history, best_val_acc)

def plot_history(history, best_acc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', markersize=4)
    ax1.plot(epochs, history['val_loss'], 'r-o', label='Val Loss', markersize=4)
    ax1.set_title('Loss')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_acc'], 'b-o', label='Train Acc', markersize=4)
    ax2.plot(epochs, history['val_acc'], 'r-o', label='Val Acc', markersize=4)
    ax2.set_title(f'Accuracy (Best Val: {best_acc:.2f}%)')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{MODELS_DIR}/training_history.png', dpi=150)
    plt.show()
    print("Saved: models/training_history.png")

if __name__ == '__main__':
    train()