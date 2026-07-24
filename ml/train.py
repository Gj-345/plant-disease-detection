import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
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
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SPLIT_SEED = 42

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

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    return train_transform, eval_transform

def stratified_split(targets, val_frac, test_frac, seed):
    # Split indices per class so train/val/test each keep the original class proportions
    targets = np.array(targets)
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(targets):
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        n_val = round(len(cls_idx) * val_frac)
        n_test = round(len(cls_idx) * test_frac)
        val_idx.extend(cls_idx[:n_val])
        test_idx.extend(cls_idx[n_val:n_val + n_test])
        train_idx.extend(cls_idx[n_val + n_test:])

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)

def get_sampler(labels):
    # Address class imbalance with a WeightedRandomSampler
    class_counts = np.bincount(labels)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(loader)
    acc = 100 * correct / len(loader.dataset)
    return avg_loss, acc

def train():
    train_transform, eval_transform = get_transforms()

    print("Loading dataset...")
    # Two separate ImageFolder instances (same directory, same sample order) so
    # train and eval subsets can carry different transforms without one overwriting
    # the other, as they would if both Subsets shared a single underlying dataset.
    train_base = datasets.ImageFolder(DATA_DIR, transform=train_transform)
    eval_base = datasets.ImageFolder(DATA_DIR, transform=eval_transform)
    class_names = train_base.classes
    num_classes = len(class_names)

    print(f"Classes: {num_classes}")
    print(f"Total images: {len(train_base)}")

    # Show image count per class
    targets = np.array(train_base.targets)
    for cls, idx in zip(class_names, range(num_classes)):
        print(f"  {cls}: {(targets == idx).sum()}")

    # Stratified 70:15:15 train/val/test split
    train_idx, val_idx, test_idx = stratified_split(
        targets, VAL_SPLIT, TEST_SPLIT, SPLIT_SEED
    )

    train_dataset = Subset(train_base, train_idx)
    val_dataset = Subset(eval_base, val_idx)
    test_dataset = Subset(eval_base, test_idx)

    # WeightedRandomSampler to address class imbalance (train split only)
    print("\nCalculating class weights...")
    sampler = get_sampler(targets[train_idx])

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        sampler=sampler, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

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

        # Validation (used for checkpointing / early stopping / LR schedule only)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        # Metrics
        train_acc = 100 * train_correct / len(train_dataset)
        avg_train_loss = train_loss / len(train_loader)
        elapsed = time.time() - start

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch [{epoch+1:2d}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            os.makedirs(MODELS_DIR, exist_ok=True)
            torch.save(model.state_dict(), f'{MODELS_DIR}/best_model.pth')
            print(f"  Best model saved! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        scheduler.step(val_acc)

    # Save class names
    joblib.dump(class_names, f'{MODELS_DIR}/class_names.pkl')

    # Reload the best checkpoint (not necessarily the last epoch) and report the
    # held-out test accuracy — the only number that hasn't influenced training
    # or checkpoint selection in any way.
    model.load_state_dict(torch.load(f'{MODELS_DIR}/best_model.pth', map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion)

    print(f"\n{'='*75}")
    print(f"Training done! Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"Held-out Test Accuracy: {test_acc:.2f}% (Test Loss: {test_loss:.4f})")

    plot_history(history, best_val_acc, test_acc)

def plot_history(history, best_val_acc, test_acc):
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
    ax2.set_title(f'Accuracy (Best Val: {best_val_acc:.2f}% | Test: {test_acc:.2f}%)')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{MODELS_DIR}/training_history.png', dpi=150)
    plt.show()
    print("Saved: models/training_history.png")

if __name__ == '__main__':
    train()
