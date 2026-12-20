import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dataset_loader import FundusDataset
from models.hybrid_model import HybridDRModel
from utils.transforms import train_transform, val_transform


# =====================================================
# PATHS
# =====================================================

train_csv = r"D:\Master Datasets\master datasets\data\master\train.csv"
val_csv = r"D:\Master Datasets\master datasets\data\master\validation.csv"

image_dir = r"D:\Master Datasets\master datasets\data\master\images"

checkpoint_path = "checkpoints/latest_checkpoint.pth"
best_model_path = "checkpoints/best_model.pth"


# =====================================================
# DEVICE
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# =====================================================
# DATASET
# =====================================================

train_dataset = FundusDataset(
    csv_file=train_csv,
    image_dir=image_dir,
    transform=train_transform
)

val_dataset = FundusDataset(
    csv_file=val_csv,
    image_dir=image_dir,
    transform=val_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# =====================================================
# MODEL
# =====================================================

model = HybridDRModel(
    num_classes=5
)

model = model.to(device)


# =====================================================
# FREEZE BACKBONES
# =====================================================

for param in model.resnet.parameters():
    param.requires_grad = False

for param in model.densenet.parameters():
    param.requires_grad = False

for param in model.efficientnet.parameters():
    param.requires_grad = False

for param in model.mobilenet.parameters():
    param.requires_grad = False

print("Backbones frozen")


# =====================================================
# LOSS
# =====================================================

criterion = nn.CrossEntropyLoss()


# =====================================================
# OPTIMIZER
# =====================================================

optimizer = torch.optim.Adam(
    model.fusion.parameters(),
    lr=0.001
)


# =====================================================
# MIXED PRECISION
# =====================================================

scaler = torch.cuda.amp.GradScaler()


# =====================================================
# TRAINING SETTINGS
# =====================================================

epochs = 10

start_epoch = 0

best_accuracy = 0


# =====================================================
# RESUME CHECKPOINT
# =====================================================

if os.path.exists(checkpoint_path):

    print("\nLoading latest checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_accuracy = checkpoint["best_accuracy"]

    print(
        f"Resuming from Epoch {start_epoch + 1}"
    )

else:

    print("\nStarting fresh training...")
    # =====================================================
# TRAINING LOOP
# =====================================================

for epoch in range(start_epoch, epochs):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch + 1}/{epochs}")
    print("=" * 60)

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(
        train_loader,
        desc=f"Training Epoch {epoch + 1}"
    ):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    train_loss = running_loss / len(train_loader)

    train_acc = 100 * correct / total

    print(f"Training Loss     : {train_loss:.4f}")
    print(f"Training Accuracy : {train_acc:.2f}%")



    # =====================================================
    # VALIDATION
    # =====================================================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in tqdm(
            val_loader,
            desc="Validation"
        ):

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)

            _, predicted = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    val_acc = 100 * correct / total

    print(f"Validation Accuracy : {val_acc:.2f}%")



    # =====================================================
    # SAVE BEST MODEL
    # =====================================================

    if val_acc > best_accuracy:

        best_accuracy = val_acc

        os.makedirs(
            "checkpoints",
            exist_ok=True
        )

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print(
            f"Best Model Saved ({best_accuracy:.2f}%)"
        )
            # =====================================================
    # SAVE LATEST CHECKPOINT (EVERY EPOCH)
    # =====================================================

    os.makedirs(
        "checkpoints",
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_accuracy": best_accuracy
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    print(
        f"Latest checkpoint saved (Epoch {epoch + 1})"
    )



# =====================================================
# TRAINING FINISHED
# =====================================================

print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)

print(
    f"Best Validation Accuracy: {best_accuracy:.2f}%"
)

print(
    f"Best Model Saved At: {best_model_path}"
)

print(
    f"Latest Checkpoint: {checkpoint_path}"
)