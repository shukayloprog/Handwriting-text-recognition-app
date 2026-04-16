import argparse
import os
import warnings
from pathlib import Path

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import HWRDataset, NUM_CLASSES, collate_fn
from model import CRNN

# Гиперпараметры
IMG_HEIGHT = 64
IMG_WIDTH = 256
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.1
SAVE_DIR = Path("models")


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for images, targets, target_lengths, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        optimizer.zero_grad()

        output = model(images)                              # [T, B, num_classes]
        log_probs = nn.functional.log_softmax(output, dim=2)

        input_lengths = torch.full(
            (images.size(0),), output.size(0), dtype=torch.long, device=device
        )

        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()

        # Gradient clipping — стабилизирует обучение RNN
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    for images, targets, target_lengths, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        output = model(images)
        log_probs = nn.functional.log_softmax(output, dim=2)

        input_lengths = torch.full(
            (images.size(0),), output.size(0), dtype=torch.long, device=device
        )

        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Путь к папке с датасетом")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--finetune", type=str, default=None,
                        help="Путь к checkpoint для дообучения (fine-tune)")
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"Устройство: {device}")

    SAVE_DIR.mkdir(exist_ok=True)

    # Датасет
    full_dataset = HWRDataset(args.data, IMG_HEIGHT, IMG_WIDTH, augment=False)
    print(f"Всего примеров: {len(full_dataset)}")

    val_size = max(1, int(len(full_dataset) * VAL_SPLIT))
    train_size = len(full_dataset) - val_size
    indices = torch.randperm(len(full_dataset)).tolist()
    train_indices, val_indices = indices[:train_size], indices[train_size:]

    train_dataset = Subset(HWRDataset(args.data, IMG_HEIGHT, IMG_WIDTH, augment=True), train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2
    )

    # Модель
    model = CRNN(num_classes=NUM_CLASSES, img_height=IMG_HEIGHT).to(device)

    if args.finetune:
        checkpoint = torch.load(args.finetune, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_val_loss = checkpoint.get("val_loss", float("inf"))
        print(f"Загружен checkpoint: {args.finetune} (val loss: {start_val_loss:.4f})")
        if args.lr == LEARNING_RATE:
            args.lr = 1e-4  # Меньший LR для fine-tune

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров модели: {total_params:,}")

    # CTC Loss — blank индекс 0
    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:3d}/{args.epochs} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            path = SAVE_DIR / "best_model.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "num_classes": NUM_CLASSES,
                "img_height": IMG_HEIGHT,
                "img_width": IMG_WIDTH,
            }, path)
            print(f"  -> Сохранена лучшая модель (val loss: {val_loss:.4f})")

    print("Обучение завершено.")


if __name__ == "__main__":
    main()
