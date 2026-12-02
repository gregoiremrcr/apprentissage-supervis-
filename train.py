"""Entraînement et validation d'un MLP sur CIFAR-10.

Exemple : python train.py --epochs 20
"""

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import ImageMLP


MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(data_dir: Path, batch_size: int, seed: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    full_train = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train,
        [45_000, 5_000],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    device: torch.device | str = "cpu",
    progress: str | None = None,
    freeze_backbone: bool = False,
):
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone and hasattr(model, "backbone"):
        # Les BatchNorm du backbone gelé ne doivent pas modifier leurs
        # statistiques pendant l'entraînement de la tête seule.
        model.backbone.eval()
        if hasattr(model, "classifier"):
            model.classifier.train()
    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            if progress and (batch_index == 1 or batch_index % 50 == 0 or batch_index == len(loader)):
                print(f"\r{progress} : batch {batch_index}/{len(loader)}", end="", flush=True)

    if progress:
        print()

    return total_loss / total, correct / total


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader, val_loader = make_loaders(Path(args.data), args.batch_size, args.seed)
    model = ImageMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.log_dir)
    except ImportError:
        writer = None
        print("TensorBoard indisponible : les métriques ne seront pas journalisées.")

    best_val_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device=device)
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f} acc {val_accuracy:.2%}"
        )
        if writer:
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars("accuracy", {"train": train_accuracy, "val": val_accuracy}, epoch)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {"hidden1": 512, "hidden2": 128, "dropout": 0.2},
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "seed": args.seed,
                    "classes": CIFAR10_CLASSES,
                },
                checkpoint_path,
            )
            print(f"  checkpoint sauvegardé : {checkpoint_path}")

    if writer:
        writer.close()
    print(f"Meilleure accuracy validation : {best_val_accuracy:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/mlp_cifar10.pt")
    parser.add_argument("--log-dir", default="runs/mlp_cifar10")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
