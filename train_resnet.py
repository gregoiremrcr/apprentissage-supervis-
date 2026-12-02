"""
Phase 1 : tête linéaire seule, backbone gelé.
Phase 2 : layer4 + tête linéaire entraînées ensemble.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from resnet_model import ImageNetResNet18
from train import run_epoch, set_seed


IMAGE_SIZE = 32
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def make_loaders(data_dir: Path, batch_size: int, seed: int):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_base = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
    val_base = datasets.CIFAR10(data_dir, train=True, download=True, transform=val_transform)
    indices = torch.randperm(len(train_base), generator=torch.Generator().manual_seed(seed))
    train_indices, val_indices = indices[:45_000], indices[45_000:]
    train_set = Subset(train_base, train_indices.tolist())
    val_set = Subset(val_base, val_indices.tolist())
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0),
        train_base.classes,
    )


def make_imagefolder_loaders(data_dir: Path, batch_size: int):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            "Dataset introuvable. Le dossier --data doit contenir "
            f"'train' et 'val'. Recherché : {train_dir} et {val_dir}"
        )
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    train_set = datasets.ImageFolder(train_dir, transform=train_transform)
    val_set = datasets.ImageFolder(val_dir, transform=val_transform)
    if train_set.classes != val_set.classes:
        raise ValueError("Les classes de train et de val doivent être identiques.")
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0),
        train_set.classes,
    )


def train_phase(
    model, train_loader, val_loader, criterion, optimizer, device,
    start, epochs, name, args, classes, writer=None, best_accuracy=-1.0,
):
    for offset in range(epochs):
        epoch = start + offset + 1
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer, device,
            progress=f"{name} epoch {epoch} entraînement",
            freeze_backbone=(name == "tête seule"),
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, device=device,
            progress=f"{name} epoch {epoch} validation",
        )
        print(
            f"{name} | epoch {epoch:02d} | "
            f"train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f} acc {val_accuracy:.2%}"
        )
        if writer:
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars(
                "accuracy", {"train": train_accuracy, "val": val_accuracy}, epoch
            )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_classes": len(classes),
                    "classes": classes,
                    "phase": name,
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                },
                args.checkpoint,
            )
            print(f"  checkpoint sauvegardé : {args.checkpoint}")
    return start + epochs, best_accuracy


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"Périphérique utilisé : {device}")
    data_dir = Path(args.data)
    train_loader, val_loader, classes = make_loaders(data_dir, args.batch_size, args.seed)
    model = ImageNetResNet18(len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.log_dir)
    except ImportError:
        writer = None
        print("TensorBoard indisponible : les courbes ne seront pas enregistrées.")

    model.freeze_backbone()
    optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=args.head_lr,
    )
    completed, best_accuracy = train_phase(
        model, train_loader, val_loader, criterion, optimizer, device,
        0, args.head_epochs, "tête seule", args, classes,
        writer=writer,
    )

    if args.finetune_epochs > 0:
        model.unfreeze_layer4()
        optimizer = torch.optim.Adam(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=args.finetune_lr,
        )
        train_phase(
            model, train_loader, val_loader, criterion, optimizer, device,
            completed, args.finetune_epochs, "layer4 + tête", args, classes,
            writer=writer, best_accuracy=best_accuracy,
        )
    if writer:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_cifar10.pt")
    parser.add_argument("--log-dir", default="runs/resnet18_cifar10")
    parser.add_argument("--head-epochs", type=int, default=1)
    parser.add_argument("--finetune-epochs", type=int, default=1)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    # Les images CIFAR-10 restent en 32x32 : un batch plus grand accélère le CPU.
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true", help="Utiliser CUDA au lieu du CPU")
    main(parser.parse_args())
