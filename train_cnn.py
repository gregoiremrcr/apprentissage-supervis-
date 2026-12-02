"""Entraînement et validation d'un CNN sur CIFAR-10."""

import argparse
from pathlib import Path

import torch
from torch import nn

from cnn_model import ImageCNN
from train import make_loaders, run_epoch, set_seed


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader, val_loader = make_loaders(Path(args.data), args.batch_size, args.seed)
    model = ImageCNN(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.log_dir)
    except ImportError:
        writer = None
        print("TensorBoard indisponible : les courbes ne seront pas enregistrées.")

    best_val_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer, device,
            progress=f"epoch {epoch} entraînement",
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, device=device,
            progress=f"epoch {epoch} validation",
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f} acc {val_accuracy:.2%}"
        )
        if writer:
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars(
                "accuracy", {"train": train_accuracy, "val": val_accuracy}, epoch
            )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {"dropout": args.dropout},
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "seed": args.seed,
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
    parser.add_argument("--checkpoint", default="checkpoints/cnn_cifar10.pt")
    parser.add_argument("--log-dir", default="runs/cnn_cifar10")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
