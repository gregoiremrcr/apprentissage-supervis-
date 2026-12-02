"""Évaluation d'un checkpoint MLP CIFAR-10 sur validation ou test.

Exemples : python evaluate.py
           python evaluate.py --split val
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import ImageMLP


MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("model_config", {})
    model = ImageMLP(**config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if args.split == "test":
        dataset = datasets.CIFAR10(args.data, train=False, download=True, transform=transform)
    else:
        full_train = datasets.CIFAR10(args.data, train=True, download=True, transform=transform)
        _, dataset = random_split(
            full_train,
            [45_000, 5_000],
            generator=torch.Generator().manual_seed(checkpoint.get("seed", 42)),
        )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            labels = labels.to(device)
            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()

    print(f"split : {args.split}")
    print(f"loss  : {loss_sum / total:.4f}")
    print(f"acc   : {correct / total:.2%} ({correct}/{total})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/mlp_cifar10.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
