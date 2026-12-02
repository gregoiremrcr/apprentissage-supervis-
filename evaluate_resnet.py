"""Évaluation d'un checkpoint ResNet18 sur CIFAR-10."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from resnet_model import ImageNetResNet18


def main(args):
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"Périphérique utilisé : {device}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    classes = checkpoint["classes"]
    model = ImageNetResNet18(len(classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    dataset = datasets.CIFAR10(args.data, train=False, download=True, transform=transform)
    if dataset.classes != classes:
        raise ValueError("Les classes CIFAR-10 ne correspondent pas au checkpoint.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            labels = labels.to(device)
            logits = model(images.to(device))
            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()

    print(f"checkpoint : {args.checkpoint}")
    print(f"phase      : {checkpoint.get('phase', 'inconnue')}")
    print(f"loss       : {loss_sum / total:.4f}")
    print(f"accuracy   : {correct / total:.2%} ({correct}/{total})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_cifar10.pt")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cuda", action="store_true", help="Utiliser CUDA au lieu du CPU")
    main(parser.parse_args())
