"""ResNet18 pré-entraîné pour une classification ImageFolder."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ImageNetResNet18(nn.Module):
    """ResNet18 ImageNet1K_V1 avec une nouvelle tête de classification."""

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        # CIFAR-10 contient des images 32x32 : le max-pooling initial de
        # ResNet18 est conçu pour ImageNet (224x224) et réduit trop vite la
        # résolution. On conserve conv1 pré-entraînée mais on retire ce pool.
        # `torchvision` annote maxpool comme MaxPool2d, mais PyTorch permet
        # de remplacer ce sous-module par Identity pour les images 32x32.
        setattr(self.backbone, "maxpool", nn.Identity())
        input_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(input_features, num_classes)

    @property
    def classifier(self) -> nn.Linear:
        return self.backbone.fc

    def freeze_backbone(self) -> None:
        """Gèle toutes les couches sauf la tête linéaire."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def unfreeze_layer4(self) -> None:
        """Dégèle layer4 et conserve la tête entraînable."""
        self.freeze_backbone()
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

    def forward(self, images):
        return self.backbone(images)
