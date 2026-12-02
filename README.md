# Classification CIFAR-10 avec PyTorch

Projet de deep learning comparant trois architectures pour la classification des 10 classes du dataset CIFAR-10 :

- un MLP ;
- un CNN convolutionnel ;
- un ResNet18 pré-entraîné sur ImageNet avec transfer learning.

Les métriques d'entraînement sont enregistrées dans TensorBoard, et les meilleurs checkpoints sont sauvegardés automatiquement.

## Dataset

CIFAR-10 contient 60 000 images couleur de 32 x 32 pixels :

- 50 000 images d'entraînement ;
- 10 000 images de test ;
- 10 classes : avion, automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau et camion.

Pour l'entraînement, les 50 000 images disponibles sont divisées en :

- 45 000 images pour l'entraînement ;
- 5 000 images pour la validation.

La séparation est reproductible grâce à une graine aléatoire.

## Modèles

### MLP

[model.py](model.py) implémente un perceptron multicouche prenant les pixels aplatis en entrée :

- 512 neurones ;
- 128 neurones ;
- dropout ;
- 10 sorties correspondant aux classes CIFAR-10.

### CNN

[cnn_model.py](cnn_model.py) utilise trois blocs convolutionnels suivis de max-pooling :

- convolutions 3 x 3 ;
- ReLU ;
- max-pooling ;
- classification entièrement connectée ;
- dropout.

### ResNet18

[resnet_model.py](resnet_model.py) adapte un ResNet18 pré-entraîné avec les poids ImageNet1K_V1 :

- backbone gelé pour entraîner uniquement la tête linéaire ;
- puis dégèle du bloc `layer4` et de la tête pour le fine-tuning ;
- adaptation des couches pour des images 32 x 32 ;
- data augmentation avec recadrage aléatoire et retournement horizontal.

## Installation

Créer et activer un environnement virtuel sous Windows :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Entraînement

Le dataset est téléchargé automatiquement dans le dossier `data/` s'il n'est pas déjà présent.

### MLP

```powershell
python train.py --epochs 20 --batch-size 64
```

### CNN

```powershell
python train_cnn.py --epochs 20 --batch-size 32
```

### ResNet18

```powershell
python train_resnet.py --head-epochs 5 --finetune-epochs 10 --batch-size 128
```

Ajouter `--cpu` aux commandes MLP et CNN pour forcer l'utilisation du CPU.
Le ResNet18 utilise CUDA uniquement lorsque `--cuda` est fourni.

## Évaluation

Évaluer un checkpoint sur le jeu de test :

```powershell
python evaluate.py --split test
python evaluate_cnn.py --split test
python evaluate_resnet.py
```

Pour évaluer sur la séparation de validation :

```powershell
python evaluate.py --split val
python evaluate_cnn.py --split val
```

Chaque évaluation affiche la perte moyenne, l'accuracy et le nombre de prédictions correctes.

## Visualisation TensorBoard

Après l'entraînement :

```powershell
tensorboard --logdir=runs
```

Puis ouvrir l'adresse indiquée dans le terminal, généralement `http://localhost:6006`.

## Résultats enregistrés

```text
checkpoints/
  mlp_cifar10.pt
  cnn_cifar10.pt
  resnet18_cifar10.pt
runs/
  mlp_cifar10/
  cnn_cifar10/
  resnet18_cifar10/
```

Les dossiers `data/`, `checkpoints/`, `runs/` et `.venv/` sont ignorés par Git via `.gitignore`.

## Structure du projet

```text
train.py             Entraînement du MLP
train_cnn.py         Entraînement du CNN
train_resnet.py      Transfer learning et fine-tuning du ResNet18
evaluate.py          Évaluation du MLP
evaluate_cnn.py      Évaluation du CNN
evaluate_resnet.py   Évaluation du ResNet18
model.py             Architecture MLP
cnn_model.py         Architecture CNN
resnet_model.py      Architecture ResNet18
requirements.txt     Dépendances Python
```
