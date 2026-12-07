"""
mnist_utils.py
Fonctions et classes réutilisables du TP PyTorch / MNIST.

Usage dans un notebook :
    %load_ext autoreload
    %autoreload 2
    from mnist_utils import *
"""

import copy
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


# =============================================================================
# Constantes et réglages
# =============================================================================

MEAN = 0.1307   # moyenne des pixels du train MNIST (après ToTensor)
STD = 0.3081    # écart-type des pixels du train MNIST


def get_device():
    """Le GPU s'il est disponible, sinon le CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Données
# =============================================================================

def get_transforms(augment=False):
    """Recette de transformation. augment=True ajoute rotation et décalage aléatoires (train uniquement)."""
    etapes = []
    if augment:
        etapes.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)))
    etapes += [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))]
    return transforms.Compose(etapes)


def get_dataloaders(data_dir="../data", batch_size=64, val_size=5000, augment=False, seed=0):
    """
    Renvoie (train_loader, val_loader, test_loader).

    - Le train MNIST (60 000) est découpé en train / validation par UN seul tirage aléatoire.
    - Les indices d'entraînement sont lus dans un dataset avec augmentation (si augment=True),
      les indices de validation dans un dataset sans augmentation : train et validation
      sont garantis disjoints, et la validation n'est jamais augmentée.
    """
    train_plain = datasets.MNIST(root=data_dir, train=True, download=True, transform=get_transforms(False))
    train_aug = datasets.MNIST(root=data_dir, train=True, download=True, transform=get_transforms(augment))
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=get_transforms(False))

    n_train = len(train_plain) - val_size
    train_split, val_split = random_split(train_plain, [n_train, val_size],
                                          generator=torch.Generator().manual_seed(seed))

    train_subset = Subset(train_aug, train_split.indices)
    val_subset = Subset(train_plain, val_split.indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=1000, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
    return train_loader, val_loader, test_loader


# =============================================================================
# Modèles
# (les noms des couches ne changent pas : les fichiers .pt déjà sauvegardés restent rechargeables)
# =============================================================================

class Mlp(nn.Module):
    """784 → 128 → ReLU → 10. Total : 101 770 paramètres."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer_1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.layer_2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)          # (B, 1, 28, 28) → (B, 784)
        x = self.layer_1(x)          # (B, 128)
        x = self.relu(x)
        x = self.layer_2(x)          # (B, 10) logits
        return x


class CNN(nn.Module):
    def __init__(self, p_dropout=0.0, use_bn=False):
        super().__init__()
        self.convolution1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1, bias=not use_bn)
        self.convolution2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, bias=not use_bn)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(3136,128)
        self.linear2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(p_dropout)
        self.bn1 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(64) if use_bn else nn.Identity()



    def forward(self, x):
        """ CNN architecture :
          │  Conv2d(1 → 32, k=3, p=1)
             + ReLU
          ▼
        (B, 32, 28, 28)
          │  MaxPool2d(2)
          ▼
        (B, 32, 14, 14)
          │  Conv2d(32 → 64, k=3, p=1) +
             ReLU
          ▼
        (B, 64, 14, 14)
          │  MaxPool2d(2)
          ▼
        (B, 64, 7, 7)
          │  Flatten
          ▼
        (B, 3136)
          │  Linear(3136 → 128) +
             ReLU +
             Dropout(p)
          ▼
        (B, 128)
          │  Linear(128 → 10)
          ▼
        10 logits"""
        x = self.pool(self.relu(self.bn1(self.convolution1(x))))   # (B, 32, 14, 14)
        x = self.pool(self.relu(self.bn2(self.convolution2(x))))   # (B, 64, 7, 7)
        x = self.flatten(x)                                        # (B, 3136)
        x = self.relu(self.linear1(x))                             # (B, 128)
        x = self.dropout(x)
        x = self.linear2(x)

        return x



def count_parameters(model):
    """Nombre total de paramètres du modèle."""
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# Entraînement et évaluation
# =============================================================================

def train_one_epoch(model, loader, loss_fn, optimizer, device, verbose=False):
    """Une epoch d'entraînement. Renvoie la loss moyenne par image."""
    model.train()
    total_loss = 0.0
    for i, (imgs, lbls) in enumerate(loader):
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()                    # Oublier
        logits = model(imgs)                     # Prédire
        loss = loss_fn(logits, lbls)             # Mesurer
        loss.backward()                          # Remonter
        optimizer.step()                         # Corriger
        total_loss += loss.item() * lbls.size(0)
        if verbose and i % 200 == 0:
            print(f"  batch {i} -> loss : {loss.item():.4f}")
    return total_loss / len(loader.dataset)


def evaluate(model, loader, loss_fn, device):
    """Renvoie (loss moyenne, accuracy) sur tout le loader. Compte, ne moyenne pas des moyennes."""
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            total_loss += loss_fn(logits, lbls).item() * lbls.size(0)
            correct += (logits.argmax(dim=1) == lbls).sum().item()
    n = len(loader.dataset)
    return total_loss / n, correct / n


def fit(model, optimizer, train_loader, val_loader, loss_fn, device,
        n_epochs=15, patience=3, scheduler=None, verbose=True):
    """
    Entraîne avec early stopping sur la loss de validation.
    Recharge les meilleurs poids à la fin (le modèle est modifié sur place).
    Renvoie l'historique, avec la meilleure epoch (numérotée à partir de 1).
    """
    historique = {"train_loss": [], "val_loss": [], "val_accuracy": [], "lr": [], "duree": []}
    best_loss = float("inf")
    best_weights = None
    best_epoch = None
    sans_progres = 0

    for epoch in range(1, n_epochs + 1):
        debut = time.time()
        lr = optimizer.param_groups[0]["lr"]          # le lr utilisé pendant cette epoch
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        duree = time.time() - debut

        historique["train_loss"].append(train_loss)
        historique["val_loss"].append(val_loss)
        historique["val_accuracy"].append(val_acc)
        historique["lr"].append(lr)
        historique["duree"].append(duree)

        marque = ""
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())   # vraie copie, pas des références
            best_epoch = epoch
            sans_progres = 0
            marque = "  <- meilleur"
        else:
            sans_progres += 1

        if verbose:
            print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
                  f"| val acc {val_acc:.2%} | lr {lr:.1e} | {duree:.1f} s{marque}")

        if scheduler is not None:
            scheduler.step()

        if sans_progres >= patience:
            if verbose:
                print(f"Early stopping : {patience} epochs sans amélioration")
            break

    model.load_state_dict(best_weights)      # sur place : pas de réaffectation
    historique["best_epoch"] = best_epoch
    if verbose:
        print(f"Meilleure epoch : {best_epoch} (val loss {best_loss:.4f})")
    return historique


def run_experience(make_model, train_loader, val_loader, device, optimizer_name="adam", lr=1e-3,
                   weight_decay=0.0, n_epochs=15, patience=3, use_cosine=False, seed=0, verbose=True):
    """
    Une expérience complète et reproductible : graine → modèle → optimiseur → scheduler → fit.
    make_model : une fonction qui renvoie un modèle neuf, par exemple  lambda: CNN(p_dropout=0.5)
    Renvoie (model, historique).
    """
    torch.manual_seed(seed)
    model = make_model().to(device)

    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"optimiseur inconnu : {optimizer_name}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs) if use_cosine else None

    historique = fit(model, optimizer, train_loader, val_loader, nn.CrossEntropyLoss(), device,
                     n_epochs=n_epochs, patience=patience, scheduler=scheduler, verbose=verbose)
    return model, historique


# =============================================================================
# Analyse
# =============================================================================

def predict_all(model, loader, device):
    """Renvoie (labels, preds, probs) sur CPU, alignés sur l'ordre du loader (shuffle=False)."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            logits = model(imgs.to(device))          # un seul forward par batch
            probs = torch.softmax(logits, dim=1)
            all_labels.append(lbls)
            all_preds.append(probs.argmax(dim=1).cpu())
            all_probs.append(probs.cpu())
    return torch.cat(all_labels), torch.cat(all_preds), torch.cat(all_probs)


def confusion(labels, preds, n=10):
    """Matrice de confusion (lignes = vrai, colonnes = prédit), sans boucle."""
    return torch.bincount(labels * n + preds, minlength=n * n).view(n, n)


def metriques_par_classe(cm):
    """Renvoie (precision, rappel, f1), trois tenseurs de taille n_classes."""
    cm = cm.float()
    vp = cm.diag()
    precision = vp / cm.sum(dim=0)
    rappel = vp / cm.sum(dim=1)
    f1 = 2 * precision * rappel / (precision + rappel)
    return precision, rappel, f1


def courbe_decalage(model, images, labels, device, decalages=range(-6, 7)):
    """
    Probabilité moyenne de la vraie classe pour chaque décalage horizontal.
    images : (B, 1, 28, 28) sur CPU · labels : (B,)
    """
    model.eval()
    resultat = []
    with torch.no_grad():
        for k in decalages:
            imgs_dec = torch.roll(images, shifts=k, dims=3)          # dims=3 : la largeur
            probs = torch.softmax(model(imgs_dec.to(device)), dim=1).cpu()
            resultat.append(probs[torch.arange(len(labels)), labels].mean().item())
    return list(decalages), resultat


# =============================================================================
# Visualisation
# =============================================================================

def plot_historique(historique, titre=""):
    """Loss (train / validation) et accuracy de validation, avec la meilleure epoch marquée."""
    epochs = range(1, len(historique["train_loss"]) + 1)
    best = historique.get("best_epoch")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, historique["train_loss"], marker="o", label="train loss")
    ax1.plot(epochs, historique["val_loss"], marker="o", label="val loss")
    ax2.plot(epochs, historique["val_accuracy"], marker="o", label="val accuracy")
    for ax in (ax1, ax2):
        if best is not None:
            ax.axvline(best, color="grey", linestyle="--", label="meilleure epoch")
        ax.set_xlabel("epoch")
        ax.grid(True)
        ax.legend()
    ax1.set_title("Loss")
    ax2.set_title("Accuracy de validation")
    fig.suptitle(titre)
    plt.tight_layout()
    plt.show()


class CNN_GAP(nn.Module):
    """
    [Conv(1→32) → BN? → ReLU → Pool] → [Conv(32→64) → BN? → ReLU → Pool]
    → [Conv(64→n3) → BN? → ReLU] → GAP → Flatten → Dropout(p) → Linear(n3→10).

    p_dropout : 0.0 (défaut) = sans dropout
    use_bn    : False (défaut) = sans BatchNorm
    n3        : nombre de filtres de la 3e convolution (128 par défaut)
    Avec les valeurs par défaut : 93 962 paramètres.
    """

    def __init__(self, p_dropout=0.0, use_bn=False, n3=128):
        super().__init__()
        self.convolution1 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=not use_bn)
        self.convolution2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=not use_bn)
        self.convolution3 = nn.Conv2d(64, n3, kernel_size=3, padding=1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
        self.bn3 = nn.BatchNorm2d(n3) if use_bn else nn.Identity()
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p_dropout)
        self.linear = nn.Linear(n3, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.convolution1(x))))   # (B, 32, 14, 14)
        x = self.pool(self.relu(self.bn2(self.convolution2(x))))   # (B, 64, 7, 7)
        x = self.relu(self.bn3(self.convolution3(x)))              # (B, n3, 7, 7)
        x = self.gap(x)                                            # (B, n3, 1, 1)
        x = self.flatten(x)                                        # (B, n3)
        x = self.dropout(x)
        x = self.linear(x)                                         # (B, 10) logits
        return x
