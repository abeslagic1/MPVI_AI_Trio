"""Učitavanje skupa DermaMNIST, spajanje rijetkih klasa i priprema tenzora."""
import os

import numpy as np
import torch
from medmnist import DermaMNIST
from torch.utils.data import DataLoader, TensorDataset

from .postavke import BATCH

# Oznake klasa za obje varijante zadatka: indeks u listi = labela
OZNAKE = {
    7: ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"],
    5: ["NV", "MEL", "BKL", "BCC", "OTHERS"],      # OTHERS = AKIEC + DF + VASC
}
# Stara labela (0-6) -> nova labela (0-4)
MAPIRANJE_5 = np.array([4, 3, 2, 4, 1, 0, 4])

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def ucitaj_podatke(rezolucija, broj_klasa=7, data_dir="data"):
    """Vraća {'train': (slike, labele), 'val': ..., 'test': ...}.

    Slike su numpy niz oblika (N, H, W, 3) s vrijednostima 0-255.
    Za broj_klasa=5 tri najrjeđe klase se spajaju u OTHERS, isto u sva tri podskupa.
    """
    os.makedirs(data_dir, exist_ok=True)
    podaci = {}
    for podskup in ["train", "val", "test"]:
        ds = DermaMNIST(split=podskup, download=True, size=rezolucija, root=data_dir)
        labele = ds.labels.reshape(-1).astype(np.int64)
        if broj_klasa == 5:
            labele = MAPIRANJE_5[labele]
        podaci[podskup] = (ds.imgs, labele)
    return podaci


def u_tenzor(slike):
    """(N, H, W, 3) numpy -> (N, 3, H, W) uint8 tenzor."""
    return torch.from_numpy(np.ascontiguousarray(slike)).permute(0, 3, 1, 2).contiguous()


def normalizuj(x):
    """uint8 [0, 255] -> float, pa standardizacija po kanalima (ImageNet)."""
    x = x.float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def napravi_loader(x, y, mijesaj):
    return DataLoader(TensorDataset(x, torch.as_tensor(y)), batch_size=BATCH,
                      shuffle=mijesaj, num_workers=2, pin_memory=torch.cuda.is_available())
