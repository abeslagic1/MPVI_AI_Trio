"""Metode balansiranja S1-S5. Primjenjuju se SAMO na skup za treniranje."""
import numpy as np
import torch
from torchvision.transforms import v2 as T

from .postavke import CILJ_PO_KLASI, CILJ_S5

# Transformacije za augmentaciju (ne mijenjaju dijagnozu lezije)
AUGMENTACIJA = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomAffine(degrees=30, scale=(0.9, 1.1)),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.RandomGrayscale(p=0.1),
])


def random_oversampling(x, y, seed, broj_klasa, cilj=CILJ_PO_KLASI):
    """S1: kopira slike manjinskih klasa dok svaka ne dostigne `cilj`."""
    rng = np.random.default_rng(seed)
    indeksi = []
    for k in range(broj_klasa):
        idx_k = np.where(y == k)[0]
        indeksi.extend(idx_k)
        if len(idx_k) < cilj:
            indeksi.extend(rng.choice(idx_k, cilj - len(idx_k), replace=True))
    indeksi = np.array(indeksi)
    return x[indeksi], y[indeksi]


def augmentacija(x, y, seed, broj_klasa, cilj=CILJ_PO_KLASI):
    """S2: umjesto kopija dodaje nove, izmijenjene slike."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nove_x, nove_y = [x], [y]
    for k in range(broj_klasa):
        idx_k = np.where(y == k)[0]
        if len(idx_k) < cilj:
            izvor = rng.choice(idx_k, cilj - len(idx_k), replace=True)
            nove_x.append(torch.stack([AUGMENTACIJA(x[i]) for i in izvor]))
            nove_y.append(np.full(len(izvor), k))
    return torch.cat(nove_x), np.concatenate(nove_y)


def random_undersampling(x, y, seed, nv, cilj=CILJ_PO_KLASI):
    """S3: od najbrojnije klase (NV) zadržava `cilj` nasumičnih slika."""
    rng = np.random.default_rng(seed)
    zadrzi_nv = rng.choice(np.where(y == nv)[0], cilj, replace=False)
    indeksi = np.concatenate([np.where(y != nv)[0], zadrzi_nv])
    return x[indeksi], y[indeksi]


def tezine_klasa(y, broj_klasa):
    """S4: w_c = N / (K * N_c), pa rjeđa klasa ima veću težinu u funkciji gubitka."""
    brojevi = np.bincount(y, minlength=broj_klasa)
    return torch.tensor(len(y) / (broj_klasa * brojevi), dtype=torch.float32)


def primijeni_metodu(metoda, x, y, seed, broj_klasa, nv):
    """Vraća (x_train, y_train, težine klasa ili None)."""
    tezine = None
    if metoda == "S1":
        x, y = random_oversampling(x, y, seed, broj_klasa)
    elif metoda == "S2":
        x, y = augmentacija(x, y, seed, broj_klasa)
    elif metoda == "S3":
        x, y = random_undersampling(x, y, seed, nv)
    elif metoda == "S4":
        tezine = tezine_klasa(y, broj_klasa)
    elif metoda == "S5":
        x, y = random_undersampling(x, y, seed, nv, cilj=CILJ_S5)
        x, y = augmentacija(x, y, seed, broj_klasa, cilj=CILJ_S5)
    elif metoda != "S0":
        raise ValueError(f"Nepoznata metoda: {metoda}")
    return x, y, tezine
