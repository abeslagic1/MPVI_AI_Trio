"""Postavke eksperimenta: iste vrijednosti kao u notebookovima 01 i 02."""

REZOLUCIJE = [28, 64, 128]
SEEDOVI = [0, 1, 2]          # 3 ponavljanja svakog eksperimenta

NAZIVI_METODA = {
    "S0": "Bez balansiranja",
    "S1": "Random Oversampling",
    "S2": "Augmentacija",
    "S3": "Random Undersampling",
    "S4": "Class Weighting",
    "S5": "Augm. + Undersampling (2000)",
}
METODE = {7: ["S0", "S1", "S2", "S3", "S4"],
          5: ["S0", "S1", "S2", "S3", "S4", "S5"]}

CILJ_PO_KLASI = 1000         # ciljni broj slika za S1, S2 i S3
CILJ_S5 = 2000               # ciljni broj slika za S5

# Parametri treniranja (isti za sve metode i rezolucije)
EPOHE = 50
STRPLJENJE = 10              # rano zaustavljanje nakon 10 epoha bez poboljšanja
BATCH = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4
