"""Treniranje s ranim zaustavljanjem i računanje metrika."""
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .podaci import normalizuj
from .postavke import EPOHE, LR, STRPLJENJE, WEIGHT_DECAY

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"          # mješovita preciznost samo na GPU-u


def postavi_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predvidi(model, loader):
    """Vraća (stvarne klase, predviđene klase)."""
    model.eval()
    sve_pred, sve_y = [], []
    for x, y in loader:
        x = normalizuj(x.to(DEVICE, non_blocking=True))
        with torch.autocast(device_type=DEVICE.type, enabled=AMP):
            izlaz = model(x)
        sve_pred.append(izlaz.argmax(1).cpu())
        sve_y.append(y)
    return torch.cat(sve_y).numpy(), torch.cat(sve_pred).numpy()


def izracunaj_metrike(y, pred, oznake):
    """Tačnost, makro preciznost/odziv/F1 i odziv za svaku klasu."""
    odziv = recall_score(y, pred, average=None, labels=range(len(oznake)), zero_division=0)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1": f1_score(y, pred, average="macro", zero_division=0),
        **{f"recall_{o}": r for o, r in zip(oznake, odziv)},
    }


def treniraj(model, train_loader, val_loader, tezine=None, epohe=EPOHE):
    """Trenira model i vraća onaj s najboljim makro F1 na VALIDACIJSKOM skupu."""
    kriterij = nn.CrossEntropyLoss(weight=None if tezine is None else tezine.to(DEVICE))
    optimizator = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    raspored = torch.optim.lr_scheduler.CosineAnnealingLR(optimizator, T_max=epohe)
    skaler = torch.amp.GradScaler("cuda", enabled=AMP)

    historija = {"train_loss": [], "val_f1": []}
    najbolji_f1, najbolje_tezine, bez_poboljsanja = -1.0, None, 0
    for _ in range(epohe):
        model.train()
        ukupni_gubitak = 0.0
        for x, y in train_loader:
            x, y = normalizuj(x.to(DEVICE, non_blocking=True)), y.to(DEVICE)
            optimizator.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=AMP):
                gubitak = kriterij(model(x), y)
            skaler.scale(gubitak).backward()
            skaler.step(optimizator)
            skaler.update()
            ukupni_gubitak += gubitak.item() * len(y)
        raspored.step()

        y_val, pred_val = predvidi(model, val_loader)
        val_f1 = f1_score(y_val, pred_val, average="macro", zero_division=0)
        historija["train_loss"].append(ukupni_gubitak / len(train_loader.dataset))
        historija["val_f1"].append(float(val_f1))

        if val_f1 > najbolji_f1:
            najbolji_f1, bez_poboljsanja = val_f1, 0
            najbolje_tezine = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bez_poboljsanja += 1
            if bez_poboljsanja >= STRPLJENJE:
                break

    model.load_state_dict(najbolje_tezine)
    return model, historija
