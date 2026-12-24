"""Pokretanje eksperimenata iz terminala.

Primjeri (iz glavnog foldera repozitorija):
    python -m src.pokreni                                  # svih 45 eksperimenata, 7 klasa
    python -m src.pokreni --klase 5                        # 54 eksperimenta, 5 klasa
    python -m src.pokreni --rezolucije 28 --metode S0 S4 --seedovi 0 --epohe 3
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from .balansiranje import primijeni_metodu
from .model import napravi_model
from .podaci import OZNAKE, napravi_loader, u_tenzor, ucitaj_podatke
from .postavke import EPOHE, METODE, REZOLUCIJE, SEEDOVI
from .treniranje import DEVICE, izracunaj_metrike, postavi_seed, predvidi, treniraj


def procitaj_argumente():
    p = argparse.ArgumentParser(description="Balansiranje klasa na skupu DermaMNIST")
    p.add_argument("--klase", type=int, choices=[7, 5], default=7,
                   help="7 = originalne klase, 5 = tri najrjeđe spojene u OTHERS")
    p.add_argument("--rezolucije", type=int, nargs="+", choices=REZOLUCIJE, default=REZOLUCIJE)
    p.add_argument("--metode", nargs="+", default=None, help="npr. S0 S4 (inače sve)")
    p.add_argument("--seedovi", type=int, nargs="+", default=SEEDOVI)
    p.add_argument("--epohe", type=int, default=EPOHE)
    p.add_argument("--izlaz", default="rezultati")
    args = p.parse_args()
    args.metode = args.metode or METODE[args.klase]
    nepoznate = set(args.metode) - set(METODE[args.klase])
    if nepoznate:
        p.error(f"metode {sorted(nepoznate)} nisu dostupne za {args.klase} klasa")
    return args


def main():
    args = procitaj_argumente()
    oznake = OZNAKE[args.klase]
    izlaz = os.path.join(args.izlaz, f"{args.klase}_klasa")
    csv = os.path.join(izlaz, "rezultati.csv")
    for folder in ["detalji", "modeli"]:
        os.makedirs(os.path.join(izlaz, folder), exist_ok=True)

    # Završeni eksperimenti se preskaču, pa se prekinuto pokretanje može nastaviti
    zavrseni = set()
    if os.path.exists(csv):
        zavrseni = set(pd.read_csv(csv)[["rezolucija", "metoda", "seed"]]
                       .itertuples(index=False, name=None))

    for rez in args.rezolucije:
        podaci = ucitaj_podatke(rez, args.klase)
        x_tr, y_tr = u_tenzor(podaci["train"][0]), podaci["train"][1]
        val_loader = napravi_loader(u_tenzor(podaci["val"][0]), podaci["val"][1], mijesaj=False)
        test_loader = napravi_loader(u_tenzor(podaci["test"][0]), podaci["test"][1], mijesaj=False)

        for metoda in args.metode:
            for seed in args.seedovi:
                if (rez, metoda, seed) in zavrseni:
                    print(f"{rez}px {metoda} seed {seed}: već urađeno, preskačem")
                    continue
                postavi_seed(seed)
                start = time.time()

                # 1) balansiranje SAMO skupa za treniranje
                x_b, y_b, tezine = primijeni_metodu(metoda, x_tr, y_tr, seed,
                                                    args.klase, oznake.index("NV"))
                # 2) treniranje, uz izbor modela na validacijskom skupu
                model = napravi_model(rez, args.klase).to(DEVICE)
                model, historija = treniraj(model, napravi_loader(x_b, y_b, mijesaj=True),
                                            val_loader, tezine, args.epohe)
                # 3) jednokratno testiranje najboljeg modela
                y, pred = predvidi(model, test_loader)
                metrike = izracunaj_metrike(y, pred, oznake)

                # 4) čuvanje rezultata
                naziv = f"{rez}_{metoda}_{seed}"
                if seed == 0:                       # težine trebaju za LIME, SHAP i aplikaciju
                    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                               os.path.join(izlaz, "modeli", f"{naziv}.pt"))
                matrica = confusion_matrix(y, pred, labels=range(args.klase)).tolist()
                with open(os.path.join(izlaz, "detalji", f"{naziv}.json"), "w") as f:
                    json.dump({"historija": historija, "matrica": matrica}, f)
                red = {"rezolucija": rez, "metoda": metoda, "seed": seed,
                       "epohe": len(historija["val_f1"]),
                       "trajanje_min": (time.time() - start) / 60, **metrike}
                pd.DataFrame([red]).to_csv(csv, mode="a", index=False,
                                           header=not os.path.exists(csv))
                print(f"{rez}px {metoda} seed {seed}: makro F1 = {metrike['f1']:.3f}, "
                      f"odziv MEL = {metrike['recall_MEL']:.3f}")


if __name__ == "__main__":
    main()
