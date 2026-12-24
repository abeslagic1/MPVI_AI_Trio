# Klasifikacija kožnih lezija: balansiranje klasa, rezolucija i objašnjivost

Projekat iz predmeta **Metode i primjene vještačke inteligencije**, Elektrotehnički fakultet Sarajevo, 2026/27.

**Tim:** Edna Bašić, Selma Kurtović, Bakir Pljakić, Amar Bešlagić

Skup DermaMNIST je izrazito neuravnotežen: 67 % slika su obični mladeži (NV), a najrjeđa klasa ima samo 1 %. Model koji sve proglasi mladežom ima tačnost od 67 %, a ne prepozna nijedan melanom. Zato ispitujemo tri pitanja:

1. Koliko pomažu različite **metode balansiranja klasa**?
2. Koliko utiče **rezolucija slike** (28, 64 i 128 px)?
3. Da li model odlučuje na osnovu **same lezije** ili okoline (LIME, SHAP, Grad-CAM)?

![Makro F1 u zavisnosti od rezolucije](figures/makro_f1_po_rezoluciji.png)

## Glavni nalazi

- **Rezolucija utiče najviše.** Od 28 do 128 px makro F1 raste kod svake metode, u prosjeku za 0,12 do 0,15.
- **Nijedna metoda balansiranja nije uvjerljivo najbolja po makro F1.** Na 128 px su S0, S2 i S4 vrlo blizu (0,739 do 0,750), unutar rasipanja između ponavljanja.
- **Random Undersampling (S3) pronalazi najviše melanoma** (odziv 0,716 na 128 px, naspram 0,642 bez balansiranja), ali uz nižu ukupnu tačnost.
- **Tačna odluka nije uvijek zasnovana na leziji.** Prema LIME-u to vrijedi za 41 % tačnih odluka (75 od 181, na 20 odabranih slika). SHAP pokazuje da lezija u prosjeku ima najveći doprinos kod svih 15 modela, ali uticaj ruba slike raste s rezolucijom.

## Podaci

[DermaMNIST](https://medmnist.com/) (MedMNIST+) je standardizovana verzija skupa HAM10000: 10 015 dermatoskopskih slika u 7 klasa, sa zvaničnom podjelom 7 007 / 1 003 / 2 005 (trening, validacija, test). Slike se **ne nalaze u repozitoriju**, jer ih biblioteka `medmnist` sama preuzme pri prvom pokretanju.

![Raspodjela klasa](figures/raspodjela_klasa.png)

## Metode

| Oznaka | Metoda | Šta radi na skupu za trening |
|---|---|---|
| S0 | Bez balansiranja | referentni model |
| S1 | Random Oversampling | kopira slike rijetkih klasa do 1 000 |
| S2 | Augmentacija | dodaje nove, izmijenjene slike do 1 000 |
| S3 | Random Undersampling | klasu NV smanjuje na 1 000 |
| S4 | Class Weighting | rjeđe klase imaju veću težinu u funkciji gubitka |
| S5 | Augmentacija + Undersampling | sve klase na 2 000 (samo u varijanti s 5 klasa) |

- **Model:** ResNet-18 s ImageNet težinama. Za 28 i 64 px početak mreže je prilagođen malim slikama.
- **Treniranje:** AdamW (stopa učenja 3·10⁻⁴), kosinusni raspored, najviše 50 epoha, rano zaustavljanje nakon 10.
- **Izbor modela:** najveći makro F1 na validacijskom skupu. Test se koristi samo za konačnu ocjenu.
- **Balansira se samo trening skup.** Validacija i test zadržavaju stvarnu raspodjelu.
- Svaka kombinacija je ponovljena **3 puta** (seed 0, 1, 2).

## Rezultati

### 7 klasa

Cijeli eksperiment (45 treniranja) je pokrenut dva puta, nezavisno. Tabela prikazuje rezultate za 128 px:

| Metoda | Makro F1, 1. pokretanje | Makro F1, 2. pokretanje | Prosjek svih 6 | Odziv MEL, prosjek svih 6 |
|---|---|---|---|---|
| S0 | 0,733 ± 0,031 | 0,748 ± 0,001 | 0,741 | 0,642 |
| S1 | 0,702 ± 0,021 | 0,704 ± 0,037 | 0,703 | 0,623 |
| S2 | 0,732 ± 0,002 | 0,747 ± 0,025 | 0,739 | 0,618 |
| S3 | 0,710 ± 0,022 | 0,684 ± 0,041 | 0,697 | **0,716** |
| S4 | **0,755 ± 0,010** | 0,745 ± 0,031 | **0,750** | 0,638 |

U prvom pokretanju je najbolji S4, a u drugom S0. Prednost metode S4 zato nije pouzdano potvrđena, dok se uticaj rezolucije i visok odziv metode S3 za melanom ponavljaju u oba pokretanja.

![Odziv po klasi](figures/odziv_po_klasi.png)

### 5 klasa

Tri najrjeđe klase (AKIEC, DF i VASC) spojene su u klasu OTHERS, pa omjer najveće i najmanje klase pada s 58,7 : 1 na 13,1 : 1. Ukupno 54 treniranja.

| Metoda (128 px) | Tačnost | Makro F1 | Odziv MEL |
|---|---|---|---|
| S0 | 0,851 | 0,736 ± 0,022 | 0,561 |
| S1 | 0,857 | 0,753 ± 0,027 | 0,567 |
| S2 | **0,858** | 0,749 ± 0,015 | 0,584 |
| S3 | 0,803 | 0,705 ± 0,034 | **0,735** |
| S4 | 0,857 | **0,761 ± 0,005** | 0,631 |
| S5 | 0,829 | 0,731 ± 0,011 | 0,659 |

Makro F1 za 5 i 7 klasa nije direktno uporediv, jer se prosjek računa preko različitog broja klasa.

### Na osnovu čega model odlučuje?

| Provjera | Uzorak | Nalaz |
|---|---|---|
| LIME | 20 odabranih slika × 15 modela | 41 % tačnih odluka zasnovano je pretežno na leziji |
| Grad-CAM | 1 631 slika × 15 modela | na 64 px je na leziji 51–71 % tačnih odluka (najviše S4); na 28 i 128 px ispod 20 %, ali je tamo mapa pregruba (4 × 4 polja) |
| SHAP po regijama | 1 635 slika × 15 modela | doprinos lezije 0,44–0,59; ruba u prosjeku 0,11 na 28 px i 0,26 na 128 px |
| Test „sakrij leziju“ | 1 631 slika × 15 modela | bez lezije ista odluka ostaje u 15–43 % slučajeva (tačne odluke, bez NV) |

![LIME i Grad-CAM za isti melanom](figures/lime_vs_gradcam.png)

![Doprinos lezije, kože i ruba prema SHAP-u](figures/shap_doprinos_regija.png)

Sve tabele su u folderu [`results/`](results).

## Struktura repozitorija

```
├── notebooks/
│   ├── 01_balansiranje_7_klasa.ipynb          analiza podataka, treniranje i poređenje metoda
│   ├── 02_balansiranje_5_klasa_others.ipynb   varijanta sa spojenim rijetkim klasama
│   ├── 03_lime_gradcam.ipynb                  LIME, test „sakrij leziju“ i Grad-CAM
│   ├── 04_shap.ipynb                          drugo pokretanje eksperimenta i SHAP analiza
│   └── arhiva/                                prvi eksperimenti s malom CNN mrežom
├── src/                                       isti postupak treniranja kao Python moduli
├── app/aplikacija.ipynb                       demo aplikacija (Gradio)
├── results/                                   tabele rezultata (CSV)
├── figures/                                   grafikoni
├── poster/                                    poster (PDF)
├── docs/                                      izvještaj (PDF)
└── requirements.txt
```

## Pokretanje

**Google Colab (preporučeno).** Otvorite notebook iz foldera `notebooks/`, uključite GPU (`Runtime → Change runtime type → T4 GPU`) i pokrenite ćelije redom. Rezultati se čuvaju na Google Drive u folder `MPVI_rezultati`. Za brzu provjeru koda postavite `BRZI_TEST = True`.

Notebook 03 treba sačuvane modele. Prvi put u ćeliji 10.2 postavite `TRENIRAJ_ZA_LIME = True`.

**Lokalno, iz terminala:**

```bash
pip install -r requirements.txt
python -m src.pokreni --rezolucije 28 --metode S0 S4 --seedovi 0 --epohe 3   # brza provjera
python -m src.pokreni                                                       # 7 klasa, 45 treniranja
python -m src.pokreni --klase 5                                             # 5 klasa, 54 treniranja
```

| Modul | Sadržaj |
|---|---|
| `src/postavke.py` | rezolucije, metode i parametri treniranja |
| `src/podaci.py` | učitavanje, spajanje klasa, normalizacija |
| `src/balansiranje.py` | metode S1–S5 |
| `src/model.py` | prilagođeni ResNet-18 |
| `src/treniranje.py` | petlja treniranja i metrike |
| `src/pokreni.py` | pokretanje svih eksperimenata |

**Aplikacija.** `app/aplikacija.ipynb` predlaže dijagnozu za učitanu dermatoskopsku sliku, prikazuje Grad-CAM mapu i upozorava kada model nije gledao leziju. Koristi modele od 64 px koje sačuva notebook 03. Istrenirani modeli nisu u repozitoriju zbog veličine.

## Ograničenja i budući rad

- LIME i SHAP analiza rađene su na po jednom modelu za svaku kombinaciju (seed 0). To su **različito istrenirani modeli**, pa njihove rezultate ne treba porediti broj po broj.
- LIME je primijenjen na 20 ciljano odabranih slika, od kojih su polovina melanomi.
- Maske lezija su automatske (Otsu prag). Pri ručnom pregledu 20 slika maska je bila dobra na 10.
- Sljedeći koraci: stručno označene maske, veći nasumični uzorak za LIME, druge arhitekture i rezolucija 224 px.

> Projekat je studentski rad i **nije medicinski alat**.

## Literatura

1. P. Tschandl, C. Rosendahl, H. Kittler, „The HAM10000 dataset“, *Scientific Data* 5, 180161, 2018.
2. J. Yang i sar., „MedMNIST v2“, *Scientific Data* 10, 41, 2023.
3. K. He i sar., „Deep Residual Learning for Image Recognition“, CVPR, 2016.
4. M. T. Ribeiro i sar., „Why Should I Trust You?“, KDD, 2016.
5. R. R. Selvaraju i sar., „Grad-CAM“, ICCV, 2017.
6. S. M. Lundberg, S.-I. Lee, „A Unified Approach to Interpreting Model Predictions“, NeurIPS, 2017.

Slike u notebookovima i na grafikonima potiču iz skupa DermaMNIST / HAM10000 (licenca [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
