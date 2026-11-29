# Predikce úspěchu her na Steamu

Semestrální projekt z předmětu **Úvod do deep learningu** zkoumající, zda propagační obrázky hry na platformě **Steam** – úvodní header a první tři screenshoty – zpřesňují odhad její budoucí popularity oproti samotným tabulkovým metadatům známým v době vydání.

Popularita hry je definována na přirozené logaritmické škále celkového počtu recenzí:

$$y = \log\left(1 + r^{+} + r^{-}\right)$$

Nad vyčištěným souborem **63 804 her**, rozděleným chronologicky podle roku vydání (trénink do roku 2021, validace 2022, test 2023), projekt porovnává referenční modely nad metadaty (průměr, lineární regrese, gradient boosting, MLP) s multimodálními sítěmi kombinujícími metadata a sdílený obrazový encoder:
- **Model A** – vlastní 6vrstvá konvoluční síť s globálním průměrováním trénovaná od nuly,
- **Model B** – zmrazený předtrénovaný encoder **ConvNeXt-Tiny** (ImageNet-1K) s trénovanou MLP hlavou,
- **Model B (CLIP)** – cílený experiment se zmrazeným kontrastivně předtrénovaným encoderem **CLIP ViT-B/32** (OpenAI).

## Hlavní výsledky

Průměr $\pm$ výběrová směrodatná odchylka přes tři semena (`123`, `420`, `666`):

| Model | Val MAE (2022) | Test MAE (2023) | Test RMSE (2023) | Trénované parametry |
| :--- | :---: | :---: | :---: | ---: |
| Průměr | `1.783` | `1.869` | `2.208` | – |
| Lineární regrese | `1.243` | `1.272` | `1.695` | – |
| Gradient boosting | `1.189 ± 0.002` | `1.284 ± 0.001` | `1.630 ± 0.001` | – |
| MLP (metadata) | `1.179 ± 0.001` | `1.230 ± 0.005` | `1.606 ± 0.003` | 10 113 |
| Model A (vlastní CNN) | `1.155 ± 0.004` | `1.200 ± 0.012` | `1.575 ± 0.010` | 97 809 |
| Model B (ConvNeXt-Tiny) | `1.144 ± 0.006` | `1.183 ± 0.007` | `1.587 ± 0.006` | 54 209 |
| **Model B (CLIP ViT-B/32)** | **`1.065 ± 0.004`** | **`1.108 ± 0.003`** | **`1.481 ± 0.006`** | 37 825 |

## Struktura repozitáře a výstupů

```text
├── config.json                  # Hyperparametry finálních modelů, seedy a prostor pro random search
├── eda.ipynb                    # Průzkumná analýza dat (EDA) a zdůvodnění kroků čištění
├── requirements.txt             # Python závislosti
├── src/
│   ├── preprocessing/           # Stažení a čištění metadat, stahování a předzpracování obrázků, Dataset
│   ├── models/                  # Architektury: MLP, HybridModel, Model A (CNN), Model B (ConvNeXt), CLIP
│   ├── utils/                   # Výpis postupu a odhad zbývajícího času trénování
│   ├── train.py                 # Trénování modelů a random search hyperparametrů
│   ├── experiments.py           # Cílené experimenty (ablace modalit, záměna encoderu za CLIP)
│   ├── evaluate.py              # Finální evaluace na val/test množině a měření rychlosti inference
│   └── plots.py                 # Generování grafů pro technickou zprávu
├── results/                     # Výsledné tabulky a predikce (verzováno v Gitu)
│   ├── evaluation.csv           # Souhrn metrik (val/test MAE, RMSE), počtu parametrů a rychlosti inference
│   ├── experiments.csv          # Výsledky cílených experimentů 1 a 2
│   ├── search_model_a.csv       # Výsledky random searche pro model A
│   ├── search_model_b.csv       # Výsledky random searche pro model B
│   ├── metadata_models.csv      # Validační výsledky baseline modelů a MLP nad metadaty
│   ├── model_a.csv              # Validační výsledky finálního modelu A
│   ├── model_b.csv              # Validační výsledky finálního modelu B
│   └── predictions.csv          # Uložené predikce všech finálních modelů a seedů pro analýzu chyb
├── docs/                        # Technická zpráva v LaTeXu a vygenerované grafy
│   ├── main.tex                 # Hlavní soubor technické zprávy
│   ├── chapter/                 # Jednotlivé kapitoly zprávy (01_uvod.tex až 06_zaver.tex)
│   ├── references.bib           # Citovaná literatura
│   └── images/                  # Grafy ve formátu PDF (cil.pdf, krivky.pdf, chyby.pdf)
├── data/                        # Stažená metadata, obrázky a .npy pole (mimo Git)
└── runs/                        # Checkpointy (best.pt), TensorBoard záznamy a historie běhů (mimo Git)
```

## Instalace

Projekt vyžaduje **Python 3.12** a doporučuje se spouštět v izolovaném virtuálním prostředí:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Nejprve nainstalujte PyTorch odpovídající dostupné GPU dle https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Postup reprodukce výsledků

Všechny příkazy se spouštějí z kořenového adresáře repozitáře. Trénovací skripty i stahování obrázků ukládají průběžný stav a lze je po přerušení bezpečně navázat opětovným spuštěním.

### 1. Příprava dat
```bash
# Stažení pevné revize games.json z Hugging Face, čištění a časové rozdělení (data/processed/*.pkl)
python -m src.preprocessing.prepare_data

# Paralelní stažení headerů a screenshotů ze Steam CDN (data/images/<app_id>/)
python -m src.preprocessing.download_images

# Zmenšení a středový ořez na 128x128 do paměťově mapovaných polí (data/images_128/*.npy)
python -m src.preprocessing.prepare_images
```

### 2. Trénování a hledání hyperparametrů
```bash
# Baseline modely (průměr, lineární regrese, gradient boosting) + MLP nad metadaty
python src/train.py --model metadata

# Trénování modelu A a modelu B s finálními hyperparametry z config.json (3 seedy)
python src/train.py --model all

# Volitelně: spuštění random searche (8 konfigurací, seed 123) a následný trénink vítězné konfigurace
python src/train.py --model all --search
```
Průběh učení lze sledovat v TensorBoardu příkazem `tensorboard --logdir runs`.

### 3. Cílené experimenty, evaluace a grafy
```bash
# Experiment 1 (ablace modalit) a Experiment 2 (encoder CLIP ViT-B/32) -> results/experiments.csv
python src/experiments.py

# Vyhodnocení uložených checkpointů na validační i testovací množině a měření inference -> results/evaluation.csv
python src/evaluate.py

# Vygenerování grafů trénovacích křivek a rozkladu chyb -> docs/images/krivky.pdf, docs/images/chyby.pdf
python src/plots.py
```

## Reprodukovatelnost, semena a hardware

- **Náhodná semena:** Finální modely a experimenty jsou vyhodnoceny přes semena `123`, `420` a `666`; random search hyperparametrů probíhá se semenem `123` (nastaveno v `config.json`).
- **Použitý hardware:** GPU AMD Radeon RX 9070 XT (PyTorch 2.9 s ROCm 7.2, smíšená přesnost `bfloat16`), 32 GB RAM, Windows.
- **Data a licence:** Projekt využívá [Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) od Fronkon Games (revize `6c21457b9ebf0a6a7f5b91e11281d65d456ea30e`) pod licencí **CC BY 4.0**. Propagační obrázky her se stahují přímo ze serverů služby Steam a nejsou ukládány do Gitu.
