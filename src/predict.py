"""Inference: odhad popularity jedné hry natrénovaným modelem.

Načte nejlepší checkpoint finálního běhu (runs/<běh>_seed<seed>/best.pt), připraví vstupy
jedné hry stejně jako při trénování a vypíše odhad y a odpovídající počet recenzí.

Příklad: python src/predict.py --model b --app-id 730
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from evaluate import FINAL_RUNS
from preprocessing.prepare_data import PROCESSED_DIR, fit_features, make_features
from preprocessing.prepare_images import load_images
from train import DEVICE, MODEL_NAMES, RUNS_DIR, build_model


def predict_game(model: nn.Module, meta: torch.Tensor, images: torch.Tensor | None = None) -> float:
    """Vrátí odhad y pro jednu hru.

    Args:
        model: Natrénovaný model.
        meta: Vektor metadat jedné hry [n_inputs].
        images: Obrázky jedné hry [4, 3, 128, 128] s hodnotami 0-1, u MLP None.
    """
    inputs = [meta.unsqueeze(0)]                    # dávka o jedné hře: [1, n_inputs]
    if images is not None:
        inputs.append(images.unsqueeze(0))          # [1, 4, 3, 128, 128]
    model.eval()                                    # režim vyhodnocení
    with torch.no_grad():                           # bez počítání gradientů
        return model(*[x.to(DEVICE) for x in inputs]).item()


def review_count(y: float) -> str:
    """Převede y = log(1 + počet recenzí) zpět na počet recenzí, formátovaný s mezerami po tisících."""
    return f"{np.expm1(y):,.0f}".replace(",", " ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(FINAL_RUNS), default="b")
    parser.add_argument("--app-id", required=True, help="Steam app_id hry")
    parser.add_argument("--seed", type=int, default=123, help="seed finálního běhu")
    args = parser.parse_args()

    # hra se hledá ve všech množinách, app_id je v indexu jako text
    # kódování vstupů se učí jen z trénovací množiny
    splits = {name: pd.read_pickle(PROCESSED_DIR / f"{name}.pkl") for name in ["train", "val", "test"]}
    found = [(name, df) for name, df in splits.items() if args.app_id in df.index]
    if not found:
        raise SystemExit(f"Hra s app_id {args.app_id} není ve vyčištěných datech.")
    split, df = found[0]
    game = df.loc[[args.app_id]]
    params = fit_features(splits["train"])
    meta = torch.tensor(make_features(game, params).to_numpy()[0], dtype=torch.float32)
    images = None
    if args.model != "mlp":
        images = torch.from_numpy(load_images(args.app_id)).float() / 255   # hodnoty 0-1

    # model se stejnou architekturou jako při trénování a jeho nejlepší váhy
    run_dir = RUNS_DIR / f"{FINAL_RUNS[args.model]}_seed{args.seed}"
    hp = json.loads((run_dir / "config.json").read_text())
    model = build_model(args.model, len(meta), hp["hidden_size"]).to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))

    y_hat = predict_game(model, meta, images)
    y = float(game["y"].iloc[0])
    print(f"{game['name'].iloc[0]} (app_id {args.app_id}, množina {split})")
    print(f"Model: {MODEL_NAMES[args.model][0]}, seed {args.seed}")
    print(f"Odhad:      y = {y_hat:.3f}, tedy přibližně {review_count(y_hat)} recenzí")
    print(f"Skutečnost: y = {y:.3f}, tedy {review_count(y)} recenzí")
