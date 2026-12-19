"""Random search hyperparametrů modelů A a B.

Pro každý model vyzkouší n_trials náhodných konfigurací s jedním seedem
a nejlepší konfiguraci potom natrénuje se všemi seedy.
"""
import argparse
import time

import numpy as np
import pandas as pd

from train import DEVICE, MODEL_NAMES, RESULTS_DIR, RUNS_DIR, load_data, run, train_run
from utils.progress import Progress


def sample_hyperparams(space: dict, rng: np.random.Generator) -> dict:
    """Náhodně vybere hyperparametry z prostoru pro random search.

    Learning rate a weight decay se vybírají rovnoměrně na logaritmické škále,
    batch size a šířka skryté vrstvy ze seznamu možností.
    """
    return {
        "learning_rate": float(np.exp(rng.uniform(*np.log(space["learning_rate"])))),
        "weight_decay": float(np.exp(rng.uniform(*np.log(space["weight_decay"])))),
        "batch_size": int(rng.choice(space["batch_size"])),
        "hidden_size": int(rng.choice(space["hidden_size"])),
    }


def search(model_name: str, config: dict, data: dict, progress: Progress) -> dict:
    """Random search hyperparametrů: n_trials náhodných konfigurací, každá s jedním seedem.

    Výsledky všech konfigurací seřazené podle validační MAE uloží do results/search_<model>.csv.

    Returns:
        Hyperparametry konfigurace s nejnižší validační MAE.
    """
    name, run_name = MODEL_NAMES[model_name]
    space = config["search"]
    rng = np.random.default_rng(space["seed"])
    results_file = RESULTS_DIR / f"search_{run_name}.csv"
    RESULTS_DIR.mkdir(exist_ok=True)
    trials = []
    for trial in range(1, space["n_trials"] + 1):
        hp = sample_hyperparams(space, rng)
        result = train_run(model_name, hp, config, data, space["seed"],
                           RUNS_DIR / f"search_{run_name}_{trial:02d}", progress,
                           f"{name}, search {trial}/{space['n_trials']}")
        trials.append({"trial": trial, **hp, **result})
        # průběžné uložení po každé konfiguraci; zaokrouhlují se jen metriky, ne hyperparametry
        pd.DataFrame(trials).sort_values("MAE").round({"MAE": 4, "RMSE": 4}).to_csv(results_file, index=False)

    print(f"\nVýsledky searche ({name}), seřazené podle val MAE:")
    print(pd.read_csv(results_file).to_string(index=False))
    best = min(trials, key=lambda t: t["MAE"])
    print(f"Nejlepší: konfigurace {best['trial']}, val MAE {best['MAE']:.3f}")
    return {key: best[key] for key in ["learning_rate", "weight_decay", "batch_size", "hidden_size"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["a", "b", "all"], default="all")
    args = parser.parse_args()

    config, data = load_data()
    print("Zařízení:", DEVICE, "| počet vstupů:", data["X_train"].shape[1], "| model:", args.model)

    # "all" spustí model A a potom model B
    model_names = ["a", "b"] if args.model == "all" else [args.model]
    n_search, n_seeds = config["search"]["n_trials"], len(config["seeds"])
    progress = Progress(len(model_names) * (n_search + n_seeds))
    print(f"Plán: modely {', '.join(MODEL_NAMES[m][0] for m in model_names)} | "
          f"search {n_search} konfigurací + finál {n_seeds} seedy na model | celkem {progress.total} běhů")

    for model_name in model_names:
        # nejlepší konfigurace ze searche se rovnou natrénuje se všemi seedy
        run(model_name, config, data, progress, search(model_name, config, data, progress))
    print(f"\n[{time.strftime('%H:%M')}] hotovo, všech {progress.total} běhů dokončeno")
