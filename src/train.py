"""Trénování modelů pro predikci úspěchu her na Steamu.

Obsahuje DataLoadery, trénovací smyčku, predikci a trénování finálních modelů se všemi seedy.
Hyperparametry se načítají ze souboru config.json, random search je v search.py
a referenční modely v baselines.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from baselines import evaluate, run_baselines
from models.hybrid import HybridModel
from models.mlp import MLP
from models.model_a import CNNEncoder
from models.model_b import PretrainedEncoder
from models.model_clip import CLIPEncoder
from preprocessing.game_dataset import GameDataset
from preprocessing.prepare_data import PROCESSED_DIR, fit_features, make_features
from utils.progress import Progress, format_time

# Soubor s hyperparametry a prostorem pro random search
CONFIG_FILE = Path("config.json")
# Složka pro výsledky
RESULTS_DIR = Path("results")
# Složka pro jednotlivé běhy trénování
RUNS_DIR = Path("runs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Zobrazovaný název modelu a název jeho běhů ve složce RUNS_DIR
MODEL_NAMES = {
    "metadata": ("MLP (metadata)", "mlp_metadata"),
    "a": ("Model A", "model_a"),
    "b": ("Model B", "model_b"),
    "clip": ("Model B (CLIP)", "model_clip"),   # jen pro experiment s jiným encoderem
}
NUM_WORKERS = 6            # procesy pro paralelní načítání obrázků


def to_loader(X: pd.DataFrame, y: pd.Series, batch_size: int, shuffle: bool) -> DataLoader:
    """Převede vstupy a cílovou proměnnou na DataLoader."""
    dataset = TensorDataset(
        torch.tensor(X.to_numpy(), dtype=torch.float32),
        torch.tensor(y.to_numpy(), dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def image_loader(X: pd.DataFrame, y: pd.Series, split: str, batch_size: int, shuffle: bool) -> DataLoader:
    """DataLoader s metadaty a obrázky: dávky (metadata, obrázky, y)."""
    return DataLoader(GameDataset(X, y, split), batch_size=batch_size, shuffle=shuffle,
                      num_workers=NUM_WORKERS, persistent_workers=True)


def make_loaders(model_name: str, data: dict, batch_size: int) -> tuple[DataLoader, DataLoader]:
    """Vytvoří trénovací a validační DataLoader pro daný model."""
    if model_name == "metadata":
        return (to_loader(data["X_train"], data["y_train"], batch_size, shuffle=True),
                to_loader(data["X_val"], data["y_val"], batch_size, shuffle=False))
    return (image_loader(data["X_train"], data["y_train"], "train", batch_size, shuffle=True),
            image_loader(data["X_val"], data["y_val"], "val", batch_size, shuffle=False))


def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Vrátí predikce modelu pro všechny hry v loaderu."""
    model.eval()                    # režim vyhodnocení
    # autograd nic nezaznamenává, výpočet v bfloat16 (mixed precision)
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        pred = torch.cat([model(*[x.to(DEVICE) for x in x_batch]).float().cpu() for *x_batch, _ in loader])
    return pred.numpy()


def train_model(model: nn.Module, criterion: nn.Module, optimizer: torch.optim.Optimizer,
                train_loader: DataLoader, val_loader: DataLoader, y_val: pd.Series,
                epochs: int, patience: int, run_dir: Path) -> dict:
    """Natrénuje model a vrátí metriky nejlepší epochy na validační množině.

    Po každé epoše spočítá validační metriky a doplní průběh trénování do run_dir/history.csv
    a do záznamu pro TensorBoard ve stejné složce.
    Model s nejnižší validační MAE uloží do run_dir/best.pt.
    Pokud se validační MAE nezlepší patience epoch po sobě, trénink skončí dřív (early stopping).

    Returns:
        Metriky nejlepší epochy a číslo této epochy.
    """
    history = []
    best = {"MAE": np.inf, "best_epoch": 0}
    # záznam pro TensorBoard, starý záznam z přerušeného běhu se smaže
    for old_log in run_dir.glob("events.out.tfevents.*"):
        old_log.unlink()
    writer = SummaryWriter(run_dir)

    for epoch in range(1, epochs + 1):          # epocha: jeden průchod trénovací množinou
        start = time.time()
        model.train()                           # trénovací režim
        total_loss = 0.0
        # x_batch: vstupy modelu, tj. metadata, u hybridních modelů metadata a obrázky
        for *x_batch, y_batch in train_loader:
            x_batch, y_batch = [x.to(DEVICE) for x in x_batch], y_batch.to(DEVICE)
            optimizer.zero_grad()               # 1. vynulování starých gradientů
            with torch.autocast(DEVICE, dtype=torch.bfloat16):   # mixed precision: výpočet v 16 bitech
                pred = model(*x_batch)          # 2. dopředný průchod
            loss = criterion(pred.float(), y_batch)   # 3. loss (ve float32)
            loss.backward()                     # 4. gradienty
            optimizer.step()                    # 5. úprava vah
            total_loss += loss.item() * y_batch.size(0)
        epoch_loss = total_loss / len(train_loader.dataset)

        metrics = evaluate(y_val, predict(model, val_loader))
        epoch_time = time.time() - start        # čas epochy včetně validace
        history.append({"epoch": epoch, "train_loss": epoch_loss,
                        "val_MAE": metrics["MAE"], "val_RMSE": metrics["RMSE"],
                        "time_s": round(epoch_time, 1)})
        # průběžné uložení, aby průběh zůstal zachovaný i při přerušení
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        writer.add_scalar("train/loss", epoch_loss, epoch)
        writer.add_scalar("val/MAE", metrics["MAE"], epoch)
        writer.add_scalar("val/RMSE", metrics["RMSE"], epoch)
        writer.flush()
        improved = metrics["MAE"] < best["MAE"]
        print(f"  epocha {epoch}/{epochs}: train loss {epoch_loss:.3f}, "
              f"val MAE {metrics['MAE']:.3f}, val RMSE {metrics['RMSE']:.3f}, "
              f"{format_time(epoch_time)}{'  (nejlepší)' if improved else ''}")
        if improved:
            best = {**metrics, "best_epoch": epoch}
            torch.save(model.state_dict(), run_dir / "best.pt")
        elif epoch - best["best_epoch"] >= patience:    # early stopping: model se přestal zlepšovat
            print(f"  early stopping, nejlepší epocha {best['best_epoch']}")
            break

    writer.close()
    return best


def build_model(model_name: str, n_inputs: int, hidden_size: int) -> nn.Module:
    """Vytvoří model podle názvu z MODEL_NAMES."""
    if model_name == "metadata":
        return MLP(n_inputs, hidden_size)
    encoders = {"a": CNNEncoder, "b": PretrainedEncoder, "clip": CLIPEncoder}
    encoder = encoders[model_name]()
    return HybridModel(encoder, encoder.out_dim, n_inputs, hidden_size)


def train_run(model_name: str, hp: dict, config: dict, data: dict, seed: int, run_dir: Path,
              progress: Progress, label: str, variant: dict | None = None) -> dict:
    """Natrénuje jeden model s danými hyperparametry a seedem.

    Průběh vypisuje do konzole přes progress, label je popis běhu v záhlaví.
    variant popisuje variantu experimentu a uloží se do konfigurace běhu.

    Do run_dir uloží použitou konfiguraci (config.json), průběh trénování (history.csv),
    nejlepší model (best.pt) a výsledek běhu (result.json).
    Pokud v run_dir už je dokončený běh se stejnou konfigurací, vrátí jeho výsledek
    bez trénování (navázání po přerušení).

    Returns:
        Metriky nejlepší epochy, číslo nejlepší epochy, celkový čas trénování a počet parametrů.
    """
    run_config = {"model": model_name, "seed": seed, "epochs": config["epochs"],
                  "patience": config["patience"], **hp, **(variant or {})}
    config_file, result_file = run_dir / "config.json", run_dir / "result.json"
    progress.start(label, seed, hp)
    if result_file.exists() and json.loads(config_file.read_text()) == run_config:
        result = json.loads(result_file.read_text())
        progress.finish(result, None)
        return result
    run_dir.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(run_config, indent=2))

    torch.manual_seed(seed)
    train_loader, val_loader = make_loaders(model_name, data, hp["batch_size"])
    model = build_model(model_name, data["X_train"].shape[1], hp["hidden_size"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])

    start = time.time()
    result = train_model(model, nn.HuberLoss(), optimizer, train_loader, val_loader, data["y_val"],
                         config["epochs"], config["patience"], run_dir)
    result["train_time_s"] = round(time.time() - start, 1)
    result["params_total"] = sum(p.numel() for p in model.parameters())
    result["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result_file.write_text(json.dumps(result, indent=2, default=float))
    progress.finish(result, result["train_time_s"])
    return result


def load_data() -> tuple[dict, dict]:
    """Načte config.json a trénovací a validační množinu se zakódovanými vstupy.

    Returns:
        Konfiguraci a slovník s X_train, y_train, X_val a y_val.
    """
    config = json.loads(CONFIG_FILE.read_text())
    train = pd.read_pickle(PROCESSED_DIR / "train.pkl")
    val = pd.read_pickle(PROCESSED_DIR / "val.pkl")
    # kódování vstupů se učí jen z trénovací množiny
    params = fit_features(train)
    data = {"X_train": make_features(train, params), "y_train": train["y"],
            "X_val": make_features(val, params), "y_val": val["y"]}
    return config, data


def run(model_name: str, config: dict, data: dict, progress: Progress, hp: dict | None = None) -> None:
    """Natrénuje model se zvolenými hyperparametry pro všechny seedy
    a uloží průměr a směrodatnou odchylku metrik.

    Bez hp se použijí hyperparametry z config.json. U modelu nad metadaty vyhodnotí navíc i baseline.
    """
    name, run_name = MODEL_NAMES[model_name]
    hp = hp or config["models"][model_name]
    runs = []
    for i, seed in enumerate(config["seeds"], start=1):
        result = run_baselines(data["X_train"], data["y_train"], data["X_val"], data["y_val"], seed) \
            if model_name == "metadata" else {}
        metrics = train_run(model_name, hp, config, data, seed, RUNS_DIR / f"{run_name}_seed{seed}",
                            progress, f"{name}, finální běh {i}/{len(config['seeds'])}")
        result[name] = {"MAE": metrics["MAE"], "RMSE": metrics["RMSE"]}
        runs.append(pd.DataFrame(result).T)

    # průměr a směrodatná odchylka přes seedy pro každý model
    results = pd.concat(runs).groupby(level=0, sort=False).agg(["mean", "std"]).round(3)
    results.columns = [f"{metric} {stat}" for metric, stat in results.columns]
    print(f"\n{name}, validační množina, {len(config['seeds'])} seedy:")
    print(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    results_file = "metadata_models.csv" if model_name == "metadata" else f"{run_name}.csv"
    results.to_csv(RESULTS_DIR / results_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["metadata", "a", "b", "all"], default="metadata")
    args = parser.parse_args()

    config, data = load_data()
    print("Zařízení:", DEVICE, "| počet vstupů:", data["X_train"].shape[1], "| model:", args.model)

    # "all" spustí model A a potom model B
    model_names = ["a", "b"] if args.model == "all" else [args.model]
    progress = Progress(len(model_names) * len(config["seeds"]))
    print(f"Plán: modely {', '.join(MODEL_NAMES[m][0] for m in model_names)} | "
          f"{len(config['seeds'])} seedy na model | celkem {progress.total} běhů")

    for model_name in model_names:
        run(model_name, config, data, progress)
    print(f"\n[{time.strftime('%H:%M')}] hotovo, všech {progress.total} běhů dokončeno")
