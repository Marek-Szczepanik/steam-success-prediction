"""Kontrolní pokusy, které odhalí tiché chyby v trénovací smyčce.

1. Tvary: výstup modelu musí mít stejný tvar jako cílová proměnná y.
2. Loss před trénováním: nenatrénovaný model vrací čísla blízko 0, loss má být blízko
   loss predikce 0 a výrazně nad loss konstantního průměru.
3. Přeučení na jedné dávce: po mnoha krocích na stále stejné dávce musí loss spadnout
   skoro na nulu, jinak je chyba ve smyčce (chybí backward, step apod.).

Příklad: python src/sanity_check.py --model a
"""
import argparse

import torch
from torch import nn

from train import DEVICE, MODEL_NAMES, build_model, load_data, make_loaders


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_NAMES), default="mlp")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=200, help="počet kroků přeučení na jedné dávce")
    args = parser.parse_args()

    torch.manual_seed(123)
    config, data = load_data()
    hp = config["models"]["b" if args.model == "clip" else args.model]
    model = build_model(args.model, data["X_train"].shape[1], hp["hidden_size"]).to(DEVICE)
    criterion = nn.HuberLoss()
    train_loader, _ = make_loaders(args.model, data, args.batch_size)
    *x_batch, y_batch = next(iter(train_loader))
    x_batch, y_batch = [x.to(DEVICE) for x in x_batch], y_batch.to(DEVICE)
    print(f"Model: {MODEL_NAMES[args.model][0]}, zařízení {DEVICE}")

    # 1. tvary vstupů, výstupu a cílové proměnné
    model.eval()
    with torch.no_grad():
        pred = model(*x_batch)
    print("\n1. Tvary")
    for i, x in enumerate(x_batch):
        print(f"   vstup {i + 1}: {list(x.shape)}")
    print(f"   výstup modelu: {list(pred.shape)}, y: {list(y_batch.shape)}")
    print(f"   {'OK' if pred.shape == y_batch.shape else 'CHYBA: tvary se liší'}")

    # 2. loss před trénováním proti predikci 0 a konstantnímu průměru trénovací množiny
    loss_start = criterion(pred, y_batch).item()
    loss_zero = criterion(torch.zeros_like(y_batch), y_batch).item()
    y_mean = float(data["y_train"].mean())
    loss_mean = criterion(torch.full_like(y_batch, y_mean), y_batch).item()
    print("\n2. Loss před trénováním")
    print(f"   nenatrénovaný model: {loss_start:.3f}")
    print(f"   predikce 0:          {loss_zero:.3f}")
    print(f"   konstantní průměr:   {loss_mean:.3f}")
    ok = abs(loss_start - loss_zero) < 0.5 * loss_zero and loss_start > loss_mean
    print(f"   {'OK' if ok else 'POZOR: neodpovídá nenatrénovanému modelu'}")

    # 3. přeučení na jedné dávce: stejná smyčka jako při trénování, pořád stejná dávka
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    model.train()
    print(f"\n3. Přeučení na jedné dávce ({args.batch_size} her, {args.steps} kroků)")
    loss_end = loss_start
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        loss = criterion(model(*x_batch), y_batch)
        loss.backward()
        optimizer.step()
        loss_end = loss.item()
        if step in (1, args.steps // 4, args.steps // 2, args.steps):
            print(f"   krok {step:4d}: loss {loss_end:.4f}")
    ok = loss_end < 0.05 * loss_start
    print(f"   {'OK' if ok else 'POZOR: loss neklesla skoro na nulu'}")
