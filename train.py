"""
Training and evaluation utilities for MotionSense HAR models.
Exports train_and_evaluate() and a CLI for single-configuration runs.
"""

import os
import csv
import json
import copy
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report

from dataset import get_dataloaders, set_seed, ACTIVITY_LABELS, DEFAULT_DATA_PATH, DEFAULT_LABEL_PATH
from har_models import get_model


# Published MotionSense baseline metrics at 1% labeled data
BENCHMARK_RESULTS = {
    "DCNN (published)": {"Accuracy": 0.7210, "Macro-F1": 0.6370},
    "DeepSense (published)": {"Accuracy": 0.7220, "Macro-F1": 0.6500},
    "R-GRU (published)": {"Accuracy": 0.8460, "Macro-F1": 0.8060},
    "LIMU-BERT + GRU (published)": {"Accuracy": 0.9270, "Macro-F1": 0.8990},
}


def materialize_loader(loader, device: torch.device):
    """Materialize a non-augmented DataLoader once onto `device` for fast epoch loops."""
    xs, ys = [], []
    for bx, by in loader:
        xs.append(bx)
        ys.append(by)
    return torch.cat(xs, dim=0).to(device), torch.cat(ys, dim=0).to(device)


def evaluate_tensors(model, x: torch.Tensor, y: torch.Tensor, criterion):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = criterion(logits, y).item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = y.cpu().numpy()
    acc = float(np.mean(preds == targets))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    return loss, acc, macro_f1, targets, preds


def evaluate(model, data_loader, criterion, device):
    """Run evaluation on a DataLoader and compute Loss, Accuracy, and Macro-F1."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    avg_loss = float(total_loss / len(all_targets))
    acc = float(np.mean(all_preds == all_targets))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, all_targets, all_preds


def train_and_evaluate(
    model_name: str,
    norm_mode: str = "acc_g",
    denoise_mode: str = "none",
    merge: int = 20,
    augment: bool = False,
    split_seed: int = 3431,
    train_seed: int = 3431,
    epochs: int = 500,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stop: int = 25,
    device: str = "cuda:0",
    save_weights_path: str = None,
    verbose: bool = False,
    label_rate: float = 0.01,
    balance: bool = True,
    data_path: str = DEFAULT_DATA_PATH,
    label_path: str = DEFAULT_LABEL_PATH,
    log_interval: int = 5,
):
    """
    Train and evaluate a HAR model under the fixed split protocol.
    Selects the best checkpoint by validation Macro-F1 and evaluates on test once.
    """
    dev = torch.device(device if torch.cuda.is_available() and "cuda" in str(device) else "cpu")
    if verbose:
        print(f"Using device: {dev}")

    # split_seed controls the split, train_seed controls batch shuffling
    train_loader, val_loader, test_loader = get_dataloaders(
        data_path=data_path,
        label_path=label_path,
        batch_size=batch_size,
        label_rate=label_rate,
        merge=merge,
        split_seed=split_seed,
        train_seed=train_seed,
        balance=balance,
        norm_mode=norm_mode,
        denoise_mode=denoise_mode,
        augment=augment,
        verbose=verbose,
    )
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    n_test = len(test_loader.dataset)

    # Model initialization uses train_seed, independent of split_seed
    set_seed(train_seed)
    model = get_model(model_name, input_dim=6, num_classes=len(ACTIVITY_LABELS)).to(dev)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"\nModel: {model_name.upper()}, Trainable Parameters: {num_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Without augmentation, the data can be kept on the device
    use_fast_gpu = not augment
    if use_fast_gpu:
        x_tr, y_tr = materialize_loader(train_loader, dev)
        x_va, y_va = materialize_loader(val_loader, dev)
        x_te, y_te = materialize_loader(test_loader, dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(train_seed)
    else:
        x_va, y_va = materialize_loader(val_loader, dev)
        x_te, y_te = materialize_loader(test_loader, dev)

    # Training loop
    if verbose:
        print("\nStarting training")
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    best_model_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        if use_fast_gpu:
            perm = torch.randperm(n_train, generator=gen, device=dev)
            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                bx, by = x_tr[idx], y_tr[idx]
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * bx.size(0)
        else:
            for bx, by in train_loader:
                bx, by = bx.to(dev), by.to(dev)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * bx.size(0)

        train_loss /= n_train
        val_loss, val_acc, val_f1, _, _ = evaluate_tensors(model, x_va, y_va, criterion)

        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 4),
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
            "val_f1": round(float(val_f1), 4),
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())
            if save_weights_path:
                parent_dir = os.path.dirname(save_weights_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                torch.save(best_model_state, save_weights_path)
            patience_counter = 0
            improved_flag = "*"
        else:
            patience_counter += 1
            improved_flag = " "

        if verbose and (epoch % log_interval == 0 or epoch == 1 or improved_flag == "*"):
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] {improved_flag} "
                f"Train Loss: {train_loss:.4f}  "
                f"Val Loss: {val_loss:.4f}  "
                f"Val Acc: {val_acc:.4f}  "
                f"Val Macro-F1: {val_f1:.4f}"
            )

        if early_stop > 0 and patience_counter >= early_stop:
            if verbose:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
            break

    # Final test evaluation with the best validation Macro-F1 checkpoint
    model.load_state_dict(best_model_state)
    test_loss, test_acc, test_f1, targets, preds = evaluate_tensors(model, x_te, y_te, criterion)

    report_str = classification_report(
        targets, preds, target_names=ACTIVITY_LABELS, digits=4, zero_division=0
    )
    report_dict = classification_report(
        targets, preds, target_names=ACTIVITY_LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=list(range(len(ACTIVITY_LABELS))))

    return {
        "train_seed": train_seed,
        "split_seed": split_seed,
        "parameters": num_params,
        "n_train_labeled": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_acc": float(best_val_acc),
        "best_val_f1": float(best_val_f1),
        "accuracy": float(test_acc),
        "macro_f1": float(test_f1),
        "test_loss": float(test_loss),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_str": report_str,
        "history": history,
    }


def save_experiment_results(results_dir: str, model_name: str, metrics: dict):
    """Save single-run metrics to JSON, text report, and maintain benchmark_summary.csv."""
    os.makedirs(results_dir, exist_ok=True)

    json_path = os.path.join(results_dir, f"{model_name}_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    txt_path = os.path.join(results_dir, f"{model_name}_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Model Architecture : {model_name.upper()}\n")
        f.write(f"Execution Date     : {metrics['timestamp']}\n")
        f.write(f"Preprocessing      : norm={metrics['norm_mode']}, denoise={metrics['denoise_mode']}, merge={metrics['merge']}, augment={metrics['augment']}\n")
        f.write(f"Seeds              : split={metrics['split_seed']}, train={metrics['train_seed']}\n")
        f.write(f"Parameters         : {metrics.get('parameters', 'N/A'):,}\n")
        f.write(f"Overall Accuracy   : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Macro-F1 Score     : {metrics['macro_f1']:.4f}\n")
        f.write(f"Test Loss          : {metrics['test_loss']:.4f}\n\n")
        f.write("DETAILED CLASSIFICATION REPORT\n")
        f.write(metrics["classification_report_str"] + "\n\n")
        f.write("CONFUSION MATRIX\n")
        for row in metrics["confusion_matrix"]:
            f.write(str(row) + "\n")

    csv_path = os.path.join(results_dir, "benchmark_summary.csv")
    fieldnames = ["Model", "Type", "Accuracy", "Macro_F1", "Parameters", "Timestamp"]
    rows = []
    updated = False

    if os.path.isfile(csv_path):
        with open(csv_path, mode="r", newline="", encoding="utf-8") as infile:
            reader = csv.DictReader(infile)
            for row in reader:
                if row["Model"].strip().lower() == model_name.strip().lower():
                    row["Accuracy"] = f"{metrics['accuracy']:.4f}"
                    row["Macro_F1"] = f"{metrics['macro_f1']:.4f}"
                    row["Parameters"] = str(metrics.get("parameters", "N/A"))
                    row["Timestamp"] = metrics["timestamp"]
                    updated = True
                rows.append(row)

    if not updated:
        rows.append({
            "Model": model_name.upper(),
            "Type": metrics.get("type", "Supervised (From Scratch)"),
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "Macro_F1": f"{metrics['macro_f1']:.4f}",
            "Parameters": str(metrics.get("parameters", "N/A")),
            "Timestamp": metrics["timestamp"],
        })

    with open(csv_path, mode="w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {results_dir}")
    print(f"  JSON Metrics : {json_path}")
    print(f"  Text Report  : {txt_path}")
    print(f"  Summary CSV  : {csv_path}")


def train(args):
    split_seed = args.split_seed if args.split_seed is not None else args.seed
    train_seed = args.train_seed if args.train_seed is not None else split_seed

    res = train_and_evaluate(
        model_name=args.model,
        norm_mode=args.norm_mode,
        denoise_mode=args.denoise_mode,
        merge=args.merge,
        augment=args.augment,
        split_seed=split_seed,
        train_seed=train_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stop=args.early_stop,
        device=args.device,
        save_weights_path=args.save_path,
        verbose=True,
        label_rate=args.label_rate,
        balance=args.balance,
        data_path=args.data_path,
        label_path=args.label_path,
        log_interval=args.log_interval,
    )

    print("\nTest evaluation results")
    print(f"Overall Accuracy : {res['accuracy']:.4f} ({res['accuracy']*100:.2f}%)")
    print(f"Macro-F1 Score   : {res['macro_f1']:.4f}")
    print(f"Test Loss        : {res['test_loss']:.4f}")
    print(f"Best Val Epoch   : {res['best_epoch']}/{res['epochs_run']} (Val F1: {res['best_val_f1']:.4f})")
    print("\nDetailed Classification Report:")
    print(res["classification_report_str"])
    print("Confusion Matrix:")
    print(np.array(res["confusion_matrix"]))

    print("\nBenchmark comparison (MotionSense, 1% labeled data)")
    print(f"{'Model / Method':<38}  {'Accuracy':<10}  {'Macro-F1':<10}")
    for m_name, metrics in BENCHMARK_RESULTS.items():
        print(f"{m_name:<38}  {metrics['Accuracy']:<10.4f}  {metrics['Macro-F1']:<10.4f}")
    print(f"{args.model.upper():<38}  {res['accuracy']:<10.4f}  {res['macro_f1']:<10.4f}")

    metrics_out = {
        "model": args.model.upper(),
        "type": "Supervised (From Scratch)",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "norm_mode": args.norm_mode,
        "denoise_mode": args.denoise_mode,
        "merge": args.merge,
        "augment": args.augment,
        "label_rate": args.label_rate,
        "split_seed": split_seed,
        "train_seed": train_seed,
        "parameters": res["parameters"],
        "accuracy": res["accuracy"],
        "macro_f1": res["macro_f1"],
        "test_loss": res["test_loss"],
        "best_epoch": res["best_epoch"],
        "best_val_f1": res["best_val_f1"],
        "classification_report": res["classification_report"],
        "classification_report_str": res["classification_report_str"],
        "confusion_matrix": res["confusion_matrix"],
        "training_history": res["history"],
    }
    save_experiment_results(args.results_dir, args.model, metrics_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate HAR models on MotionSense")
    parser.add_argument(
        "--model", type=str, default="gru",
        choices=["gru", "deepconvlstm", "transformer", "tcn", "cnn1d"],
        help="Model architecture to train (default: gru)",
    )
    parser.add_argument(
        "--norm_mode", type=str, default="acc_g",
        choices=["none", "acc_g", "zscore"],
        help="Feature scaling mode (default: acc_g)",
    )
    parser.add_argument(
        "--denoise_mode", type=str, default="none",
        choices=["none", "butterworth", "savgol"],
        help="Per-window signal denoising filter (default: none)",
    )
    parser.add_argument(
        "--augment", action="store_true",
        help="Enable training-only IMU jitter + amplitude scaling augmentation",
    )
    parser.add_argument(
        "--label_rate", type=float, default=0.01,
        help="Fraction of labeled training data to use (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--merge", type=int, default=20,
        help="Sub-window timesteps (20, 40, 60, 120; default: 20)",
    )
    parser.add_argument(
        "--balance", action="store_true", default=True,
        help="Use class-balanced sampling for 1%% labeled subset",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--epochs", type=int, default=500, help="Number of training epochs (default: 500)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 regularization (default: 1e-4)")
    parser.add_argument("--early_stop", type=int, default=25, help="Early stopping patience (default: 25)")
    parser.add_argument("--seed", type=int, default=3431, help="Legacy alias for split_seed (default: 3431)")
    parser.add_argument("--split_seed", type=int, default=None, help="Fixed data split seed (default: 3431)")
    parser.add_argument("--train_seed", type=int, default=None, help="Training/init seed (default: same as split_seed)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Computation device (default: cuda:0)")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--label_path", type=str, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--save_path", type=str, default="best_model.pt", help="Path to save best weights")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save experiment results")
    parser.add_argument("--log_interval", type=int, default=5, help="Epoch logging interval")

    args = parser.parse_args()
    train(args)
