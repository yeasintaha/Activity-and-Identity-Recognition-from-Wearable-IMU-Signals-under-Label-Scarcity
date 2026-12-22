"""
Reproduces the four MotionSense 1%-label baselines (DCNN, DeepSense, R-GRU, LIMU-BERT + GRU)
across five training seeds (split_seed=3431, merge=20).
Saves outputs to results/step0_references/.
"""

import os
import sys
import csv
import json
import copy
import random
from datetime import datetime

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix, classification_report

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LIMU_DIR = os.path.join(PROJECT_ROOT, "LIMU-BERT-Public")
if LIMU_DIR not in sys.path:
    sys.path.insert(0, LIMU_DIR)

from config import load_model_config
from models import (
    LIMUBertModel4Pretrain,
    BenchmarkDCNN,
    BenchmarkDeepSense,
    ClassifierGRU,
)
from utils import (
    IMUDataset,
    FFTDataset,
    Preprocess4Normalization,
    prepare_classifier_dataset,
)

ACTIVITY_LABELS = [
    "downstairs",
    "upstairs",
    "sitting",
    "standing",
    "walking",
    "jogging",
]

SPLIT_SEED = 3431
TRAIN_SEEDS = [3431, 1, 2, 3, 4]

# Reference Table 2 values on MotionSense (1% labeled data)
PAPER_TABLE2 = {
    "dcnn": {"name": "DCNN", "acc": 0.721, "f1": 0.637},
    "deepsense": {"name": "DeepSense", "acc": 0.722, "f1": 0.650},
    "r_gru": {"name": "R-GRU", "acc": 0.846, "f1": 0.806},
    "limu_bert_gru": {"name": "LIMU-BERT + GRU", "acc": 0.927, "f1": 0.899},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def materialize_dataset(ds, device: torch.device):
    """Run Dataset/Pipeline once and place full tensors on `device`."""
    loader = DataLoader(ds, batch_size=512, shuffle=False)
    xs, ys = [], []
    for bx, by in loader:
        xs.append(bx)
        ys.append(by)
    return torch.cat(xs, dim=0).to(device), torch.cat(ys, dim=0).to(device)


def evaluate_tensors(model, x: torch.Tensor, y: torch.Tensor, criterion):
    model.eval()
    with torch.no_grad():
        logits = model(x, False)
        loss = criterion(logits, y).item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = y.cpu().numpy()
    acc = float(np.mean(preds == targets))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    return loss, acc, macro_f1, targets, preds


def train_single_seed(
    model_builder,
    x_tr, y_tr,
    x_va, y_va,
    x_te, y_te,
    train_seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    device: torch.device,
):
    set_seed(train_seed)
    model = model_builder().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_train = x_tr.size(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(train_seed)

    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            bx, by = x_tr[idx], y_tr[idx]
            optimizer.zero_grad()
            logits = model(bx, True)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        _, val_acc, val_f1, _, _ = evaluate_tensors(model, x_va, y_va, criterion)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if patience > 0 and no_improve >= patience:
            break

    # Test evaluation with the best validation Macro-F1 checkpoint
    model.load_state_dict(best_state)
    test_loss, test_acc, test_f1, targets, preds = evaluate_tensors(model, x_te, y_te, criterion)
    cm = confusion_matrix(targets, preds, labels=list(range(len(ACTIVITY_LABELS))))
    report = classification_report(
        targets, preds, target_names=ACTIVITY_LABELS, output_dict=True, zero_division=0
    )

    return {
        "train_seed": train_seed,
        "parameters": n_params,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_acc": float(best_val_acc),
        "best_val_f1": float(best_val_f1),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "test_f1": float(test_f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def extract_limu_embeddings(data, labels, bert_cfg_path, pretrain_ckpt, device):
    bert_cfg = load_model_config("pretrain_base", "base", "v1", path_bert=bert_cfg_path)
    bert_model = LIMUBertModel4Pretrain(bert_cfg, output_embed=True).to(device)
    bert_model.load_state_dict(torch.load(pretrain_ckpt, map_location=device))
    bert_model.eval()
    bert_params = sum(p.numel() for p in bert_model.parameters())

    pipeline = [Preprocess4Normalization(bert_cfg.feature_num)]
    ds = IMUDataset(data, labels, pipeline=pipeline)
    loader = DataLoader(ds, shuffle=False, batch_size=128)

    embeds = []
    with torch.no_grad():
        for bx, _ in loader:
            embeds.append(bert_model(bx.to(device)).cpu().numpy())
    embeds = np.concatenate(embeds, axis=0).astype(np.float32)
    return embeds, bert_params


def main():
    parser = argparse.ArgumentParser(description="Reproduce reference baselines on MotionSense (1% labels)")
    parser.add_argument(
        "--only", nargs="+", default=None, choices=list(PAPER_TABLE2.keys()),
        help="Optional subset of models to re-run and merge into existing results"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running reference baselines on device={device}, split_seed={SPLIT_SEED}, train_seeds={TRAIN_SEEDS}", flush=True)
    if args.only:
        print(f"Running subset: {args.only}", flush=True)

    data_path = os.path.join(LIMU_DIR, "dataset", "motion", "data_20_120.npy")
    label_path = os.path.join(LIMU_DIR, "dataset", "motion", "label_20_120.npy")
    pretrain_ckpt = os.path.join(LIMU_DIR, "saved", "pretrain_base_motion_20_120", "motion.pt")
    bert_cfg_path = os.path.join(LIMU_DIR, "config", "limu_bert.json")
    classifier_cfg_path = os.path.join(LIMU_DIR, "config", "classifier.json")

    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)

    print("\nExtracting frozen LIMU-BERT embeddings", flush=True)
    embeds, bert_params = extract_limu_embeddings(data, labels, bert_cfg_path, pretrain_ckpt, device)
    print(f"Embeddings shape: {embeds.shape}, frozen backbone params: {bert_params:,}", flush=True)

    print("\nPreparing fixed 80/10/10 splits (1% balanced labels, merge=20, seed=3431)", flush=True)
    d_tr_raw, l_tr, d_va_raw, l_va, d_te_raw, l_te = prepare_classifier_dataset(
        data, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    d_tr_emb, l_tr_e, d_va_emb, l_va_e, d_te_emb, l_te_e = prepare_classifier_dataset(
        embeds, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    assert np.array_equal(l_tr, l_tr_e) and np.array_equal(l_va, l_va_e) and np.array_equal(l_te, l_te_e)
    print(f"Confirmed identical labels across raw & embedding splits: train={len(l_tr)}, val={len(l_va)}, test={len(l_te)}", flush=True)

    dcnn_cfg = load_model_config("classifier", "dcnn", "v1", path_classifier=classifier_cfg_path)
    ds_cfg = load_model_config("classifier", "deepsense", "v1", path_classifier=classifier_cfg_path)
    gru_cfg = load_model_config("classifier", "gru", "v2", path_classifier=classifier_cfg_path)

    norm_pipe = [Preprocess4Normalization(6)]

    # Pre-materialize Datasets/Pipelines onto GPU once
    x_tr_raw, y_tr_t = materialize_dataset(IMUDataset(d_tr_raw, l_tr, pipeline=norm_pipe), device)
    x_va_raw, y_va_t = materialize_dataset(IMUDataset(d_va_raw, l_va, pipeline=norm_pipe), device)
    x_te_raw, y_te_t = materialize_dataset(IMUDataset(d_te_raw, l_te, pipeline=norm_pipe), device)

    x_tr_fft, _ = materialize_dataset(FFTDataset(d_tr_raw, l_tr, pipeline=norm_pipe), device)
    x_va_fft, _ = materialize_dataset(FFTDataset(d_va_raw, l_va, pipeline=norm_pipe), device)
    x_te_fft, _ = materialize_dataset(FFTDataset(d_te_raw, l_te, pipeline=norm_pipe), device)

    x_tr_emb, _ = materialize_dataset(IMUDataset(d_tr_emb, l_tr_e, pipeline=[]), device)
    x_va_emb, _ = materialize_dataset(IMUDataset(d_va_emb, l_va_e, pipeline=[]), device)
    x_te_emb, _ = materialize_dataset(IMUDataset(d_te_emb, l_te_e, pipeline=[]), device)

    specs = [
        {
            "key": "dcnn",
            "builder": lambda: BenchmarkDCNN(dcnn_cfg, input=6, output=len(ACTIVITY_LABELS)),
            "data": (x_tr_raw, y_tr_t, x_va_raw, y_va_t, x_te_raw, y_te_t),
            "epochs": 500,
            "batch_size": 64,
            "lr": 1e-3,
            "patience": 25,
            "backbone_params": 0,
        },
        {
            "key": "deepsense",
            "builder": lambda: BenchmarkDeepSense(ds_cfg, input=6, output=len(ACTIVITY_LABELS)),
            "data": (x_tr_fft, y_tr_t, x_va_fft, y_va_t, x_te_fft, y_te_t),
            "epochs": 500,
            "batch_size": 64,
            "lr": 1e-3,
            "patience": 25,
            "backbone_params": 0,
        },
        {
            "key": "r_gru",
            "builder": lambda: ClassifierGRU(gru_cfg, input=6, output=len(ACTIVITY_LABELS)),
            "data": (x_tr_raw, y_tr_t, x_va_raw, y_va_t, x_te_raw, y_te_t),
            "epochs": 500,
            "batch_size": 64,
            "lr": 1e-3,
            "patience": 25,
            "backbone_params": 0,
        },
        {
            "key": "limu_bert_gru",
            "builder": lambda: ClassifierGRU(gru_cfg, input=72, output=len(ACTIVITY_LABELS)),
            "data": (x_tr_emb, y_tr_t, x_va_emb, y_va_t, x_te_emb, y_te_t),
            "epochs": 500,
            "batch_size": 64,
            "lr": 1e-3,
            "patience": 25,
            "backbone_params": bert_params,
        },
    ]

    results_dir = os.path.join(PROJECT_ROOT, "results", "step0_references")
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, "paper_baselines_detailed.json")

    if args.only and os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            detailed = json.load(f)
        detailed["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    else:
        detailed = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "split_seed": SPLIT_SEED,
            "train_seeds": TRAIN_SEEDS,
            "merge": 20,
            "label_rate": 0.01,
            "n_train_labeled": int(len(l_tr)),
            "n_val": int(len(l_va)),
            "n_test": int(len(l_te)),
            "frozen_backbone_params": bert_params,
            "models": {},
        }

    run_specs = [s for s in specs if (args.only is None or s["key"] in args.only)]

    for spec in run_specs:
        key = spec["key"]
        paper = PAPER_TABLE2[key]
        x_tr, y_tr, x_va, y_va, x_te, y_te = spec["data"]
        print(f"\nRunning {paper['name']} ({len(TRAIN_SEEDS)} seeds, epochs={spec['epochs']})", flush=True)
        seed_runs = []
        for s in TRAIN_SEEDS:
            res = train_single_seed(
                model_builder=spec["builder"],
                x_tr=x_tr, y_tr=y_tr,
                x_va=x_va, y_va=y_va,
                x_te=x_te, y_te=y_te,
                train_seed=s,
                epochs=spec["epochs"],
                batch_size=spec["batch_size"],
                lr=spec["lr"],
                patience=spec["patience"],
                device=device,
            )
            seed_runs.append(res)
            print(
                f"  seed={s:<4d}  best_ep={res['best_epoch']:3d}/{res['epochs_run']:3d}  "
                f"val_f1={res['best_val_f1']:.4f}  test_acc={res['test_acc']:.4f}  test_f1={res['test_f1']:.4f}",
                flush=True,
            )

        accs = np.array([r["test_acc"] for r in seed_runs])
        f1s = np.array([r["test_f1"] for r in seed_runs])
        cms = np.array([r["confusion_matrix"] for r in seed_runs], dtype=np.float64)
        mean_cm = np.mean(cms, axis=0)
        best_idx = int(np.argmax([r["best_val_f1"] for r in seed_runs]))
        head_params = seed_runs[0]["parameters"]

        detailed["models"][key] = {
            "name": paper["name"],
            "paper_acc": paper["acc"],
            "paper_f1": paper["f1"],
            "head_parameters": head_params,
            "backbone_parameters": spec["backbone_params"],
            "repro_acc_mean": float(accs.mean()),
            "repro_acc_std": float(accs.std(ddof=1)),
            "repro_f1_mean": float(f1s.mean()),
            "repro_f1_std": float(f1s.std(ddof=1)),
            "mean_confusion_matrix": mean_cm.tolist(),
            "best_val_seed_confusion_matrix": seed_runs[best_idx]["confusion_matrix"],
            "best_val_seed": seed_runs[best_idx]["train_seed"],
            "runs": seed_runs,
        }

        print(
            f"  mean +/- std: Acc={accs.mean():.4f} +/- {accs.std(ddof=1):.4f}, "
            f"F1={f1s.mean():.4f} +/- {f1s.std(ddof=1):.4f} "
            f"(Paper: Acc={paper['acc']:.3f}, F1={paper['f1']:.3f})",
            flush=True,
        )

    # Rebuild summary rows in canonical order
    summary_rows = []
    for key in ["dcnn", "deepsense", "r_gru", "limu_bert_gru"]:
        if key in detailed["models"]:
            m = detailed["models"][key]
            summary_rows.append({
                "Model": m["name"],
                "Paper_Acc": f"{m['paper_acc']:.4f}",
                "Paper_F1": f"{m['paper_f1']:.4f}",
                "Repro_Acc_Mean": f"{m['repro_acc_mean']:.4f}",
                "Repro_Acc_Std": f"{m['repro_acc_std']:.4f}",
                "Repro_F1_Mean": f"{m['repro_f1_mean']:.4f}",
                "Repro_F1_Std": f"{m['repro_f1_std']:.4f}",
                "Parameters": m["head_parameters"],
                "Seeds": str(TRAIN_SEEDS),
            })

    csv_path = os.path.join(results_dir, "paper_baselines_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Model", "Paper_Acc", "Paper_F1",
                "Repro_Acc_Mean", "Repro_Acc_Std",
                "Repro_F1_Mean", "Repro_F1_Std",
                "Parameters", "Seeds",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    txt_path = os.path.join(results_dir, "paper_baselines_report.txt")
    lines = [
        "Reproduced Reference Baselines (MotionSense, 1% labeled, merge=20, split_seed=3431)",
        f"Timestamp: {detailed['timestamp']}, train_seeds={TRAIN_SEEDS}",
        f"Split sizes: train={len(l_tr)}, val={len(l_va)}, test={len(l_te)}",
        "Selection rule: best validation Macro-F1; test evaluated once.",
        "",
        f"{'Model':<24}  {'Paper Acc':>9}  {'Paper F1':>8}  {'Repro Acc (mean+/-std)':>22}  {'Repro F1 (mean+/-std)':>21}",
    ]
    for row in summary_rows:
        ra = f"{row['Repro_Acc_Mean']} +/- {row['Repro_Acc_Std']}"
        rf = f"{row['Repro_F1_Mean']} +/- {row['Repro_F1_Std']}"
        lines.append(
            f"{row['Model']:<24}  {row['Paper_Acc']:>9}  {row['Paper_F1']:>8}  {ra:>22}  {rf:>21}"
        )
    report_str = "\n".join(lines) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_str)

    print("\n" + report_str, flush=True)
    print(f"Saved baseline outputs to: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
