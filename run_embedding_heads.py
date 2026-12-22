"""
Evaluates frozen 72-dim LIMU-BERT embeddings with six downstream classifier heads
on MotionSense (1% labeled data, merge=20, split_seed=3431, 5 training seeds).
Saves outputs to results/partC_embedding_heads/.
"""

import os
import sys
import csv
import json
import copy
import random
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LIMU_DIR = os.path.join(PROJECT_ROOT, "LIMU-BERT-Public")
if LIMU_DIR not in sys.path:
    sys.path.insert(0, LIMU_DIR)

from config import load_model_config
from models import LIMUBertModel4Pretrain, ClassifierGRU
from utils import IMUDataset, Preprocess4Normalization, prepare_classifier_dataset
from har_models import get_model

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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def evaluate_tensors(model, x: torch.Tensor, y: torch.Tensor, criterion, is_author_model: bool = False):
    model.eval()
    with torch.no_grad():
        logits = model(x, False) if is_author_model else model(x)
        loss = criterion(logits, y).item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = y.cpu().numpy()
    acc = float(np.mean(preds == targets))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    return loss, acc, macro_f1, targets, preds


def train_head_seed(
    model_builder,
    is_author_model: bool,
    x_tr, y_tr,
    x_va, y_va,
    x_te, y_te,
    train_seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    device: torch.device,
):
    set_seed(train_seed)
    model = model_builder().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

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
            logits = model(bx, True) if is_author_model else model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        _, val_acc, val_f1, _, _ = evaluate_tensors(model, x_va, y_va, criterion, is_author_model)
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
    test_loss, test_acc, test_f1, targets, preds = evaluate_tensors(
        model, x_te, y_te, criterion, is_author_model
    )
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


def load_partB_raw_reference():
    """Load Part B raw-IMU default results (if available) for head-by-head deltas."""
    path = os.path.join(PROJECT_ROOT, "results", "partB_benchmarks", "partB_detailed.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for entry in data.get("runs", []):
        if entry.get("pipeline") == "default":
            out[entry["model"]] = {
                "acc_mean": entry["test_acc_mean"],
                "acc_std": entry["test_acc_std"],
                "f1_mean": entry["test_f1_mean"],
                "f1_std": entry["test_f1_std"],
            }
    return out


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Frozen LIMU-BERT embeddings with downstream heads: device={device}", flush=True)
    print(f"split_seed={SPLIT_SEED}, train_seeds={TRAIN_SEEDS}", flush=True)

    data_path = os.path.join(LIMU_DIR, "dataset", "motion", "data_20_120.npy")
    label_path = os.path.join(LIMU_DIR, "dataset", "motion", "label_20_120.npy")
    pretrain_ckpt = os.path.join(LIMU_DIR, "saved", "pretrain_base_motion_20_120", "motion.pt")
    bert_cfg_path = os.path.join(LIMU_DIR, "config", "limu_bert.json")
    classifier_cfg_path = os.path.join(LIMU_DIR, "config", "classifier.json")

    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)

    embeds, bert_params = extract_limu_embeddings(data, labels, bert_cfg_path, pretrain_ckpt, device)
    print(f"Extracted embeddings: {embeds.shape}, frozen backbone params: {bert_params:,}", flush=True)

    d_tr, l_tr, d_va, l_va, d_te, l_te = prepare_classifier_dataset(
        embeds, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    print(f"Split sizes: train(1%)={len(l_tr)}, val={len(l_va)}, test={len(l_te)}", flush=True)

    x_tr = torch.tensor(d_tr, dtype=torch.float32, device=device)
    y_tr = torch.tensor(l_tr, dtype=torch.long, device=device)
    x_va = torch.tensor(d_va, dtype=torch.float32, device=device)
    y_va = torch.tensor(l_va, dtype=torch.long, device=device)
    x_te = torch.tensor(d_te, dtype=torch.float32, device=device)
    y_te = torch.tensor(l_te, dtype=torch.long, device=device)

    gru_cfg = load_model_config("classifier", "gru", "v2", path_classifier=classifier_cfg_path)

    head_specs = [
        {
            "key": "author_gru",
            "label": "ClassifierGRU",
            "raw_key": None,
            "is_author": True,
            "builder": lambda: ClassifierGRU(gru_cfg, input=72, output=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 0.0,
        },
        {
            "key": "baseline_gru",
            "label": "BaselineGRU",
            "raw_key": "gru",
            "is_author": False,
            "builder": lambda: get_model("gru", input_dim=72, num_classes=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 1e-4,
        },
        {
            "key": "deepconvlstm",
            "label": "DeepConvLSTM",
            "raw_key": "deepconvlstm",
            "is_author": False,
            "builder": lambda: get_model("deepconvlstm", input_dim=72, num_classes=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 1e-4,
        },
        {
            "key": "transformer",
            "label": "HARTransformer",
            "raw_key": "transformer",
            "is_author": False,
            "builder": lambda: get_model("transformer", input_dim=72, num_classes=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 1e-4,
        },
        {
            "key": "tcn",
            "label": "TCN",
            "raw_key": "tcn",
            "is_author": False,
            "builder": lambda: get_model("tcn", input_dim=72, num_classes=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 1e-4,
        },
        {
            "key": "cnn1d",
            "label": "MultiScale1DCNN",
            "raw_key": "cnn1d",
            "is_author": False,
            "builder": lambda: get_model("cnn1d", input_dim=72, num_classes=len(ACTIVITY_LABELS)),
            "epochs": 500,
            "patience": 25,
            "weight_decay": 1e-4,
        },
    ]

    raw_ref = load_partB_raw_reference()
    results_dir = os.path.join(PROJECT_ROOT, "results", "partC_embedding_heads")
    os.makedirs(results_dir, exist_ok=True)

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
        "heads": {},
    }

    summary_rows = []
    for spec in head_specs:
        print(f"\nLIMU-BERT (frozen) + {spec['label']}", flush=True)
        seed_runs = []
        for s in TRAIN_SEEDS:
            res = train_head_seed(
                model_builder=spec["builder"],
                is_author_model=spec["is_author"],
                x_tr=x_tr, y_tr=y_tr,
                x_va=x_va, y_va=y_va,
                x_te=x_te, y_te=y_te,
                train_seed=s,
                epochs=spec["epochs"],
                batch_size=64,
                lr=1e-3,
                weight_decay=spec["weight_decay"],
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
        best_idx = int(np.argmax([r["best_val_f1"] for r in seed_runs]))
        head_params = seed_runs[0]["parameters"]

        raw_info = raw_ref.get(spec["raw_key"]) if spec["raw_key"] else None
        delta_acc = float(accs.mean() - raw_info["acc_mean"]) if raw_info else None
        delta_f1 = float(f1s.mean() - raw_info["f1_mean"]) if raw_info else None

        detailed["heads"][spec["key"]] = {
            "label": spec["label"],
            "raw_key": spec["raw_key"],
            "head_parameters": head_params,
            "emb_acc_mean": float(accs.mean()),
            "emb_acc_std": float(accs.std(ddof=1)),
            "emb_f1_mean": float(f1s.mean()),
            "emb_f1_std": float(f1s.std(ddof=1)),
            "raw_acc_mean": raw_info["acc_mean"] if raw_info else None,
            "raw_acc_std": raw_info["acc_std"] if raw_info else None,
            "raw_f1_mean": raw_info["f1_mean"] if raw_info else None,
            "raw_f1_std": raw_info["f1_std"] if raw_info else None,
            "delta_acc": delta_acc,
            "delta_f1": delta_f1,
            "mean_confusion_matrix": np.mean(cms, axis=0).tolist(),
            "best_val_seed_confusion_matrix": seed_runs[best_idx]["confusion_matrix"],
            "best_val_seed": seed_runs[best_idx]["train_seed"],
            "runs": seed_runs,
        }

        summary_rows.append({
            "Head": spec["key"],
            "Label": spec["label"],
            "Head_Params": head_params,
            "Emb_Acc_Mean": f"{accs.mean():.4f}",
            "Emb_Acc_Std": f"{accs.std(ddof=1):.4f}",
            "Emb_F1_Mean": f"{f1s.mean():.4f}",
            "Emb_F1_Std": f"{f1s.std(ddof=1):.4f}",
            "Raw_Acc_Mean": f"{raw_info['acc_mean']:.4f}" if raw_info else "",
            "Raw_F1_Mean": f"{raw_info['f1_mean']:.4f}" if raw_info else "",
            "Delta_Acc": f"{delta_acc:+.4f}" if delta_acc is not None else "",
            "Delta_F1": f"{delta_f1:+.4f}" if delta_f1 is not None else "",
        })

        print(
            f"  mean +/- std (LIMU-BERT Emb): Acc={accs.mean():.4f} +/- {accs.std(ddof=1):.4f}, "
            f"F1={f1s.mean():.4f} +/- {f1s.std(ddof=1):.4f}"
            + (f", Delta vs Raw: Acc {delta_acc:+.4f}, F1 {delta_f1:+.4f}" if delta_acc is not None else ""),
            flush=True,
        )

    csv_path = os.path.join(results_dir, "partC_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Head", "Label", "Head_Params",
                "Emb_Acc_Mean", "Emb_Acc_Std", "Emb_F1_Mean", "Emb_F1_Std",
                "Raw_Acc_Mean", "Raw_F1_Mean", "Delta_Acc", "Delta_F1",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = os.path.join(results_dir, "partC_detailed.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    txt_path = os.path.join(results_dir, "partC_report.txt")
    lines = [
        "Frozen LIMU-BERT Embeddings with Downstream Heads (MotionSense, 1% labeled, merge=20, seed=3431)",
        f"Timestamp: {detailed['timestamp']}, frozen_backbone_params={bert_params:,}, train_seeds={TRAIN_SEEDS}",
        "",
        f"{'Head':<18}  {'Head Params':>11}  {'Emb Acc (mean+/-std)':>20}  {'Emb F1 (mean+/-std)':>19}  {'dAcc':>7}  {'dF1':>7}",
    ]
    for r in summary_rows:
        ea = f"{r['Emb_Acc_Mean']} +/- {r['Emb_Acc_Std']}"
        ef = f"{r['Emb_F1_Mean']} +/- {r['Emb_F1_Std']}"
        da = r["Delta_Acc"] if r["Delta_Acc"] else "N/A"
        df = r["Delta_F1"] if r["Delta_F1"] else "N/A"
        lines.append(
            f"{r['Label']:<18}  {int(r['Head_Params']):>11,}  {ea:>20}  {ef:>19}  {da:>7}  {df:>7}"
        )
    report_str = "\n".join(lines) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_str)

    print("\n" + report_str, flush=True)
    print(f"Saved Part C outputs to {results_dir}", flush=True)


if __name__ == "__main__":
    main()
