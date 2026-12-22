"""
Runs two control experiments under the shared MotionSense split protocol:
raw-only logit fusion controls (2-seed MultiScale1DCNN ensemble and raw CNN1D + TCN fusion)
and frozen LIMU-BERT + TCN for 24-user identity recognition.
Saves outputs to results/partD_extended/controls_{summary.csv, detailed.json, report.txt}.
"""

import os
import sys
import csv
import json
import copy
import random
from datetime import datetime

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
from models import LIMUBertModel4Pretrain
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

    pipeline = [Preprocess4Normalization(bert_cfg.feature_num)]
    ds = IMUDataset(data, labels, pipeline=pipeline)
    loader = DataLoader(ds, shuffle=False, batch_size=128)

    embeds = []
    with torch.no_grad():
        for bx, _ in loader:
            embeds.append(bert_model(bx.to(device)).cpu().numpy())
    return np.concatenate(embeds, axis=0).astype(np.float32)


def train_and_get_logits(
    model_builder,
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
    class_names=None,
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
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va)
            va_preds = torch.argmax(va_logits, dim=1).cpu().numpy()
            va_targets = y_va.cpu().numpy()
        val_f1 = float(f1_score(va_targets, va_preds, average="macro", zero_division=0))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if patience > 0 and no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(x_va).cpu().numpy()
        te_logits = model(x_te).cpu().numpy()

    te_preds = np.argmax(te_logits, axis=1)
    te_targets = y_te.cpu().numpy()
    res = {
        "train_seed": train_seed,
        "parameters": n_params,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_f1": float(best_val_f1),
        "test_acc": float(np.mean(te_preds == te_targets)),
        "test_f1": float(f1_score(te_targets, te_preds, average="macro", zero_division=0)),
        "va_logits": va_logits,
        "te_logits": te_logits,
    }
    if class_names is not None:
        res["confusion_matrix"] = confusion_matrix(
            te_targets, te_preds, labels=list(range(len(class_names)))
        ).tolist()
        res["classification_report"] = classification_report(
            te_targets, te_preds, target_names=class_names, output_dict=True, zero_division=0
        )
    return res


def eval_logits(logits, targets, class_names):
    preds = np.argmax(logits, axis=1)
    return {
        "test_acc": float(np.mean(preds == targets)),
        "test_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            targets, preds, labels=list(range(len(class_names)))
        ).tolist(),
        "classification_report": classification_report(
            targets, preds, target_names=class_names, output_dict=True, zero_division=0
        ),
    }


def fuse_pair(va_a, te_a, va_b, te_b, l_va, l_te, seed, alphas_grid):
    eq = eval_logits(0.5 * te_a + 0.5 * te_b, l_te, ACTIVITY_LABELS)
    eq["train_seed"] = seed
    eq["alpha"] = 0.5

    best_a = 0.5
    best_vf1 = -1.0
    for a in alphas_grid:
        va_mix = a * va_a + (1.0 - a) * va_b
        vf1 = float(f1_score(l_va, np.argmax(va_mix, axis=1), average="macro", zero_division=0))
        if vf1 > best_vf1:
            best_vf1 = vf1
            best_a = a
    vt = eval_logits(best_a * te_a + (1.0 - best_a) * te_b, l_te, ACTIVITY_LABELS)
    vt["train_seed"] = seed
    vt["alpha"] = best_a
    vt["best_val_f1"] = best_vf1
    return eq, vt


def summarize_fusion(runs, label):
    accs = np.array([r["test_acc"] for r in runs])
    f1s = np.array([r["test_f1"] for r in runs])
    per_class = {}
    for act in ACTIVITY_LABELS:
        af1 = np.array([r["classification_report"][act]["f1-score"] for r in runs])
        arc = np.array([r["classification_report"][act]["recall"] for r in runs])
        per_class[act] = {
            "f1_mean": float(af1.mean()),
            "f1_std": float(af1.std(ddof=1)),
            "recall_mean": float(arc.mean()),
        }
    return {
        "label": label,
        "acc_mean": float(accs.mean()),
        "acc_std": float(accs.std(ddof=1)),
        "f1_mean": float(f1s.mean()),
        "f1_std": float(f1s.std(ddof=1)),
        "alphas": [r.get("alpha") for r in runs] if "alpha" in runs[0] else None,
        "per_class": per_class,
        "runs": runs,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Control experiments: device={device}, split_seed={SPLIT_SEED}, seeds={TRAIN_SEEDS}", flush=True)

    data_path = os.path.join(LIMU_DIR, "dataset", "motion", "data_20_120.npy")
    label_path = os.path.join(LIMU_DIR, "dataset", "motion", "label_20_120.npy")
    pretrain_ckpt = os.path.join(LIMU_DIR, "saved", "pretrain_base_motion_20_120", "motion.pt")
    bert_cfg_path = os.path.join(LIMU_DIR, "config", "limu_bert.json")

    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)
    norm_proc = Preprocess4Normalization(6)

    # Control 1: Raw-only fusion baselines (6-class Activity, 5 seeds)
    print("\nControl 1: Raw-only fusion baselines (activity, 6 classes, 5 seeds)", flush=True)
    d_tr_raw, l_tr, d_va_raw, l_va, d_te_raw, l_te = prepare_classifier_dataset(
        data, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    x_tr_r = torch.tensor(np.stack([norm_proc(x) for x in d_tr_raw], axis=0).astype(np.float32), device=device)
    x_va_r = torch.tensor(np.stack([norm_proc(x) for x in d_va_raw], axis=0).astype(np.float32), device=device)
    x_te_r = torch.tensor(np.stack([norm_proc(x) for x in d_te_raw], axis=0).astype(np.float32), device=device)
    y_tr_a = torch.tensor(l_tr, dtype=torch.long, device=device)
    y_va_a = torch.tensor(l_va, dtype=torch.long, device=device)
    y_te_a = torch.tensor(l_te, dtype=torch.long, device=device)

    alphas_grid = [round(a * 0.1, 1) for a in range(11)]
    buckets = {
        "raw_cnn1d": [],
        "raw_cnn1d_seed2": [],
        "raw_tcn": [],
        "ens_cnn1d_2seed_eq": [],
        "ens_cnn1d_2seed_val": [],
        "fuse_raw_cnn_tcn_eq": [],
        "fuse_raw_cnn_tcn_val": [],
    }

    for s in TRAIN_SEEDS:
        r_c1 = train_and_get_logits(
            lambda: get_model("cnn1d", input_dim=6, num_classes=6),
            x_tr_r, y_tr_a, x_va_r, y_va_a, x_te_r, y_te_a,
            train_seed=s, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=ACTIVITY_LABELS,
        )
        r_c2 = train_and_get_logits(
            lambda: get_model("cnn1d", input_dim=6, num_classes=6),
            x_tr_r, y_tr_a, x_va_r, y_va_a, x_te_r, y_te_a,
            train_seed=s + 100, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=ACTIVITY_LABELS,
        )
        r_tcn = train_and_get_logits(
            lambda: get_model("tcn", input_dim=6, num_classes=6),
            x_tr_r, y_tr_a, x_va_r, y_va_a, x_te_r, y_te_a,
            train_seed=s, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=ACTIVITY_LABELS,
        )

        e2_eq, e2_vt = fuse_pair(
            r_c1["va_logits"], r_c1["te_logits"],
            r_c2["va_logits"], r_c2["te_logits"],
            l_va, l_te, s, alphas_grid,
        )
        rt_eq, rt_vt = fuse_pair(
            r_c1["va_logits"], r_c1["te_logits"],
            r_tcn["va_logits"], r_tcn["te_logits"],
            l_va, l_te, s, alphas_grid,
        )

        for d in (r_c1, r_c2, r_tcn):
            d.pop("va_logits", None)
            d.pop("te_logits", None)

        buckets["raw_cnn1d"].append(r_c1)
        buckets["raw_cnn1d_seed2"].append(r_c2)
        buckets["raw_tcn"].append(r_tcn)
        buckets["ens_cnn1d_2seed_eq"].append(e2_eq)
        buckets["ens_cnn1d_2seed_val"].append(e2_vt)
        buckets["fuse_raw_cnn_tcn_eq"].append(rt_eq)
        buckets["fuse_raw_cnn_tcn_val"].append(rt_vt)

        print(
            f"  seed={s:<4d}  CNN1={r_c1['test_acc']:.4f}  CNN2={r_c2['test_acc']:.4f}  "
            f"TCN={r_tcn['test_acc']:.4f}  2SeedVal={e2_vt['test_acc']:.4f}/{e2_vt['test_f1']:.4f}  "
            f"RawCNNTcnVal(a={rt_vt['alpha']:.1f})={rt_vt['test_acc']:.4f}/{rt_vt['test_f1']:.4f}",
            flush=True,
        )

    label_map = {
        "raw_cnn1d": "Raw MultiScale1DCNN (seed s)",
        "raw_cnn1d_seed2": "Raw MultiScale1DCNN (seed s+100)",
        "raw_tcn": "Raw TCN (seed s)",
        "ens_cnn1d_2seed_eq": "Raw CNN1D 2-Seed Ensemble (alpha=0.5)",
        "ens_cnn1d_2seed_val": "Raw CNN1D 2-Seed Ensemble (val-tuned)",
        "fuse_raw_cnn_tcn_eq": "Raw CNN1D + TCN Fusion (alpha=0.5)",
        "fuse_raw_cnn_tcn_val": "Raw CNN1D + TCN Fusion (val-tuned)",
    }
    fusion_controls = {k: summarize_fusion(buckets[k], label_map[k]) for k in label_map}

    # Control 2: Frozen LIMU-BERT + TCN (24-user Identity Recognition, 5 seeds)
    print("\nControl 2: Frozen LIMU-BERT + TCN (24-user identity, 5 seeds)", flush=True)
    embeds = extract_limu_embeddings(data, labels, bert_cfg_path, pretrain_ckpt, device)
    id_tr_emb, id_ltr, id_va_emb, id_lva, id_te_emb, id_lte = prepare_classifier_dataset(
        embeds, labels, label_index=1, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    n_subjects = int(len(np.unique(id_ltr)))
    ix_tr_e = torch.tensor(id_tr_emb, device=device)
    ix_va_e = torch.tensor(id_va_emb, device=device)
    ix_te_e = torch.tensor(id_te_emb, device=device)
    iy_tr = torch.tensor(id_ltr, dtype=torch.long, device=device)
    iy_va = torch.tensor(id_lva, dtype=torch.long, device=device)
    iy_te = torch.tensor(id_lte, dtype=torch.long, device=device)

    id_tcn_runs = []
    for s in TRAIN_SEEDS:
        r = train_and_get_logits(
            lambda: get_model("tcn", input_dim=72, num_classes=n_subjects),
            ix_tr_e, iy_tr, ix_va_e, iy_va, ix_te_e, iy_te,
            train_seed=s, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=None,
        )
        r.pop("va_logits", None)
        r.pop("te_logits", None)
        id_tcn_runs.append(r)
        print(
            f"  seed={s:<4d}  best_ep={r['best_epoch']:3d}/{r['epochs_run']:3d}  "
            f"test_acc={r['test_acc']:.4f}  test_f1={r['test_f1']:.4f}",
            flush=True,
        )

    tcn_accs = np.array([r["test_acc"] for r in id_tcn_runs])
    tcn_f1s = np.array([r["test_f1"] for r in id_tcn_runs])
    id_tcn_summary = {
        "model": "TCN",
        "input": "Frozen LIMU-BERT",
        "n_subjects": n_subjects,
        "parameters": id_tcn_runs[0]["parameters"],
        "acc_mean": float(tcn_accs.mean()),
        "acc_std": float(tcn_accs.std(ddof=1)),
        "f1_mean": float(tcn_f1s.mean()),
        "f1_std": float(tcn_f1s.std(ddof=1)),
        "runs": id_tcn_runs,
    }

    results_dir = os.path.join(PROJECT_ROOT, "results", "partD_extended")
    os.makedirs(results_dir, exist_ok=True)

    summary_rows = []
    for k, v in fusion_controls.items():
        summary_rows.append({
            "Task": "FusionControl",
            "Key": k,
            "Label": v["label"],
            "Params": v["runs"][0].get("parameters", ""),
            "Acc_Mean": f"{v['acc_mean']:.4f}",
            "Acc_Std": f"{v['acc_std']:.4f}",
            "F1_Mean": f"{v['f1_mean']:.4f}",
            "F1_Std": f"{v['f1_std']:.4f}",
            "Alphas": str(v["alphas"]) if v["alphas"] is not None else "",
        })
    summary_rows.append({
        "Task": "IdentityControl",
        "Key": "emb_tcn",
        "Label": "Frozen LIMU-BERT + TCN (24 users)",
        "Params": id_tcn_summary["parameters"],
        "Acc_Mean": f"{id_tcn_summary['acc_mean']:.4f}",
        "Acc_Std": f"{id_tcn_summary['acc_std']:.4f}",
        "F1_Mean": f"{id_tcn_summary['f1_mean']:.4f}",
        "F1_Std": f"{id_tcn_summary['f1_std']:.4f}",
        "Alphas": "",
    })

    with open(os.path.join(results_dir, "controls_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    detailed = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "split_seed": SPLIT_SEED,
        "train_seeds": TRAIN_SEEDS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "fusion_controls": fusion_controls,
        "identity_emb_tcn": id_tcn_summary,
    }
    with open(os.path.join(results_dir, "controls_detailed.json"), "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    lines = [
        "Control Experiments (Raw Fusion Controls and Frozen LIMU-BERT + TCN Identity)",
        f"Timestamp: {detailed['timestamp']}, GPU: {detailed['gpu_name']}",
        "\nControl 1: Raw-Only Fusion Controls (Activity, 6 classes, 5 seeds)",
    ]
    for k, v in fusion_controls.items():
        lines.append(
            f"  {v['label']:<40s}  Acc={v['acc_mean']:.4f}+/-{v['acc_std']:.4f}  "
            f"F1={v['f1_mean']:.4f}+/-{v['f1_std']:.4f}  "
            f"Down={v['per_class']['downstairs']['f1_mean']:.4f} "
            f"Up={v['per_class']['upstairs']['f1_mean']:.4f} "
            f"Jog={v['per_class']['jogging']['f1_mean']:.4f}"
        )
    lines.append(f"\nControl 2: Frozen LIMU-BERT + TCN (24 users, {len(id_ltr)} train windows)")
    lines.append(
        f"  Frozen LIMU-BERT + TCN ({id_tcn_summary['parameters']:,} p)  "
        f"Acc={id_tcn_summary['acc_mean']:.4f}+/-{id_tcn_summary['acc_std']:.4f}  "
        f"F1={id_tcn_summary['f1_mean']:.4f}+/-{id_tcn_summary['f1_std']:.4f}"
    )
    report_str = "\n".join(lines) + "\n"
    with open(os.path.join(results_dir, "controls_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_str)

    print("\n" + report_str, flush=True)
    print(f"Saved control outputs to {results_dir}", flush=True)


if __name__ == "__main__":
    main()
