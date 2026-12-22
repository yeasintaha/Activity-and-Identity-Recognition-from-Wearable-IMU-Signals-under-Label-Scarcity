"""
Runs extended MotionSense experiments under the shared split protocol:
late logit fusion, single-window CPU/GPU latency profiling, and 24-user identity recognition.
Saves outputs to results/partD_extended/.
"""

import os
import sys
import csv
import json
import copy
import time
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
from models import (
    LIMUBertModel4Pretrain,
    BenchmarkDCNN,
    BenchmarkDeepSense,
    ClassifierGRU,
)
from utils import (
    IMUDataset,
    Preprocess4Normalization,
    prepare_classifier_dataset,
)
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
    return embeds, bert_model, bert_params


def forward_model(model, x, is_author: bool):
    return model(x, False) if is_author else model(x)


def train_and_get_logits(
    model_builder,
    is_author: bool,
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
            logits = model(bx, True) if is_author else model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits = forward_model(model, x_va, is_author)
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
        va_logits = forward_model(model, x_va, is_author).cpu().numpy()
        te_logits = forward_model(model, x_te, is_author).cpu().numpy()

    te_preds = np.argmax(te_logits, axis=1)
    te_targets = y_te.cpu().numpy()
    te_acc = float(np.mean(te_preds == te_targets))
    te_f1 = float(f1_score(te_targets, te_preds, average="macro", zero_division=0))

    res = {
        "train_seed": train_seed,
        "parameters": n_params,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_f1": float(best_val_f1),
        "test_acc": te_acc,
        "test_f1": te_f1,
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
    acc = float(np.mean(preds == targets))
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names)))).tolist()
    rep = classification_report(
        targets, preds, target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "test_acc": acc,
        "test_f1": f1,
        "confusion_matrix": cm,
        "classification_report": rep,
    }


def benchmark_latency(fn, warmup=50, iters=300, is_cuda=False):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            if is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Extended experiments: device={device}, split_seed={SPLIT_SEED}, seeds={TRAIN_SEEDS}", flush=True)

    data_path = os.path.join(LIMU_DIR, "dataset", "motion", "data_20_120.npy")
    label_path = os.path.join(LIMU_DIR, "dataset", "motion", "label_20_120.npy")
    pretrain_ckpt = os.path.join(LIMU_DIR, "saved", "pretrain_base_motion_20_120", "motion.pt")
    bert_cfg_path = os.path.join(LIMU_DIR, "config", "limu_bert.json")
    classifier_cfg_path = os.path.join(LIMU_DIR, "config", "classifier.json")

    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)

    embeds, bert_model, bert_params = extract_limu_embeddings(
        data, labels, bert_cfg_path, pretrain_ckpt, device
    )
    print(f"Extracted LIMU-BERT embeddings: {embeds.shape}, backbone params: {bert_params:,}", flush=True)

    dcnn_cfg = load_model_config("classifier", "dcnn", "v1", path_classifier=classifier_cfg_path)
    ds_cfg = load_model_config("classifier", "deepsense", "v1", path_classifier=classifier_cfg_path)
    gru_cfg = load_model_config("classifier", "gru", "v2", path_classifier=classifier_cfg_path)

    results_dir = os.path.join(PROJECT_ROOT, "results", "partD_extended")
    os.makedirs(results_dir, exist_ok=True)

    # Task 1: Logit fusion (Raw MultiScale1DCNN + Frozen LIMU-BERT HARTransformer)
    print("\nTask 1: Logit fusion (activity, 6 classes, 5 seeds)", flush=True)
    norm_proc = Preprocess4Normalization(6)

    d_tr_raw, l_tr, d_va_raw, l_va, d_te_raw, l_te = prepare_classifier_dataset(
        data, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    d_tr_emb, l_tr_e, d_va_emb, l_va_e, d_te_emb, l_te_e = prepare_classifier_dataset(
        embeds, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    assert np.array_equal(l_tr, l_tr_e) and np.array_equal(l_va, l_va_e) and np.array_equal(l_te, l_te_e)

    # Gravity scaling, same as Preprocess4Normalization(6)
    d_tr_raw_n = np.stack([norm_proc(x) for x in d_tr_raw], axis=0).astype(np.float32)
    d_va_raw_n = np.stack([norm_proc(x) for x in d_va_raw], axis=0).astype(np.float32)
    d_te_raw_n = np.stack([norm_proc(x) for x in d_te_raw], axis=0).astype(np.float32)

    x_tr_r = torch.tensor(d_tr_raw_n, device=device)
    x_va_r = torch.tensor(d_va_raw_n, device=device)
    x_te_r = torch.tensor(d_te_raw_n, device=device)

    x_tr_e = torch.tensor(d_tr_emb, device=device)
    x_va_e = torch.tensor(d_va_emb, device=device)
    x_te_e = torch.tensor(d_te_emb, device=device)

    y_tr_a = torch.tensor(l_tr, dtype=torch.long, device=device)
    y_va_a = torch.tensor(l_va, dtype=torch.long, device=device)
    y_te_a = torch.tensor(l_te, dtype=torch.long, device=device)

    fusion_runs = {
        "raw_cnn1d": [],
        "emb_transformer": [],
        "fusion_equal_05": [],
        "fusion_val_tuned": [],
    }
    alphas_grid = [round(a * 0.1, 1) for a in range(11)]
    chosen_alphas = []

    for s in TRAIN_SEEDS:
        r_cnn = train_and_get_logits(
            lambda: get_model("cnn1d", input_dim=6, num_classes=6),
            is_author=False,
            x_tr=x_tr_r, y_tr=y_tr_a, x_va=x_va_r, y_va=y_va_a, x_te=x_te_r, y_te=y_te_a,
            train_seed=s, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=ACTIVITY_LABELS,
        )
        r_trf = train_and_get_logits(
            lambda: get_model("transformer", input_dim=72, num_classes=6),
            is_author=False,
            x_tr=x_tr_e, y_tr=y_tr_a, x_va=x_va_e, y_va=y_va_a, x_te=x_te_e, y_te=y_te_a,
            train_seed=s, epochs=500, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=25,
            device=device, class_names=ACTIVITY_LABELS,
        )

        # Equal-weight logit average (0.5 / 0.5)
        eq_te = eval_logits(0.5 * r_cnn["te_logits"] + 0.5 * r_trf["te_logits"], l_te, ACTIVITY_LABELS)
        eq_te["train_seed"] = s
        eq_te["alpha"] = 0.5

        # Validation-tuned convex weight alpha * raw_cnn1d + (1-alpha) * emb_transformer
        best_a = 0.5
        best_va_f1 = -1.0
        for a in alphas_grid:
            va_mix = a * r_cnn["va_logits"] + (1.0 - a) * r_trf["va_logits"]
            vf1 = float(f1_score(l_va, np.argmax(va_mix, axis=1), average="macro", zero_division=0))
            if vf1 > best_va_f1:
                best_va_f1 = vf1
                best_a = a
        chosen_alphas.append(best_a)
        vt_te = eval_logits(best_a * r_cnn["te_logits"] + (1.0 - best_a) * r_trf["te_logits"], l_te, ACTIVITY_LABELS)
        vt_te["train_seed"] = s
        vt_te["alpha"] = best_a
        vt_te["best_val_f1"] = best_va_f1

        # Drop large raw logit arrays before storing JSON
        for d in (r_cnn, r_trf):
            d.pop("va_logits", None)
            d.pop("te_logits", None)

        fusion_runs["raw_cnn1d"].append(r_cnn)
        fusion_runs["emb_transformer"].append(r_trf)
        fusion_runs["fusion_equal_05"].append(eq_te)
        fusion_runs["fusion_val_tuned"].append(vt_te)

        print(
            f"  seed={s:<4d}  CNN1D={r_cnn['test_acc']:.4f}/{r_cnn['test_f1']:.4f}  "
            f"EmbTrf={r_trf['test_acc']:.4f}/{r_trf['test_f1']:.4f}  "
            f"Eq0.5={eq_te['test_acc']:.4f}/{eq_te['test_f1']:.4f}  "
            f"ValTuned(a={best_a:.1f})={vt_te['test_acc']:.4f}/{vt_te['test_f1']:.4f}",
            flush=True,
        )

    fusion_summary = {}
    fusion_rows = []
    label_map = {
        "raw_cnn1d": "Raw MultiScale1DCNN",
        "emb_transformer": "LIMU-BERT + HARTransformer",
        "fusion_equal_05": "Logit Fusion (alpha=0.5)",
        "fusion_val_tuned": "Logit Fusion (val-tuned alpha)",
    }
    for k in ["raw_cnn1d", "emb_transformer", "fusion_equal_05", "fusion_val_tuned"]:
        runs = fusion_runs[k]
        accs = np.array([r["test_acc"] for r in runs])
        f1s = np.array([r["test_f1"] for r in runs])
        cms = np.array([r["confusion_matrix"] for r in runs], dtype=np.float64)
        per_class = {}
        for act in ACTIVITY_LABELS:
            af1 = np.array([r["classification_report"][act]["f1-score"] for r in runs])
            arc = np.array([r["classification_report"][act]["recall"] for r in runs])
            per_class[act] = {
                "f1_mean": float(af1.mean()),
                "f1_std": float(af1.std(ddof=1)),
                "recall_mean": float(arc.mean()),
            }
        fusion_summary[k] = {
            "label": label_map[k],
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std(ddof=1)),
            "f1_mean": float(f1s.mean()),
            "f1_std": float(f1s.std(ddof=1)),
            "mean_confusion_matrix": np.mean(cms, axis=0).tolist(),
            "per_class": per_class,
            "alphas": [r.get("alpha") for r in runs] if "fusion" in k else None,
            "runs": runs,
        }
        fusion_rows.append({
            "Model": label_map[k],
            "Acc_Mean": f"{accs.mean():.4f}",
            "Acc_Std": f"{accs.std(ddof=1):.4f}",
            "F1_Mean": f"{f1s.mean():.4f}",
            "F1_Std": f"{f1s.std(ddof=1):.4f}",
            "Downstairs_F1": f"{per_class['downstairs']['f1_mean']:.4f}",
            "Upstairs_F1": f"{per_class['upstairs']['f1_mean']:.4f}",
            "Jogging_F1": f"{per_class['jogging']['f1_mean']:.4f}",
        })
        print(
            f"  {label_map[k]:<32s}  Acc={accs.mean():.4f}+/-{accs.std(ddof=1):.4f}  "
            f"F1={f1s.mean():.4f}+/-{f1s.std(ddof=1):.4f}  "
            f"Stairs=({per_class['downstairs']['f1_mean']:.3f}, {per_class['upstairs']['f1_mean']:.3f})  "
            f"Jog={per_class['jogging']['f1_mean']:.3f}",
            flush=True,
        )

    # Task 2: Inference latency and model size profile
    print("\nTask 2: Inference latency and model size (batch=1)", flush=True)
    cpu = torch.device("cpu")
    x_raw_cpu = torch.randn(1, 20, 6, device=cpu)
    x_fft_cpu = torch.randn(1, 20, 6, device=cpu)  # FFTDataset shape: n=10, mag(10)+phase(10)=20 x 6
    x_full_cpu = torch.randn(1, 120, 6, device=cpu)
    x_emb_cpu = torch.randn(1, 20, 72, device=cpu)

    x_raw_gpu = x_raw_cpu.to(device)
    x_fft_gpu = x_fft_cpu.to(device)
    x_full_gpu = x_full_cpu.to(device)
    x_emb_gpu = x_emb_cpu.to(device)

    lat_specs = [
        ("DCNN", lambda: BenchmarkDCNN(dcnn_cfg, input=6, output=6), x_raw_cpu, x_raw_gpu, True, 0),
        ("DeepSense", lambda: BenchmarkDeepSense(ds_cfg, input=6, output=6), x_fft_cpu, x_fft_gpu, True, 0),
        ("R-GRU / BaselineGRU", lambda: get_model("gru", input_dim=6, num_classes=6), x_raw_cpu, x_raw_gpu, False, 0),
        ("DeepConvLSTM", lambda: get_model("deepconvlstm", input_dim=6, num_classes=6), x_raw_cpu, x_raw_gpu, False, 0),
        ("HARTransformer", lambda: get_model("transformer", input_dim=6, num_classes=6), x_raw_cpu, x_raw_gpu, False, 0),
        ("TCN", lambda: get_model("tcn", input_dim=6, num_classes=6), x_raw_cpu, x_raw_gpu, False, 0),
        ("MultiScale1DCNN", lambda: get_model("cnn1d", input_dim=6, num_classes=6), x_raw_cpu, x_raw_gpu, False, 0),
    ]

    latency_rows = []
    for name, builder, xc, xg, is_auth, extra_p in lat_specs:
        mc = builder().to(cpu).eval()
        mg = builder().to(device).eval()
        n_params = sum(p.numel() for p in mc.parameters()) + extra_p
        size_kb = n_params * 4.0 / 1024.0
        cpu_med, cpu_p95 = benchmark_latency(lambda: forward_model(mc, xc, is_auth), warmup=50, iters=300, is_cuda=False)
        gpu_med, gpu_p95 = benchmark_latency(lambda: forward_model(mg, xg, is_auth), warmup=50, iters=300, is_cuda=(device.type == "cuda"))
        row = {
            "Model": name,
            "Params": int(n_params),
            "Size_KB": round(size_kb, 1),
            "CPU_ms_median": round(cpu_med, 3),
            "CPU_ms_p95": round(cpu_p95, 3),
            "GPU_ms_median": round(gpu_med, 3),
            "GPU_ms_p95": round(gpu_p95, 3),
            "Note": "1s window (20x6)",
        }
        latency_rows.append(row)
        print(
            f"  {name:<30s}  {n_params:>8,} params  {size_kb:>7.1f} KB  "
            f"CPU={cpu_med:.3f} ms  GPU={gpu_med:.3f} ms",
            flush=True,
        )

    # Frozen LIMU-BERT backbone + heads (single 6s full-window backbone pass + 1s head pass)
    bert_cfg = load_model_config("pretrain_base", "base", "v1", path_bert=bert_cfg_path)
    bert_cpu = LIMUBertModel4Pretrain(bert_cfg, output_embed=True).to(cpu).eval()
    bert_gpu = bert_model.to(device).eval()

    # Backbone alone (120x6)
    bc_med, bc_p95 = benchmark_latency(lambda: bert_cpu(x_full_cpu), warmup=30, iters=200, is_cuda=False)
    bg_med, bg_p95 = benchmark_latency(lambda: bert_gpu(x_full_gpu), warmup=30, iters=200, is_cuda=(device.type == "cuda"))
    latency_rows.append({
        "Model": "LIMU-BERT Backbone (frozen)",
        "Params": int(bert_params),
        "Size_KB": round(bert_params * 4.0 / 1024.0, 1),
        "CPU_ms_median": round(bc_med, 3),
        "CPU_ms_p95": round(bc_p95, 3),
        "GPU_ms_median": round(bg_med, 3),
        "GPU_ms_p95": round(bg_p95, 3),
        "Note": "6s window (120x6)",
    })
    print(
        f"  {'LIMU-BERT Backbone (frozen)':<30s}  {bert_params:>8,} params  {bert_params*4/1024:>7.1f} KB  "
        f"CPU={bc_med:.3f} ms  GPU={bg_med:.3f} ms",
        flush=True,
    )

    e2e_specs = [
        ("LIMU-BERT + GRU", lambda: ClassifierGRU(gru_cfg, input=72, output=6), True),
        ("LIMU-BERT + HARTransformer", lambda: get_model("transformer", input_dim=72, num_classes=6), False),
    ]
    head_cpu_lat, head_gpu_lat = {}, {}
    for name, builder, is_auth in e2e_specs:
        hc = builder().to(cpu).eval()
        hg = builder().to(device).eval()
        hp = sum(p.numel() for p in hc.parameters())
        tot_p = bert_params + hp
        size_kb = tot_p * 4.0 / 1024.0
        def run_c():
            z = bert_cpu(x_full_cpu)[:, :20, :]
            return forward_model(hc, z, is_auth)
        def run_g():
            z = bert_gpu(x_full_gpu)[:, :20, :]
            return forward_model(hg, z, is_auth)
        c_med, c_p95 = benchmark_latency(run_c, warmup=30, iters=200, is_cuda=False)
        g_med, g_p95 = benchmark_latency(run_g, warmup=30, iters=200, is_cuda=(device.type == "cuda"))
        head_cpu_lat[name] = c_med
        head_gpu_lat[name] = g_med
        latency_rows.append({
            "Model": name,
            "Params": int(tot_p),
            "Size_KB": round(size_kb, 1),
            "CPU_ms_median": round(c_med, 3),
            "CPU_ms_p95": round(c_p95, 3),
            "GPU_ms_median": round(g_med, 3),
            "GPU_ms_p95": round(g_p95, 3),
            "Note": "6s backbone + 1s head",
        })
        print(
            f"  {name:<30s}  {tot_p:>8,} params  {size_kb:>7.1f} KB  "
            f"CPU={c_med:.3f} ms  GPU={g_med:.3f} ms",
            flush=True,
        )

    # Logit Fusion end-to-end (Raw MultiScale1DCNN + LIMU-BERT + HARTransformer)
    cnn_c = get_model("cnn1d", input_dim=6, num_classes=6).to(cpu).eval()
    cnn_g = get_model("cnn1d", input_dim=6, num_classes=6).to(device).eval()
    trf_c = get_model("transformer", input_dim=72, num_classes=6).to(cpu).eval()
    trf_g = get_model("transformer", input_dim=72, num_classes=6).to(device).eval()
    fus_p = bert_params + sum(p.numel() for p in trf_c.parameters()) + sum(p.numel() for p in cnn_c.parameters())
    fus_c_med, fus_c_p95 = benchmark_latency(
        lambda: 0.5 * cnn_c(x_raw_cpu) + 0.5 * trf_c(bert_cpu(x_full_cpu)[:, :20, :]),
        warmup=30, iters=200, is_cuda=False,
    )
    fus_g_med, fus_g_p95 = benchmark_latency(
        lambda: 0.5 * cnn_g(x_raw_gpu) + 0.5 * trf_g(bert_gpu(x_full_gpu)[:, :20, :]),
        warmup=30, iters=200, is_cuda=(device.type == "cuda"),
    )
    latency_rows.append({
        "Model": "Logit Fusion (CNN1D+LIMU-Trf)",
        "Params": int(fus_p),
        "Size_KB": round(fus_p * 4.0 / 1024.0, 1),
        "CPU_ms_median": round(fus_c_med, 3),
        "CPU_ms_p95": round(fus_c_p95, 3),
        "GPU_ms_median": round(fus_g_med, 3),
        "GPU_ms_p95": round(fus_g_p95, 3),
        "Note": "6s backbone + both heads",
    })
    print(
        f"  {'Logit Fusion (CNN1D+LIMU-Trf)':<30s}  {fus_p:>8,} params  {fus_p*4/1024:>7.1f} KB  "
        f"CPU={fus_c_med:.3f} ms  GPU={fus_g_med:.3f} ms",
        flush=True,
    )

    # Task 3: 24-user identity recognition (label_index=1, 1% balanced)
    print("\nTask 3: 24-user identity recognition (1% labels, 5 seeds)", flush=True)
    id_tr_raw, id_ltr, id_va_raw, id_lva, id_te_raw, id_lte = prepare_classifier_dataset(
        data, labels, label_index=1, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    id_tr_emb, id_ltr_e, id_va_emb, id_lva_e, id_te_emb, id_lte_e = prepare_classifier_dataset(
        embeds, labels, label_index=1, training_rate=0.8, label_rate=0.01, merge=20, seed=SPLIT_SEED, balance=True
    )
    assert np.array_equal(id_ltr, id_ltr_e) and np.array_equal(id_lva, id_lva_e) and np.array_equal(id_lte, id_lte_e)
    n_subjects = int(len(np.unique(id_ltr)))
    print(f"Identity split: {n_subjects} subjects, train={len(id_ltr)} ({len(id_ltr)//n_subjects}/user), val={len(id_lva)}, test={len(id_lte)}, chance={1.0/n_subjects:.4f}", flush=True)

    id_tr_raw_n = np.stack([norm_proc(x) for x in id_tr_raw], axis=0).astype(np.float32)
    id_va_raw_n = np.stack([norm_proc(x) for x in id_va_raw], axis=0).astype(np.float32)
    id_te_raw_n = np.stack([norm_proc(x) for x in id_te_raw], axis=0).astype(np.float32)

    ix_tr_r = torch.tensor(id_tr_raw_n, device=device)
    ix_va_r = torch.tensor(id_va_raw_n, device=device)
    ix_te_r = torch.tensor(id_te_raw_n, device=device)
    ix_tr_e = torch.tensor(id_tr_emb, device=device)
    ix_va_e = torch.tensor(id_va_emb, device=device)
    ix_te_e = torch.tensor(id_te_emb, device=device)

    iy_tr = torch.tensor(id_ltr, dtype=torch.long, device=device)
    iy_va = torch.tensor(id_lva, dtype=torch.long, device=device)
    iy_te = torch.tensor(id_lte, dtype=torch.long, device=device)

    id_specs = [
        ("raw_gru", "BaselineGRU", "Raw IMU", False, 6, (ix_tr_r, iy_tr, ix_va_r, iy_va, ix_te_r, iy_te),
         lambda: get_model("gru", input_dim=6, num_classes=n_subjects), 500, 25, 1e-4),
        ("raw_tcn", "TCN", "Raw IMU", False, 6, (ix_tr_r, iy_tr, ix_va_r, iy_va, ix_te_r, iy_te),
         lambda: get_model("tcn", input_dim=6, num_classes=n_subjects), 500, 25, 1e-4),
        ("raw_cnn1d", "MultiScale1DCNN", "Raw IMU", False, 6, (ix_tr_r, iy_tr, ix_va_r, iy_va, ix_te_r, iy_te),
         lambda: get_model("cnn1d", input_dim=6, num_classes=n_subjects), 500, 25, 1e-4),
        ("emb_author_gru", "ClassifierGRU", "Frozen LIMU-BERT", True, 72, (ix_tr_e, iy_tr, ix_va_e, iy_va, ix_te_e, iy_te),
         lambda: ClassifierGRU(gru_cfg, input=72, output=n_subjects), 500, 25, 0.0),
        ("emb_transformer", "HARTransformer", "Frozen LIMU-BERT", False, 72, (ix_tr_e, iy_tr, ix_va_e, iy_va, ix_te_e, iy_te),
         lambda: get_model("transformer", input_dim=72, num_classes=n_subjects), 500, 25, 1e-4),
        ("emb_cnn1d", "MultiScale1DCNN", "Frozen LIMU-BERT", False, 72, (ix_tr_e, iy_tr, ix_va_e, iy_va, ix_te_e, iy_te),
         lambda: get_model("cnn1d", input_dim=72, num_classes=n_subjects), 500, 25, 1e-4),
    ]

    identity_summary = {}
    identity_rows = []
    for key, model_lbl, inp_lbl, is_auth, indim, tens, builder, ep, pat, wd in id_specs:
        xt, yt, xv, yv, xte, yte = tens
        seed_runs = []
        for s in TRAIN_SEEDS:
            r = train_and_get_logits(
                builder, is_author=is_auth,
                x_tr=xt, y_tr=yt, x_va=xv, y_va=yv, x_te=xte, y_te=yte,
                train_seed=s, epochs=ep, batch_size=64, lr=1e-3, weight_decay=wd, patience=pat,
                device=device, class_names=None,
            )
            r.pop("va_logits", None)
            r.pop("te_logits", None)
            seed_runs.append(r)
        accs = np.array([r["test_acc"] for r in seed_runs])
        f1s = np.array([r["test_f1"] for r in seed_runs])
        hp = seed_runs[0]["parameters"]
        identity_summary[key] = {
            "model": model_lbl,
            "input": inp_lbl,
            "parameters": hp,
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std(ddof=1)),
            "f1_mean": float(f1s.mean()),
            "f1_std": float(f1s.std(ddof=1)),
            "runs": seed_runs,
        }
        identity_rows.append({
            "Key": key,
            "Model": model_lbl,
            "Input": inp_lbl,
            "Params": hp,
            "Acc_Mean": f"{accs.mean():.4f}",
            "Acc_Std": f"{accs.std(ddof=1):.4f}",
            "F1_Mean": f"{f1s.mean():.4f}",
            "F1_Std": f"{f1s.std(ddof=1):.4f}",
        })
        print(
            f"  [{inp_lbl:<16s}] {model_lbl:<24s} ({hp:>6,} p)  "
            f"Acc={accs.mean():.4f}+/-{accs.std(ddof=1):.4f}  "
            f"F1={f1s.mean():.4f}+/-{f1s.std(ddof=1):.4f}",
            flush=True,
        )

    # Save CSVs
    with open(os.path.join(results_dir, "fusion_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fusion_rows[0].keys()))
        w.writeheader()
        w.writerows(fusion_rows)

    with open(os.path.join(results_dir, "latency_profile.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(latency_rows[0].keys()))
        w.writeheader()
        w.writerows(latency_rows)

    with open(os.path.join(results_dir, "identity_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(identity_rows[0].keys()))
        w.writeheader()
        w.writerows(identity_rows)

    detailed = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "split_seed": SPLIT_SEED,
        "train_seeds": TRAIN_SEEDS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "fusion": fusion_summary,
        "latency": latency_rows,
        "identity": {
            "n_subjects": n_subjects,
            "chance_acc": 1.0 / n_subjects,
            "n_train": int(len(id_ltr)),
            "n_val": int(len(id_lva)),
            "n_test": int(len(id_lte)),
            "models": identity_summary,
        },
    }
    with open(os.path.join(results_dir, "extended_detailed.json"), "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    lines = [
        "Extended Experiments (Logit Fusion, Latency Profile, 24-User Identity Recognition)",
        f"Timestamp: {detailed['timestamp']}, GPU: {detailed['gpu_name']}",
        "\nTask 1: Logit Fusion (Activity, 6 classes, 5 seeds)",
    ]
    for r in fusion_rows:
        lines.append(
            f"  {r['Model']:<32s}  Acc={r['Acc_Mean']}+/-{r['Acc_Std']}  F1={r['F1_Mean']}+/-{r['F1_Std']}  "
            f"Down={r['Downstairs_F1']} Up={r['Upstairs_F1']} Jog={r['Jogging_F1']}"
        )
    lines.append("\nTask 2: Inference Latency and Size (batch=1, median ms/window)")
    for r in latency_rows:
        lines.append(
            f"  {r['Model']:<30s}  {r['Params']:>8,} params  {r['Size_KB']:>7.1f} KB  "
            f"CPU={r['CPU_ms_median']:>6.3f} ms  GPU={r['GPU_ms_median']:>6.3f} ms  {r['Note']}"
        )
    lines.append(f"\nTask 3: 24-User Identity Recognition (1% = {len(id_ltr)} windows, 9/user, chance={100/n_subjects:.2f}%)")
    for r in identity_rows:
        lines.append(
            f"  [{r['Input']:<16s}] {r['Model']:<24s}  Acc={r['Acc_Mean']}+/-{r['Acc_Std']}  F1={r['F1_Mean']}+/-{r['F1_Std']}"
        )
    report_str = "\n".join(lines) + "\n"
    with open(os.path.join(results_dir, "extended_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_str)

    print("\n" + report_str, flush=True)
    print(f"Saved Part D outputs to: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
