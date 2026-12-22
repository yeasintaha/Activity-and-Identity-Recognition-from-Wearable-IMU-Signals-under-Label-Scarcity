"""
Runs the three-step pre-processing ablation (scaling, denoising, window length)
and the 5-model supervised benchmark on MotionSense (1% labeled data, 5 seeds).
Saves outputs to results/partA_preprocessing/ and results/partB_benchmarks/.
"""

import os
import csv
import json
from datetime import datetime

import torch
import numpy as np

from train import train_and_evaluate

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_SEED = 3431
TRAIN_SEEDS = [3431, 1, 2, 3, 4]
HYPERPARAMS = {
    "batch_size": 64,
    "epochs": 500,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "early_stop": 25,
}
ABLATION_MODELS = ["cnn1d", "tcn"]
ALL_MODELS = ["gru", "deepconvlstm", "transformer", "tcn", "cnn1d"]


def run_config_5seeds(
    model_name: str,
    norm_mode: str,
    denoise_mode: str,
    merge: int,
    stage: str,
    label: str,
    device: str,
    augment: bool = False,
    epochs: int = None,
    early_stop: int = None,
):
    ep = epochs if epochs is not None else HYPERPARAMS["epochs"]
    es = early_stop if early_stop is not None else HYPERPARAMS["early_stop"]
    seed_runs = []
    for s in TRAIN_SEEDS:
        res = train_and_evaluate(
            model_name=model_name,
            norm_mode=norm_mode,
            denoise_mode=denoise_mode,
            merge=merge,
            augment=augment,
            split_seed=SPLIT_SEED,
            train_seed=s,
            batch_size=HYPERPARAMS["batch_size"],
            epochs=ep,
            lr=HYPERPARAMS["lr"],
            weight_decay=HYPERPARAMS["weight_decay"],
            early_stop=es,
            device=device,
            save_weights_path=None,
            verbose=False,
        )
        seed_runs.append(res)

    val_f1s = np.array([r["best_val_f1"] for r in seed_runs])
    test_accs = np.array([r["accuracy"] for r in seed_runs])
    test_f1s = np.array([r["macro_f1"] for r in seed_runs])
    cms = np.array([r["confusion_matrix"] for r in seed_runs], dtype=np.float64)
    best_idx = int(np.argmax(val_f1s))

    entry = {
        "stage": stage,
        "label": label,
        "model": model_name,
        "norm_mode": norm_mode,
        "denoise_mode": denoise_mode,
        "merge": merge,
        "window_sec": round(merge / 20.0, 2),
        "augment": augment,
        "parameters": seed_runs[0]["parameters"],
        "n_train_labeled": seed_runs[0]["n_train_labeled"],
        "n_val": seed_runs[0]["n_val"],
        "n_test": seed_runs[0]["n_test"],
        "val_f1_mean": float(val_f1s.mean()),
        "val_f1_std": float(val_f1s.std(ddof=1)),
        "test_acc_mean": float(test_accs.mean()),
        "test_acc_std": float(test_accs.std(ddof=1)),
        "test_f1_mean": float(test_f1s.mean()),
        "test_f1_std": float(test_f1s.std(ddof=1)),
        "mean_confusion_matrix": np.mean(cms, axis=0).tolist(),
        "best_val_seed_confusion_matrix": seed_runs[best_idx]["confusion_matrix"],
        "best_val_seed": seed_runs[best_idx]["train_seed"],
        "runs": [
            {
                "train_seed": r["train_seed"],
                "best_epoch": r["best_epoch"],
                "epochs_run": r["epochs_run"],
                "best_val_acc": r["best_val_acc"],
                "best_val_f1": r["best_val_f1"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "test_loss": r["test_loss"],
                "confusion_matrix": r["confusion_matrix"],
                "classification_report": r["classification_report"],
            }
            for r in seed_runs
        ],
    }

    print(
        f"  {model_name:<12s}  {label:<24s}  n_tr={entry['n_train_labeled']:3d}  "
        f"val_f1={entry['val_f1_mean']:.4f}+/-{entry['val_f1_std']:.4f}  "
        f"test_acc={entry['test_acc_mean']:.4f}+/-{entry['test_acc_std']:.4f}  "
        f"test_f1={entry['test_f1_mean']:.4f}+/-{entry['test_f1_std']:.4f}",
        flush=True,
    )
    return entry


def save_partA(results_dir, entries, selection_info):
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "partA_summary.csv")
    fieldnames = [
        "Stage", "Label", "Model", "Norm", "Denoise", "Merge", "Window_Sec",
        "N_Train_Labeled", "N_Test", "Params",
        "Val_F1_Mean", "Val_F1_Std",
        "Test_Acc_Mean", "Test_Acc_Std",
        "Test_F1_Mean", "Test_F1_Std",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in entries:
            w.writerow({
                "Stage": e["stage"],
                "Label": e["label"],
                "Model": e["model"].upper(),
                "Norm": e["norm_mode"],
                "Denoise": e["denoise_mode"],
                "Merge": e["merge"],
                "Window_Sec": e["window_sec"],
                "N_Train_Labeled": e["n_train_labeled"],
                "N_Test": e["n_test"],
                "Params": e["parameters"],
                "Val_F1_Mean": f"{e['val_f1_mean']:.4f}",
                "Val_F1_Std": f"{e['val_f1_std']:.4f}",
                "Test_Acc_Mean": f"{e['test_acc_mean']:.4f}",
                "Test_Acc_Std": f"{e['test_acc_std']:.4f}",
                "Test_F1_Mean": f"{e['test_f1_mean']:.4f}",
                "Test_F1_Std": f"{e['test_f1_std']:.4f}",
            })

    json_path = os.path.join(results_dir, "partA_detailed.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "split_seed": SPLIT_SEED,
                "train_seeds": TRAIN_SEEDS,
                "hyperparams": HYPERPARAMS,
                "selection_info": selection_info,
                "runs": entries,
            },
            f,
            indent=2,
        )

    txt_path = os.path.join(results_dir, "partA_report.txt")
    lines = [
        "Pre-processing Ablation (MotionSense, 1% labeled, split_seed=3431, 5 train seeds)",
        f"Best merge=20 pipeline (mean val Macro-F1): {selection_info['best_pipeline']}",
        "",
        f"{'Stage':<12}  {'Config':<22}  {'Model':<6}  {'n_tr':>4}  {'Val F1':>15}  {'Test Acc (mean+/-std)':>21}  {'Test F1 (mean+/-std)':>20}",
    ]
    for e in entries:
        vf = f"{e['val_f1_mean']:.4f}+/-{e['val_f1_std']:.4f}"
        ta = f"{e['test_acc_mean']:.4f}+/-{e['test_acc_std']:.4f}"
        tf = f"{e['test_f1_mean']:.4f}+/-{e['test_f1_std']:.4f}"
        lines.append(
            f"{e['stage']:<12}  {e['label']:<22}  {e['model'].upper():<6}  {e['n_train_labeled']:>4}  {vf:>15}  {ta:>21}  {tf:>20}"
        )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines), flush=True)


def save_partB(results_dir, entries, pipeline2_desc):
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "partB_summary.csv")
    fieldnames = [
        "Pipeline", "Model", "Norm", "Denoise", "Merge", "Params",
        "Val_F1_Mean", "Val_F1_Std",
        "Test_Acc_Mean", "Test_Acc_Std",
        "Test_F1_Mean", "Test_F1_Std",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in entries:
            w.writerow({
                "Pipeline": e["pipeline"],
                "Model": e["model"].upper(),
                "Norm": e["norm_mode"],
                "Denoise": e["denoise_mode"],
                "Merge": e["merge"],
                "Params": e["parameters"],
                "Val_F1_Mean": f"{e['val_f1_mean']:.4f}",
                "Val_F1_Std": f"{e['val_f1_std']:.4f}",
                "Test_Acc_Mean": f"{e['test_acc_mean']:.4f}",
                "Test_Acc_Std": f"{e['test_acc_std']:.4f}",
                "Test_F1_Mean": f"{e['test_f1_mean']:.4f}",
                "Test_F1_Std": f"{e['test_f1_std']:.4f}",
            })

    json_path = os.path.join(results_dir, "partB_detailed.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "split_seed": SPLIT_SEED,
                "train_seeds": TRAIN_SEEDS,
                "hyperparams": HYPERPARAMS,
                "pipeline2_desc": pipeline2_desc,
                "runs": entries,
            },
            f,
            indent=2,
        )

    txt_path = os.path.join(results_dir, "partB_report.txt")
    lines = [
        "Five-Model Supervised Benchmark (MotionSense, 1% labeled, merge=20, split_seed=3431, 5 seeds)",
        f"Pipeline 2: {pipeline2_desc}",
        "",
        f"{'Pipeline':<16}  {'Model':<14}  {'Norm':<6}  {'Denoise':<11}  {'Params':>7}  {'Test Acc (mean+/-std)':>21}  {'Test F1 (mean+/-std)':>20}",
    ]
    for e in entries:
        ta = f"{e['test_acc_mean']:.4f}+/-{e['test_acc_std']:.4f}"
        tf = f"{e['test_f1_mean']:.4f}+/-{e['test_f1_std']:.4f}"
        lines.append(
            f"{e['pipeline']:<16}  {e['model'].upper():<14}  {e['norm_mode']:<6}  {e['denoise_mode']:<11}  {e['parameters']:>7,}  {ta:>21}  {tf:>20}"
        )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines), flush=True)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Pre-processing ablation and benchmark: device={device}, split_seed={SPLIT_SEED}, train_seeds={TRAIN_SEEDS}", flush=True)

    cache = {}
    partA_entries = []

    def get_or_run(model_name, norm_mode, denoise_mode, merge, stage, label):
        key = (model_name, norm_mode, denoise_mode, merge)
        if key not in cache:
            ep = HYPERPARAMS["epochs"]
            es = HYPERPARAMS["early_stop"]
            cache[key] = run_config_5seeds(
                model_name=model_name,
                norm_mode=norm_mode,
                denoise_mode=denoise_mode,
                merge=merge,
                stage=stage,
                label=label,
                device=device,
                epochs=ep,
                early_stop=es,
            )
        return cache[key]

    # Scaling and denoising at merge=20
    print("\nPre-processing ablation (merge=20)", flush=True)
    merge20_configs = [
        ("baseline", "acc_g+none", "acc_g", "none"),
        ("scaling", "none+none", "none", "none"),
        ("scaling", "zscore+none", "zscore", "none"),
        ("denoising", "acc_g+butterworth", "acc_g", "butterworth"),
        ("denoising", "acc_g+savgol", "acc_g", "savgol"),
    ]
    for stage, label, nm, dm in merge20_configs:
        for m in ABLATION_MODELS:
            partA_entries.append(get_or_run(m, nm, dm, 20, stage, label))

    def mean_val_f1(nm, dm):
        vals = [cache[(m, nm, dm, 20)]["val_f1_mean"] for m in ABLATION_MODELS]
        return float(np.mean(vals))

    best_norm = max(["none", "acc_g", "zscore"], key=lambda nm: mean_val_f1(nm, "none"))
    best_denoise = max(["none", "butterworth", "savgol"], key=lambda dm: mean_val_f1("acc_g", dm))
    print(f"\nVal Macro-F1 selection: best_norm={best_norm}, best_denoise={best_denoise}", flush=True)

    if (ABLATION_MODELS[0], best_norm, best_denoise, 20) not in cache:
        comb_label = f"{best_norm}+{best_denoise}"
        print(f"\nTesting combined candidate: {comb_label}", flush=True)
        for m in ABLATION_MODELS:
            partA_entries.append(get_or_run(m, best_norm, best_denoise, 20, "combined", comb_label))

    all_m20_pairs = sorted({(e["norm_mode"], e["denoise_mode"]) for e in partA_entries})
    ranked_pairs = sorted(all_m20_pairs, key=lambda p: mean_val_f1(p[0], p[1]), reverse=True)
    best_pair = ranked_pairs[0]
    default_pair = ("acc_g", "none")

    selection_info = {
        "best_norm_single": best_norm,
        "best_denoise_single": best_denoise,
        "ranked_merge20_by_val_f1": [
            {"norm_mode": nm, "denoise_mode": dm, "mean_val_f1": round(mean_val_f1(nm, dm), 5)}
            for nm, dm in ranked_pairs
        ],
        "best_pipeline": {"norm_mode": best_pair[0], "denoise_mode": best_pair[1]},
    }
    print(f"Best merge=20 pipeline by val Macro-F1: {best_pair} (val_f1={mean_val_f1(*best_pair):.4f})", flush=True)

    # Window length
    print("\nWindow length study", flush=True)
    for merge in [40, 60, 120]:
        label = f"acc_g+none@{merge}({merge/20:.0f}s)"
        for m in ABLATION_MODELS:
            partA_entries.append(get_or_run(m, "acc_g", "none", merge, "window_len", label))

    partA_dir = os.path.join(PROJECT_ROOT, "results", "partA_preprocessing")
    save_partA(partA_dir, partA_entries, selection_info)

    # Five-model benchmark at merge=20
    print("\nFive-model supervised benchmark (merge=20)", flush=True)
    if best_pair == default_pair:
        second_pair = ranked_pairs[1]
        p2_name = "alt_runner_up"
        p2_pair = second_pair
        p2_desc = f"{second_pair[0]}+{second_pair[1]} (default won val F1; runner-up shown)"
    else:
        p2_name = "best_partA"
        p2_pair = best_pair
        p2_desc = f"{best_pair[0]}+{best_pair[1]} (winner on Part A mean val Macro-F1)"

    partB_entries = []
    for p_name, (nm, dm) in [("default", default_pair), (p2_name, p2_pair)]:
        print(f"\nPipeline: {p_name} ({nm} + {dm})", flush=True)
        for m in ALL_MODELS:
            e = dict(get_or_run(m, nm, dm, 20, "partB", f"{nm}+{dm}"))
            e["pipeline"] = p_name
            partB_entries.append(e)

    partB_dir = os.path.join(PROJECT_ROOT, "results", "partB_benchmarks")
    save_partB(partB_dir, partB_entries, p2_desc)
    print(f"\nSaved Part A outputs to {partA_dir}\nSaved Part B outputs to {partB_dir}", flush=True)


if __name__ == "__main__":
    main()
