"""
Evaluates the pretrained LIMU-BERT encoder with a GRU classifier on MotionSense (1% labeled data).
"""

import os
import sys
import csv
import json
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

limu_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LIMU-BERT-Public")
if limu_dir not in sys.path:
    sys.path.insert(0, limu_dir)

from config import load_model_config
from models import LIMUBertModel4Pretrain, ClassifierGRU
from utils import IMUDataset, Preprocess4Normalization, set_seeds, prepare_classifier_dataset
from torch.utils.data import DataLoader
from statistic import stat_results

ACTIVITY_LABELS = [
    "downstairs",
    "upstairs",
    "sitting",
    "standing",
    "walking",
    "jogging"
]


def save_limu_results(results_dir: str, metrics: dict):
    """Save LIMU-BERT results to JSON, text report, and benchmark summary CSV."""
    os.makedirs(results_dir, exist_ok=True)

    json_path = os.path.join(results_dir, "limu_bert_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    txt_path = os.path.join(results_dir, "limu_bert_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Model Architecture : LIMU-BERT + GRU (Self-Supervised)\n")
        f.write(f"Execution Date     : {metrics['timestamp']}\n")
        f.write(f"Overall Accuracy   : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Macro-F1 Score     : {metrics['macro_f1']:.4f}\n\n")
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
                if row["Model"].strip().lower() in ["limu-bert", "limu_bert", "limu-bert + gru"]:
                    row["Model"] = "LIMU-BERT + GRU"
                    row["Accuracy"] = f"{metrics['accuracy']:.4f}"
                    row["Macro_F1"] = f"{metrics['macro_f1']:.4f}"
                    row["Parameters"] = str(metrics.get("parameters", "N/A"))
                    row["Timestamp"] = metrics["timestamp"]
                    updated = True
                rows.append(row)

    if not updated:
        rows.append({
            "Model": "LIMU-BERT + GRU",
            "Type": "Self-Supervised",
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "Macro_F1": f"{metrics['macro_f1']:.4f}",
            "Parameters": str(metrics.get("parameters", "N/A")),
            "Timestamp": metrics["timestamp"]
        })

    with open(csv_path, mode="w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {results_dir}")
    print(f"  JSON Metrics : {json_path}")
    print(f"  Text Report  : {txt_path}")
    print(f"  Summary CSV  : {csv_path}")


def run_evaluation(train_gru: bool = True, epochs: int = 200, seed: int = 3431, results_dir: str = "results"):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    data_path = os.path.join(limu_dir, "dataset", "motion", "data_20_120.npy")
    label_path = os.path.join(limu_dir, "dataset", "motion", "label_20_120.npy")
    pretrain_ckpt = os.path.join(limu_dir, "saved", "pretrain_base_motion_20_120", "motion.pt")
    shipped_classifier_ckpt = os.path.join(limu_dir, "saved", "classifier_base_gru_motion_20_120", "motion.pt")
    bert_cfg_path = os.path.join(limu_dir, "config", "limu_bert.json")
    classifier_cfg_path = os.path.join(limu_dir, "config", "classifier.json")

    # Load pretrained LIMU-BERT
    print("\nLoading pretrained LIMU-BERT feature extractor")
    bert_cfg = load_model_config("pretrain_base", "base", "v1", path_bert=bert_cfg_path)
    bert_model = LIMUBertModel4Pretrain(bert_cfg, output_embed=True).to(device)
    bert_model.load_state_dict(torch.load(pretrain_ckpt, map_location=device))
    bert_model.eval()
    print("Pretrained LIMU-BERT backbone loaded successfully.")

    # Extract embeddings
    print("\nGenerating LIMU-BERT embeddings for MotionSense")
    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)

    pipeline = [Preprocess4Normalization(bert_cfg.feature_num)]
    ds = IMUDataset(data, labels, pipeline=pipeline)
    loader = DataLoader(ds, shuffle=False, batch_size=128)

    embeds = []
    with torch.no_grad():
        for bx, _ in loader:
            embeds.append(bert_model(bx.to(device)).cpu().numpy())
    embeds = np.concatenate(embeds, axis=0)
    print(f"Embeddings shape: {embeds.shape} (4534 windows x 120 steps x 72 features)")

    # Split: 80% train, 10% val, 10% test, 1% balanced labels, merge=20
    print("\nPreparing 1% labeled split (merge=20, seed=3431)")
    d_tr, l_tr, d_va, l_va, d_te, l_te = prepare_classifier_dataset(
        embeds, labels, label_index=0, training_rate=0.8, label_rate=0.01, merge=20, seed=seed, balance=True
    )
    print(f"Train (1% labeled): {len(d_tr)} samples, Validation: {len(d_va)}, Test: {len(d_te)}")

    classifier_cfg = load_model_config("classifier", "gru", "v2", path_classifier=classifier_cfg_path)

    if not train_gru:
        print("\nEvaluating saved classifier checkpoint (motion.pt)")
        classifier = ClassifierGRU(classifier_cfg, input=72, output=len(ACTIVITY_LABELS)).to(device)
        classifier.load_state_dict(torch.load(shipped_classifier_ckpt, map_location=device))
        classifier.eval()
        with torch.no_grad():
            preds = classifier(torch.tensor(d_te, dtype=torch.float32).to(device)).cpu().numpy()
        acc, matrix, f1 = stat_results(l_te, preds)
        print(f"Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}")
        return

    # Train GRU classifier on top of LIMU-BERT representations
    print(f"\nTraining GRU classifier on LIMU-BERT embeddings ({epochs} epochs)")
    classifier = ClassifierGRU(classifier_cfg, input=72, output=len(ACTIVITY_LABELS)).to(device)
    classifier_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(IMUDataset(d_tr, l_tr), batch_size=64, shuffle=True)
    val_loader = DataLoader(IMUDataset(d_va, l_va), batch_size=128, shuffle=False)

    best_val_f1 = -1.0
    best_weights = None

    for epoch in range(1, epochs + 1):
        classifier.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = classifier(bx, True)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

        # Validation
        classifier.eval()
        with torch.no_grad():
            val_preds = classifier(torch.tensor(d_va, dtype=torch.float32).to(device), False).cpu().numpy()
        val_acc, _, val_f1 = stat_results(l_va, val_preds)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = {k: v.cpu().clone() for k, v in classifier.state_dict().items()}

        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] Val Acc: {val_acc:.4f}, Val Macro-F1: {val_f1:.4f}")

    # Test evaluation
    classifier.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    classifier.eval()
    with torch.no_grad():
        preds = classifier(torch.tensor(d_te, dtype=torch.float32).to(device), False).cpu().numpy()

    test_acc, matrix, test_f1 = stat_results(l_te, preds)
    pred_classes = np.argmax(preds, axis=1)

    report_str = classification_report(l_te, pred_classes, target_names=ACTIVITY_LABELS, digits=4, zero_division=0)
    report_dict = classification_report(l_te, pred_classes, target_names=ACTIVITY_LABELS, output_dict=True, zero_division=0)

    print("\nLIMU-BERT + GRU results (1% labeled data)")
    print(f"Overall Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Macro-F1 Score   : {test_f1:.4f}")
    print("\nDetailed Classification Report:")
    print(report_str)
    print("Confusion Matrix:")
    print(matrix)

    # Save results
    metrics = {
        "model": "LIMU-BERT + GRU",
        "type": "Self-Supervised Pretraining",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "parameters": classifier_params,
        "seed": seed,
        "accuracy": float(test_acc),
        "macro_f1": float(test_f1),
        "classification_report": report_dict,
        "classification_report_str": report_str,
        "confusion_matrix": matrix.tolist() if hasattr(matrix, "tolist") else [list(map(int, r)) for r in matrix]
    }
    save_limu_results(results_dir, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_shipped_only", action="store_true",
                        help="Only evaluate the saved classifier checkpoint")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs for GRU (default: 200)")
    parser.add_argument("--seed", type=int, default=3431, help="Random seed (default: 3431)")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save experiment results")
    args = parser.parse_args()

    run_evaluation(
        train_gru=(not args.eval_shipped_only),
        epochs=args.epochs,
        seed=args.seed,
        results_dir=args.results_dir
    )
