# Activity and Identity Recognition from Wearable IMU Signals under Label Scarcity

Code for experiments on the MotionSense dataset with 1% labeled data (216 training windows), compared against LIMU-BERT (Xu et al., SenSys 2021).

## Contents

| File | Purpose |
| :--- | :--- |
| `dataset.py` | Data loading, scaling, denoising, windowing, 1% balanced sampling |
| `har_models.py` | BaselineGRU, DeepConvLSTM, HARTransformer, TCN, MultiScale1DCNN |
| `train.py` | Training and evaluation routine, plus a command line for single runs |
| `eval_limu_bert.py` | Single-seed LIMU-BERT + GRU evaluation |
| `run_paper_baselines.py` | Reference baselines: DCNN, DeepSense, R-GRU, LIMU-BERT + GRU |
| `run_preprocessing_ablation.py` | Scaling, denoising and window-length ablation, five-model benchmark |
| `run_embedding_heads.py` | Frozen LIMU-BERT embeddings with six downstream heads |
| `run_extended_experiments.py` | Logit fusion, model size, 24-user identity recognition |
| `run_control_experiments.py` | Raw-only fusion controls, frozen TCN on identity recognition |
| `results/` | CSV, JSON and text outputs of every run |

## Setup

The reference baselines and the frozen encoder come from the authors' public repository, which is not included here. Clone it into the project root so that the folder is named `LIMU-BERT-Public`. It provides the MotionSense arrays and the pretrained checkpoint used by the scripts:

```bash
git clone https://github.com/dapowan/LIMU-BERT-Public.git
pip install -r requirements.txt
```

The scripts expect these files:

```text
LIMU-BERT-Public/dataset/motion/data_20_120.npy
LIMU-BERT-Public/dataset/motion/label_20_120.npy
LIMU-BERT-Public/saved/pretrain_base_motion_20_120/motion.pt
```

Tested with Python 3.13, PyTorch 2.8 and a CUDA GPU. A CPU also works but is slow.

## Running

Run the scripts from the project root in this order. `run_embedding_heads.py` reads the output of `run_preprocessing_ablation.py` to report deltas.

```bash
python run_paper_baselines.py
python run_preprocessing_ablation.py
python run_embedding_heads.py
python run_extended_experiments.py
python run_control_experiments.py
```

All five scripts together take roughly 30 minutes on a laptop GPU. Outputs are written to `results/`.

A single model can be trained with:

```bash
python train.py --model cnn1d --norm_mode acc_g --denoise_mode none --merge 20
```

Available models are `gru`, `deepconvlstm`, `transformer`, `tcn` and `cnn1d`.

## Protocol

- Split: 80/10/10 random windows with `split_seed = 3431`
- Labeled subset: class-balanced 1% of the training pool (216 windows at 1 s)
- Seeds: five training seeds `[3431, 1, 2, 3, 4]`, reported as mean and sample standard deviation
- Training: up to 500 epochs, early-stopping patience 25 on validation macro-F1, Adam with learning rate 1e-3, batch size 64
- Model selection uses validation macro-F1 only, and the test set is evaluated once per run
- Z-score statistics are fitted on the labeled training subset only
