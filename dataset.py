"""
MotionSense dataset loader with configurable scaling, denoising, windowing,
and optional training-only augmentation. Separates split_seed from train_seed.
"""

import os
import random
from typing import Optional
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.signal import butter, filtfilt

_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(_ROOT, "LIMU-BERT-Public", "dataset", "motion", "data_20_120.npy")
DEFAULT_LABEL_PATH = os.path.join(_ROOT, "LIMU-BERT-Public", "dataset", "motion", "label_20_120.npy")

ACTIVITY_LABELS = [
    "downstairs",
    "upstairs",
    "sitting",
    "standing",
    "walking",
    "jogging",
]


def set_seed(seed: int = 3431):
    """Set random seed for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_denoising(
    data: np.ndarray,
    denoise_mode: str = "none",
    fs: float = 20.0,
) -> np.ndarray:
    """
    Apply per-window temporal denoising along axis=1 before splitting and chunking.
    Each 120-sample (6 s) window is filtered independently to prevent cross-window leakage.

    Args:
        data: Array of shape (N, seq_len, C).
        denoise_mode: One of {"none", "butterworth", "savgol"}.
        fs: Sampling frequency in Hz (default: 20.0 for MotionSense).
    """
    mode = denoise_mode.lower()
    if mode == "none":
        return data.astype(np.float32, copy=True)
    elif mode == "butterworth":
        # 4th-order zero-phase Butterworth low-pass at 6 Hz (human motion dominant band)
        nyquist = fs / 2.0
        cutoff = 6.0 / nyquist
        b, a = butter(N=4, Wn=cutoff, btype="low", analog=False)
        filtered = filtfilt(b, a, data, axis=1)
        return np.ascontiguousarray(filtered, dtype=np.float32)
    elif mode == "savgol":
        # Closed-form Savitzky-Golay filter (window=5, polyorder=2, interp boundary)
        x = data.astype(np.float64, copy=False)
        out = np.empty_like(x, dtype=np.float64)
        # Interior points: [-3, 12, 17, 12, -3] / 35
        out[:, 2:-2, :] = (
            -3.0 * x[:, :-4, :]
            + 12.0 * x[:, 1:-3, :]
            + 17.0 * x[:, 2:-2, :]
            + 12.0 * x[:, 3:-1, :]
            - 3.0 * x[:, 4:, :]
        ) / 35.0
        # Boundary points use a quadratic fit, equivalent to scipy mode='interp'
        out[:, 0, :] = (31.0 * x[:, 0, :] + 9.0 * x[:, 1, :] - 3.0 * x[:, 2, :] - 5.0 * x[:, 3, :] + 3.0 * x[:, 4, :]) / 35.0
        out[:, 1, :] = (9.0 * x[:, 0, :] + 13.0 * x[:, 1, :] + 12.0 * x[:, 2, :] + 6.0 * x[:, 3, :] - 5.0 * x[:, 4, :]) / 35.0
        out[:, -2, :] = (-5.0 * x[:, -5, :] + 6.0 * x[:, -4, :] + 12.0 * x[:, -3, :] + 13.0 * x[:, -2, :] + 9.0 * x[:, -1, :]) / 35.0
        out[:, -1, :] = (3.0 * x[:, -5, :] - 5.0 * x[:, -4, :] - 3.0 * x[:, -3, :] + 9.0 * x[:, -2, :] + 31.0 * x[:, -1, :]) / 35.0
        return np.ascontiguousarray(out, dtype=np.float32)
    else:
        raise ValueError(
            f"Unknown denoise_mode: '{denoise_mode}'. Choose from: 'none', 'butterworth', 'savgol'."
        )


class IMUDataset(Dataset):
    """PyTorch Dataset for IMU window segments with configurable scaling and augmentation."""

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        norm_mode: str = "acc_g",
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        augment: bool = False,
        normalize_acc: Optional[bool] = None,
    ):
        # data shape: (N, seq_len, 6)
        # labels shape: (N,)
        self.data = data.copy().astype(np.float32)
        self.labels = labels.copy().astype(np.int64)
        self.augment = augment

        # Backward compatibility if legacy callers explicitly pass normalize_acc=False
        if normalize_acc is not None and norm_mode == "acc_g" and not normalize_acc:
            norm_mode = "none"

        mode = norm_mode.lower()
        if mode == "none":
            pass
        elif mode == "acc_g":
            if self.data.shape[-1] >= 3:
                self.data[:, :, :3] = self.data[:, :, :3] / 9.8
        elif mode == "zscore":
            if mean is None or std is None:
                raise ValueError("mean and std (fitted on train split only) are required for norm_mode='zscore'.")
            self.data = (self.data - mean.astype(np.float32)) / (std.astype(np.float32) + 1e-6)
        else:
            raise ValueError(
                f"Unknown norm_mode: '{norm_mode}'. Choose from: 'none', 'acc_g', 'zscore'."
            )

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        x = self.data[idx]
        if self.augment:
            # Training-only light Gaussian jitter + per-channel amplitude scaling
            scale = np.random.uniform(0.9, 1.1, size=(1, x.shape[-1])).astype(np.float32)
            noise = np.random.normal(0.0, 0.05, size=x.shape).astype(np.float32)
            x = x * scale + noise
        x_tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        y_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return x_tensor, y_tensor


def reshape_data(data: np.ndarray, merge: int):
    """Reshape 120-step windows into chunks of length `merge`."""
    if merge == 0:
        return data.reshape(data.shape[0] * data.shape[1], data.shape[2])
    return data.reshape(data.shape[0] * data.shape[1] // merge, merge, data.shape[2])


def reshape_label(label: np.ndarray, merge: int):
    """Reshape labels into chunks of length `merge`."""
    if merge == 0:
        return label.reshape(label.shape[0] * label.shape[1])
    return label.reshape(label.shape[0] * label.shape[1] // merge, merge)


def merge_dataset(data: np.ndarray, label: np.ndarray, mode: str = "all"):
    """Filter sub-windows to retain only those with consistent activity labels."""
    index = np.zeros(data.shape[0], dtype=bool)
    label_new = []
    for i in range(label.shape[0]):
        if mode == "all":
            temp_label = np.unique(label[i])
            if temp_label.size == 1:
                index[i] = True
                label_new.append(label[i, 0])
        elif mode == "any":
            index[i] = True
            if np.any(label[i] > 0):
                temp_label = np.unique(label[i])
                label_new.append(temp_label[0] if temp_label.size == 1 else temp_label[1])
            else:
                label_new.append(0)
        else:
            index[i] = ~index[i]
            label_new.append(label[i, 0])
    return data[index], np.array(label_new, dtype=np.int64)


def partition_and_reshape(
    data: np.ndarray,
    labels: np.ndarray,
    label_index: int = 0,
    training_rate: float = 0.8,
    vali_rate: float = 0.1,
    change_shape: bool = True,
    merge: int = 20,
    mode: str = "all",
    shuffle: bool = True,
):
    """
    80/10/10 random sample-wise split and sub-window chunking, matching LIMU-BERT.
    Always runs `merge_dataset` when `change_shape=True` and `merge > 0` (including merge=120),
    returning 1D integer activity labels for every split.
    """
    arr = np.arange(data.shape[0])
    if shuffle:
        np.random.shuffle(arr)

    data = data[arr]
    labels = labels[arr]

    train_num = int(data.shape[0] * training_rate)
    vali_num = int(data.shape[0] * vali_rate)

    data_train = data[:train_num, ...]
    data_vali = data[train_num : train_num + vali_num, ...]
    data_test = data[train_num + vali_num :, ...]

    t = np.min(labels[:, :, label_index])
    label_train = labels[:train_num, ..., label_index] - t
    label_vali = labels[train_num : train_num + vali_num, ..., label_index] - t
    label_test = labels[train_num + vali_num :, ..., label_index] - t

    if change_shape:
        data_train = reshape_data(data_train, merge)
        data_vali = reshape_data(data_vali, merge)
        data_test = reshape_data(data_test, merge)
        label_train = reshape_label(label_train, merge)
        label_vali = reshape_label(label_vali, merge)
        label_test = reshape_label(label_test, merge)

    if change_shape and merge > 0:
        data_train, label_train = merge_dataset(data_train, label_train, mode=mode)
        data_vali, label_vali = merge_dataset(data_vali, label_vali, mode=mode)
        data_test, label_test = merge_dataset(data_test, label_test, mode=mode)

    return data_train, label_train, data_vali, label_vali, data_test, label_test


def sample_balanced_labeled_subset(data: np.ndarray, labels: np.ndarray, label_rate: float = 0.01):
    """
    Sample class-balanced subset from training split (LIMU-BERT 1% sampling logic).
    Takes floor(N_train * label_rate / num_classes) per class.
    """
    labels_unique = np.unique(labels)
    label_counts = [int(np.sum(labels == c)) for c in labels_unique]
    train_num = min(min(label_counts), int(data.shape[0] * label_rate / len(labels_unique)))

    index = np.zeros(data.shape[0], dtype=bool)
    for c in labels_unique:
        class_indices = np.argwhere(labels == c).reshape(-1)
        np.random.shuffle(class_indices)
        selected = class_indices[:train_num]
        index[selected] = True

    t = int(np.min(labels))
    data_labeled = data[index, ...]
    label_labeled = (labels[index, ...] - t).astype(np.int64)
    data_unlabeled = data[~index, ...]
    label_unlabeled = (labels[~index, ...] - t).astype(np.int64)

    return data_labeled, label_labeled, data_unlabeled, label_unlabeled


def get_dataloaders(
    data_path: str = DEFAULT_DATA_PATH,
    label_path: str = DEFAULT_LABEL_PATH,
    batch_size: int = 64,
    label_rate: float = 0.01,
    merge: int = 20,
    seed: Optional[int] = None,
    split_seed: int = 3431,
    train_seed: Optional[int] = None,
    balance: bool = True,
    norm_mode: str = "acc_g",
    denoise_mode: str = "none",
    augment: bool = False,
    normalize_acc: Optional[bool] = None,
    verbose: bool = True,
):
    """
    Full end-to-end DataLoader generator matching LIMU-BERT MotionSense configuration,
    with configurable scaling, denoising, windowing, and optional train-only augmentation.

    Args:
        data_path: Path to preprocessed data numpy array.
        label_path: Path to preprocessed labels numpy array.
        batch_size: Mini-batch size.
        label_rate: Fraction of training samples used with labels (default: 0.01 = 1%).
        merge: Sub-window size (20, 40, 60, or 120 timesteps at 20 Hz).
        seed: Legacy alias for `split_seed` if provided.
        split_seed: Fixed random seed for partitioning and 1% subset selection (default: 3431).
        train_seed: Optional separate seed for DataLoader batch shuffling.
        balance: If True, uses class-balanced selection for labeled data.
        norm_mode: Feature scaling mode ("none", "acc_g", "zscore").
        denoise_mode: Signal filtering mode ("none", "butterworth", "savgol").
        augment: If True, apply light jitter + amplitude scaling on training set only.
        normalize_acc: Legacy bool flag (only honored if norm_mode is default "acc_g").
        verbose: Print dataset summary statistics.
    """
    if not os.path.exists(data_path) or not os.path.exists(label_path):
        raise FileNotFoundError(f"Dataset files not found. Ensure {data_path} and {label_path} exist.")

    if seed is not None:
        split_seed = seed

    if normalize_acc is not None and norm_mode == "acc_g" and not normalize_acc:
        norm_mode = "none"

    data = np.load(data_path).astype(np.float32)
    labels = np.load(label_path).astype(np.float32)

    # Apply per-window denoising before splitting and chunking
    data = apply_denoising(data, denoise_mode=denoise_mode, fs=20.0)

    # Fixed 80/10/10 split and sub-window chunking
    # Always run merge_dataset for merge > 0 (including merge=120) to return 1D labels
    set_seed(split_seed)
    change_shape = merge > 0
    data_train, label_train, data_vali, label_vali, data_test, label_test = partition_and_reshape(
        data,
        labels,
        label_index=0,        # 0 = Activity Recognition
        training_rate=0.8,
        vali_rate=0.1,
        change_shape=change_shape,
        merge=merge,
        mode="all",
        shuffle=True,
    )

    set_seed(split_seed)
    if label_rate < 1.0:
        if balance:
            data_train_sub, label_train_sub, _, _ = sample_balanced_labeled_subset(
                data_train, label_train, label_rate=label_rate
            )
        else:
            arr = np.arange(data_train.shape[0])
            np.random.shuffle(arr)
            num = int(data_train.shape[0] * label_rate)
            data_train_sub = data_train[arr[:num]]
            label_train_sub = label_train[arr[:num]]
    else:
        data_train_sub, label_train_sub = data_train, label_train

    assert label_train_sub.ndim == 1, f"Expected 1D train labels, got shape {label_train_sub.shape}"
    assert label_vali.ndim == 1, f"Expected 1D val labels, got shape {label_vali.shape}"
    assert label_test.ndim == 1, f"Expected 1D test labels, got shape {label_test.shape}"

    # Fit Z-score statistics on the labeled training split only
    mean, std = None, None
    if norm_mode.lower() == "zscore":
        mean = data_train_sub.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        std = data_train_sub.std(axis=(0, 1), keepdims=True).astype(np.float32)

    if verbose:
        print(
            f"[Dataset] norm={norm_mode}, denoise={denoise_mode}, merge={merge}, "
            f"augment={augment}, split_seed={split_seed}"
        )
        print(f"[Dataset] Train (labeled): {data_train_sub.shape[0]} samples (label_rate={label_rate*100:.1f}%)")
        print(f"[Dataset] Validation:      {data_vali.shape[0]} samples")
        print(f"[Dataset] Test:            {data_test.shape[0]} samples")
        print(f"[Dataset] Window shape:    {data_train_sub.shape[1:]} (timesteps, channels)")

    train_ds = IMUDataset(
        data_train_sub, label_train_sub, norm_mode=norm_mode, mean=mean, std=std, augment=augment
    )
    vali_ds = IMUDataset(
        data_vali, label_vali, norm_mode=norm_mode, mean=mean, std=std, augment=False
    )
    test_ds = IMUDataset(
        data_test, label_test, norm_mode=norm_mode, mean=mean, std=std, augment=False
    )

    loader_gen = torch.Generator()
    loader_gen.manual_seed(train_seed if train_seed is not None else split_seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=loader_gen)
    vali_loader = DataLoader(vali_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, vali_loader, test_loader
