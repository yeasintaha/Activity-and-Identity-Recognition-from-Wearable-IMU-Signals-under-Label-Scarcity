"""
HAR model architectures implemented from scratch in PyTorch:
BaselineGRU, DeepConvLSTM, HARTransformer, TemporalConvolutionalNetwork, and MultiScale1DCNN.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineGRU(nn.Module):
    """
    Two-stage GRU classifier matching LIMU-BERT's classifier_base_gru architecture.
    """
    def __init__(self, input_dim: int = 6, num_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        # Stage 1: 2 layers, 20 hidden units
        self.gru0 = nn.GRU(input_size=input_dim, hidden_size=20, num_layers=2, batch_first=True)
        # Stage 2: 1 layer, 10 hidden units
        self.gru1 = nn.GRU(input_size=20, hidden_size=10, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(10, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        h, _ = self.gru0(x)
        h, _ = self.gru1(h)
        h_last = h[:, -1, :]  # Take output of last timestep
        h_last = self.dropout(h_last)
        logits = self.fc(h_last)
        return logits


class DeepConvLSTM(nn.Module):
    """Four-layer 1D CNN followed by a two-layer LSTM."""
    def __init__(
        self,
        input_dim: int = 6,
        num_classes: int = 6,
        num_filters: int = 64,
        lstm_units: int = 128,
        dropout: float = 0.5
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters)
        self.conv3 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(num_filters)
        self.conv4 = nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(num_filters)

        self.lstm = nn.LSTM(
            input_size=num_filters,
            hidden_size=lstm_units,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, channels), Conv1d expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))
        h = F.relu(self.bn4(self.conv4(h)))

        # Transpose back for LSTM: (batch, seq_len, num_filters)
        h = h.permute(0, 2, 1)
        lstm_out, _ = self.lstm(h)
        h_last = lstm_out[:, -1, :]
        h_last = self.dropout(h_last)
        logits = self.fc(h_last)
        return logits


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence modeling."""
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]


class HARTransformer(nn.Module):
    """
    Lightweight Multi-Head Self-Attention Transformer Encoder for IMU time series.
    """
    def __init__(
        self,
        input_dim: int = 6,
        num_classes: int = 6,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        h = self.input_proj(x)
        h = self.pos_encoder(h)
        h = self.transformer_encoder(h)
        # Global average pooling across time
        h_pool = h.mean(dim=1)
        h_pool = self.dropout(h_pool)
        logits = self.classifier(h_pool)
        return logits


class TemporalResidualBlock(nn.Module):
    """
    Dilated residual 1D temporal block with exponential dilation factors.
    Expands receptive field exponentially without losing sequence resolution.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        # Same-padding to preserve temporal length
        padding = (kernel_size - 1) * dilation // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        # 1x1 conv residual shortcut if channel counts differ
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        res = self.downsample(x)
        out = self.drop1(self.relu1(self.bn1(self.conv1(x))))
        out = self.drop2(self.bn2(self.conv2(out)))

        # Slice in case of slight odd/even padding dimension mismatch
        if out.shape[-1] != res.shape[-1]:
            min_len = min(out.shape[-1], res.shape[-1])
            out = out[:, :, :min_len]
            res = res[:, :, :min_len]

        return F.relu(out + res)


class TemporalConvolutionalNetwork(nn.Module):
    """
    Multi-layer Temporal Convolutional Network (TCN) for IMU activity recognition.
    Stack of TemporalResidualBlocks with dilations = [1, 2, 4, 8].
    """
    def __init__(
        self,
        input_dim: int = 6,
        num_classes: int = 6,
        num_channels: list = None,
        kernel_size: int = 3,
        dropout: float = 0.2
    ):
        super().__init__()
        if num_channels is None:
            num_channels = [64, 64, 64, 64]

        layers = []
        in_channels = input_dim
        for i, out_channels in enumerate(num_channels):
            dilation = 2 ** i  # 1, 2, 4, 8
            layers.append(
                TemporalResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )
            in_channels = out_channels

        self.tcn = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, channels) transposed to (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        h = self.tcn(x)
        # Global Average Pooling across time
        h_pool = h.mean(dim=2)
        h_pool = self.dropout(h_pool)
        logits = self.fc(h_pool)
        return logits


class MultiScale1DCNN(nn.Module):
    """
    Multi-Scale 1D-CNN using parallel multi-resolution convolutional kernels
    (e.g., k=3, 5, 7) to extract both high-frequency dynamic jerks and
    longer-duration postural movements simultaneously.
    """
    def __init__(
        self,
        input_dim: int = 6,
        num_classes: int = 6,
        num_filters: int = 32,
        dropout: float = 0.3
    ):
        super().__init__()
        # Parallel multi-scale branches
        self.branch_k3 = nn.Conv1d(input_dim, num_filters, kernel_size=3, padding=1)
        self.branch_k5 = nn.Conv1d(input_dim, num_filters, kernel_size=5, padding=2)
        self.branch_k7 = nn.Conv1d(input_dim, num_filters, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(num_filters * 3)

        # Second convolutional stage
        self.conv2 = nn.Conv1d(num_filters * 3, num_filters * 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_filters * 2)

        # Third convolutional stage
        self.conv3 = nn.Conv1d(num_filters * 2, num_filters * 2, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(num_filters * 2)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * 2, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, channels) transposed to (batch, channels, seq_len)
        x = x.permute(0, 2, 1)

        b3 = self.branch_k3(x)
        b5 = self.branch_k5(x)
        b7 = self.branch_k7(x)
        h = torch.cat([b3, b5, b7], dim=1)
        h = F.relu(self.bn1(h))

        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))

        # Global average pooling
        h_pool = h.mean(dim=2)
        h_pool = self.dropout(h_pool)
        logits = self.fc(h_pool)
        return logits



def get_model(model_name: str = "gru", input_dim: int = 6, num_classes: int = 6, **kwargs):
    """
    Factory helper to initialize any of the benchmark models by name.
    Supported names:
    - 'gru': BaselineGRU (LIMU-BERT 2-stage GRU baseline)
    - 'deepconvlstm' / 'convlstm': DeepConvLSTM (Conv1D + LSTM)
    - 'transformer': HARTransformer (Multi-head self-attention)
    - 'tcn': TemporalConvolutionalNetwork (Dilated residual temporal blocks)
    - 'cnn1d' / 'multiscale': MultiScale1DCNN (Parallel multi-resolution kernels)
    """
    name = model_name.lower().replace("-", "").replace("_", "")

    if name in ["gru", "baselinegru", "rgru"]:
        return BaselineGRU(input_dim=input_dim, num_classes=num_classes, **kwargs)

    elif name in ["deepconvlstm", "convlstm"]:
        return DeepConvLSTM(input_dim=input_dim, num_classes=num_classes, **kwargs)

    elif name in ["transformer", "hartransformer"]:
        return HARTransformer(input_dim=input_dim, num_classes=num_classes, **kwargs)

    elif name in ["tcn", "temporalconvolutionalnetwork"]:
        return TemporalConvolutionalNetwork(input_dim=input_dim, num_classes=num_classes, **kwargs)

    elif name in ["cnn1d", "multiscale", "multiscale1dcnn", "inception1d"]:
        return MultiScale1DCNN(input_dim=input_dim, num_classes=num_classes, **kwargs)

    else:
        raise ValueError(
            f"Unknown model name: '{model_name}'. Choose from: "
            f"'gru', 'deepconvlstm', 'transformer', 'tcn', 'cnn1d'"
        )
