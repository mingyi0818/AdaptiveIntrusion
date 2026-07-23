"""
Model definitions:
  - AFS-GN: Adaptive Feature Selection Graph Network
  - Baselines: DNN, CNN, GCN, Autoencoder
  Plus sklearn models: LogisticRegression, RandomForest, XGBoost (trained in train.py)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# =============================================================================
# AFS-GN: Adaptive Feature Selection Graph Network
# =============================================================================

class FeatureAttention(nn.Module):
    """
    Multi-head self-attention over feature dimension to learn feature importance.
    Input: (batch, num_features, hidden_dim)
    Output: (batch, num_features, hidden_dim) after attention-weighted aggregation
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.2):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, return_weights=False):
        # x: (batch, D, hidden)
        b, d, h = x.size()
        residual = x

        Q = self.q_proj(x).view(b, d, self.num_heads, self.head_dim).transpose(1, 2)  # (b, heads, D, head_dim)
        K = self.k_proj(x).view(b, d, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(b, d, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (b, heads, D, D)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # (b, heads, D, head_dim)
        out = out.transpose(1, 2).contiguous().view(b, d, h)
        out = self.out_proj(out)
        out = self.dropout(out)
        out = self.layer_norm(residual + out)

        if return_weights:
            # Average attention weights across heads: (b, D, D)
            attn_weights = attn.mean(dim=1)
            return out, attn_weights
        return out


class GCNLayer(nn.Module):
    """Simple Graph Convolution layer: H' = AH W"""
    def __init__(self, in_dim, out_dim, dropout=0.3):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adj):
        # x: (batch, D, in_dim)
        # adj: (D, D)
        support = self.linear(x)           # (batch, D, out_dim)
        output = torch.matmul(adj, support) # (batch, D, out_dim)
        output = self.dropout(output)
        output = self.norm(output)
        return F.relu(output)


class AFSGN(nn.Module):
    """
    Adaptive Feature Selection Graph Network.

    For each sample:
      1. Project features to hidden space: (batch, D) -> (batch, D, hidden)
      2. Optional adaptive feature selection via attention
      3. GCN layers over the feature graph
      4. Global pooling over feature nodes
      5. MLP classifier
    """
    def __init__(
        self,
        num_features,
        num_classes,
        hidden_dim=128,
        num_gcn_layers=2,
        num_heads=4,
        attention_dropout=0.2,
        gcn_dropout=0.3,
        classifier_hidden=[128, 64],
        use_feature_selection=True,
        use_graph_conv=True,
        use_attention=True,
    ):
        super().__init__()
        self.num_features = num_features
        self.use_feature_selection = use_feature_selection
        self.use_graph_conv = use_graph_conv
        self.use_attention = use_attention

        # Initial projection: each feature value -> hidden vector
        self.feature_proj = nn.Linear(1, hidden_dim)

        # Feature attention for adaptive selection
        if self.use_attention:
            self.feat_attention = FeatureAttention(
                hidden_dim, num_heads=num_heads, dropout=attention_dropout
            )

        # GCN layers
        if self.use_graph_conv:
            self.gcn_layers = nn.ModuleList()
            for i in range(num_gcn_layers):
                in_d = hidden_dim if i == 0 else hidden_dim
                self.gcn_layers.append(GCNLayer(in_d, hidden_dim, dropout=gcn_dropout))

        # Determine classifier input dimension
        # We pool over D nodes: (batch, D, hidden) -> (batch, hidden)
        clf_in = hidden_dim

        # Classifier MLP
        layers = []
        prev = clf_in
        for h in classifier_hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(gcn_dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x, adj):
        # x: (batch, D)
        # adj: (D, D)
        x = x.unsqueeze(-1)                 # (batch, D, 1)
        h = self.feature_proj(x)            # (batch, D, hidden)

        if self.use_attention:
            h = self.feat_attention(h)      # (batch, D, hidden)

        if self.use_graph_conv:
            for gcn in self.gcn_layers:
                h = gcn(h, adj)             # (batch, D, hidden)

        # Global mean pooling over feature nodes
        h_pool = h.mean(dim=1)              # (batch, hidden)

        logits = self.classifier(h_pool)    # (batch, num_classes)
        return logits


# =============================================================================
# Baseline: Deep Neural Network (DNN)
# =============================================================================

class DNN(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128, 64], dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =============================================================================
# Baseline: 1D CNN
# =============================================================================

class CNN(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        num_channels=[32, 64, 128],
        kernel_size=3,
        dropout=0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        # Input needs to be (batch, channels, length)
        # We treat each feature as a position: (batch, 1, input_dim)
        layers = []
        in_ch = 1
        for out_ch in num_channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        # After conv, output is (batch, out_ch, input_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)          # (batch, 1, input_dim)
        x = self.conv(x)            # (batch, out_ch, input_dim)
        x = self.pool(x).squeeze(-1) # (batch, out_ch)
        return self.fc(x)


# =============================================================================
# Baseline: Simple GCN (no attention, no feature selection)
# =============================================================================

class SimpleGCN(nn.Module):
    def __init__(self, num_features, num_classes, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.feature_proj = nn.Linear(1, hidden_dim)
        self.gcn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_d = hidden_dim if i == 0 else hidden_dim
            self.gcn_layers.append(GCNLayer(in_d, hidden_dim, dropout=dropout))
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        x = x.unsqueeze(-1)                 # (batch, D, 1)
        h = self.feature_proj(x)            # (batch, D, hidden)
        for gcn in self.gcn_layers:
            h = gcn(h, adj)
        h_pool = h.mean(dim=1)              # (batch, hidden)
        return self.fc(h_pool)


# =============================================================================
# Baseline: Autoencoder + Classifier
# =============================================================================

class AutoencoderClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        encoder_dims=[128, 64, 32],
        decoder_dims=[32, 64, 128],
        dropout=0.2,
    ):
        super().__init__()
        # Encoder
        enc_layers = []
        prev = input_dim
        for h in encoder_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.ReLU())
            enc_layers.append(nn.Dropout(dropout))
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        self.bottleneck_dim = prev

        # Decoder
        dec_layers = []
        for h in decoder_dims:
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.ReLU())
            dec_layers.append(nn.Dropout(dropout))
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        # Classifier on bottleneck
        self.classifier = nn.Sequential(
            nn.Linear(self.bottleneck_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x, return_recon=False):
        z = self.encoder(x)
        logits = self.classifier(z)
        if return_recon:
            recon = self.decoder(z)
            return logits, recon
        return logits


# =============================================================================
# Model factory
# =============================================================================

def build_model(model_name, num_features, num_classes, cfg=None, device="cpu"):
    """Factory to build any model by name."""
    cfg = cfg or {}
    if model_name == "AFS-GN":
        model = AFSGN(
            num_features=num_features,
            num_classes=num_classes,
            hidden_dim=cfg.get("hidden_dim", 128),
            num_gcn_layers=cfg.get("num_gcn_layers", 2),
            num_heads=cfg.get("num_heads", 4),
            attention_dropout=cfg.get("attention_dropout", 0.2),
            gcn_dropout=cfg.get("gcn_dropout", 0.3),
            classifier_hidden=cfg.get("classifier_hidden", [128, 64]),
            use_feature_selection=cfg.get("use_feature_selection", True),
            use_graph_conv=cfg.get("use_graph_conv", True),
            use_attention=cfg.get("use_attention", True),
        )
    elif model_name == "DNN":
        model = DNN(
            input_dim=num_features,
            num_classes=num_classes,
            hidden_dims=cfg.get("hidden_dims", [256, 128, 64]),
            dropout=cfg.get("dropout", 0.3),
        )
    elif model_name == "CNN":
        model = CNN(
            input_dim=num_features,
            num_classes=num_classes,
            num_channels=cfg.get("num_channels", [32, 64, 128]),
            kernel_size=cfg.get("kernel_size", 3),
            dropout=cfg.get("dropout", 0.3),
        )
    elif model_name == "GCN":
        model = SimpleGCN(
            num_features=num_features,
            num_classes=num_classes,
            hidden_dim=cfg.get("hidden_dim", 128),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.3),
        )
    elif model_name == "Autoencoder":
        model = AutoencoderClassifier(
            input_dim=num_features,
            num_classes=num_classes,
            encoder_dims=cfg.get("encoder_dims", [128, 64, 32]),
            decoder_dims=cfg.get("decoder_dims", [32, 64, 128]),
            dropout=cfg.get("dropout", 0.2),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(device)
