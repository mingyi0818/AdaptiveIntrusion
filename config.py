"""
Configuration file for AFS-GN Intrusion Detection Experiments.
All paths and hyperparameters are centralized here for reproducibility.
"""

import os
import torch

# ------------------------------------------------------------------
# Random seeds for multi-seed experiments (at least 5 seeds)
# ------------------------------------------------------------------
SEEDS = [42, 2024, 1234, 5678, 9999]

# ------------------------------------------------------------------
# Device configuration
# ------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------
# Dataset paths
# ------------------------------------------------------------------
DATASET_PATHS = {
    "NSL-KDD": {
        "train": r"D:\datasets\network_security\NSL-KDD\KDDTrain+.txt",
        "test": r"D:\datasets\network_security\NSL-KDD\KDDTest+.txt",
    },
    "UNSW-NB15": {
        "train": r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_training-set.csv",
        "test": r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_testing-set.csv",
    },
}

# ------------------------------------------------------------------
# Output directories
# ------------------------------------------------------------------
BASE_DIR = r"D:\ResearchPaperPrepare\27_AdaptiveIntrusion"
RESULTS_DIR = os.path.join(BASE_DIR, "results", "tables")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

for d in [RESULTS_DIR, PLOTS_DIR, CHECKPOINT_DIR]:
    os.makedirs(d, exist_ok=True)

# ------------------------------------------------------------------
# Common training hyperparameters
# ------------------------------------------------------------------
COMMON_HYPERPARAMS = {
    "batch_size": 256,
    "epochs": 100,
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "early_stopping_patience": 15,
    "dropout": 0.3,
}

# ------------------------------------------------------------------
# AFS-GN specific hyperparameters
# ------------------------------------------------------------------
AFSGN_CONFIG = {
    "hidden_dim": 64,
    "num_gcn_layers": 2,
    "num_heads": 2,
    "feature_graph_threshold": 0.5,   # cosine similarity threshold for feature graph
    "attention_dropout": 0.2,
    "gcn_dropout": 0.3,
    "classifier_hidden": [64, 32],
    "use_feature_selection": True,
    "use_graph_conv": True,
}

# ------------------------------------------------------------------
# Baseline model hyperparameters
# ------------------------------------------------------------------
BASELINE_CONFIGS = {
    "DNN": {
        "hidden_dims": [128, 64],
        "dropout": 0.3,
        "lr": 1e-3,
        "epochs": 20,
        "batch_size": 256,
    },
    "CNN": {
        "num_channels": [16, 32],
        "kernel_size": 3,
        "dropout": 0.3,
        "lr": 1e-3,
        "epochs": 20,
        "batch_size": 256,
    },
    "GCN": {
        "hidden_dim": 64,
        "num_layers": 2,
        "dropout": 0.3,
        "lr": 1e-3,
        "epochs": 20,
        "batch_size": 256,
    },
    "Autoencoder": {
        "encoder_dims": [64, 32],
        "decoder_dims": [32, 64],
        "dropout": 0.2,
        "lr": 1e-3,
        "epochs": 20,
        "batch_size": 256,
        "threshold_percentile": 95,
    },
}

# ------------------------------------------------------------------
# Ablation study configurations
# ------------------------------------------------------------------
ABLATION_CONFIGS = {
    "full": {"use_feature_selection": True, "use_graph_conv": True, "use_attention": True},
    "no_feature_selection": {"use_feature_selection": False, "use_graph_conv": True, "use_attention": True},
    "no_graph_conv": {"use_feature_selection": True, "use_graph_conv": False, "use_attention": True},
    "no_attention": {"use_feature_selection": True, "use_graph_conv": True, "use_attention": False},
    "only_fc": {"use_feature_selection": False, "use_graph_conv": False, "use_attention": False},
}

# ------------------------------------------------------------------
# Hyperparameter search space for sensitivity analysis
# ------------------------------------------------------------------
SENSITIVITY_PARAMS = {
    "lr": [5e-4, 1e-3, 2e-3, 5e-3, 1e-2],
    "hidden_dim": [64, 96, 128, 160, 192],
    "num_gcn_layers": [1, 2, 3, 4],
    "num_heads": [1, 2, 4, 8],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.5],
    "feature_graph_threshold": [0.3, 0.4, 0.5, 0.6, 0.7],
}

# ------------------------------------------------------------------
# Evaluation metrics to compute
# ------------------------------------------------------------------
METRICS = [
    "Accuracy",
    "F1-Macro",
    "F1-Micro",
    "Precision",
    "Recall",
    "AUC",
    "DetectionRate",
    "FalseAlarmRate",
]
