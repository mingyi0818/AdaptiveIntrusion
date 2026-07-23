"""
Training script for all models (PyTorch + sklearn baselines).
Handles train/val split, early stopping, and checkpointing.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

from config import (
    DEVICE, COMMON_HYPERPARAMS, AFSGN_CONFIG, BASELINE_CONFIGS,
    RESULTS_DIR, CHECKPOINT_DIR, SEEDS
)
from data_loader import (
    load_nsl_kdd, load_unsw_nb15, build_feature_graph,
    get_dataloaders
)
from models import build_model
from evaluate import evaluate_model, compute_metrics_sklearn


# ------------------------------------------------------------------
# PyTorch training utilities
# ------------------------------------------------------------------

def train_epoch(model, loader, optimizer, criterion, adj=None, model_name=""):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        if model_name in ["AFS-GN", "GCN"]:
            adj_dev = adj.to(DEVICE) if adj is not None else None
            logits = model(xb, adj_dev)
            loss = criterion(logits, yb)
        elif model_name == "Autoencoder":
            logits, recon = model(xb, return_recon=True)
            loss_cls = criterion(logits, yb)
            loss_recon = nn.MSELoss()(recon, xb)
            loss = loss_cls + 0.1 * loss_recon
        else:
            logits = model(xb)
            loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, criterion, adj=None, model_name=""):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if model_name in ["AFS-GN", "GCN"]:
            adj_dev = adj.to(DEVICE) if adj is not None else None
            logits = model(xb, adj_dev)
        elif model_name == "Autoencoder":
            logits, _ = model(xb, return_recon=True)
        else:
            logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(yb.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    metrics = compute_metrics_sklearn(all_labels, all_preds, all_probs)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def train_pytorch_model(
    model_name, model, train_loader, val_loader, test_loader,
    adj=None, epochs=100, lr=1e-3, weight_decay=5e-4,
    patience=15, checkpoint_path=None, model_name_for_fwd=""
):
    """Train a PyTorch model with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0

    history = {"train_loss": [], "val_loss": [], "val_f1_macro": []}

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, adj, model_name_for_fwd)
        val_metrics = eval_epoch(model, val_loader, criterion, adj, model_name_for_fwd)
        val_f1 = val_metrics["F1-Macro"]
        scheduler.step(val_f1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1_macro"].append(val_f1)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}")
            break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Test evaluation
    test_metrics = eval_epoch(model, test_loader, criterion, adj, model_name_for_fwd)

    if checkpoint_path:
        torch.save(best_state, checkpoint_path)

    return test_metrics, history


# ------------------------------------------------------------------
# sklearn / XGBoost training
# ------------------------------------------------------------------

def train_sklearn_model(model_name, X_train, y_train, X_test, y_test, seed=42):
    """Train sklearn or xgboost model."""
    if model_name == "LogisticRegression":
        clf = LogisticRegression(max_iter=1000, random_state=seed, n_jobs=-1)
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=seed, n_jobs=-1)
    elif model_name == "XGBoost":
        clf = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss",
            use_label_encoder=False,
        )
    else:
        raise ValueError(f"Unknown sklearn model: {model_name}")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)
    metrics = compute_metrics_sklearn(y_test, y_pred, y_prob)
    return metrics


# ------------------------------------------------------------------
# Main experiment runner for a single seed
# ------------------------------------------------------------------

def run_experiment_for_seed(dataset_name, seed, ablation_name="full"):
    """
    Run all models for a given dataset and seed.
    Returns dict of results for each model.
    """
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Load data
    paths = {
        "NSL-KDD": (
            r"D:\datasets\network_security\NSL-KDD\KDDTrain+.txt",
            r"D:\datasets\network_security\NSL-KDD\KDDTest+.txt",
            load_nsl_kdd,
        ),
        "UNSW-NB15": (
            r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_training-set.csv",
            r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_testing-set.csv",
            load_unsw_nb15,
        ),
    }
    train_path, test_path, load_fn = paths[dataset_name]
    X_train_full, X_test, y_train_full, y_test, scaler, num_features, num_classes, label_names = load_fn(
        train_path, test_path, binary=True
    )

    # Train/val split (20% of train as val)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=seed, stratify=y_train_full
    )

    # Build global feature graph from training data
    adj = build_feature_graph(X_train, threshold=AFSGN_CONFIG["feature_graph_threshold"])

    # DataLoaders
    train_loader, val_loader, test_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=COMMON_HYPERPARAMS["batch_size"]
    )

    results = {}

    # ----- PyTorch models -----
    # For ablation studies, only train AFS-GN to save time
    if ablation_name != "full":
        pytorch_models = ["AFS-GN"]
    else:
        pytorch_models = ["AFS-GN"]  # Even "full" only needs AFS-GN for ablation
    for mname in pytorch_models:
        print(f"  [{dataset_name}] Seed {seed} | Training {mname} ...")
        if mname == "AFS-GN":
            cfg = AFSGN_CONFIG.copy()
            # Apply ablation overrides
            abl_cfg = {
                "full": {},
                "no_feature_selection": {"use_feature_selection": False},
                "no_graph_conv": {"use_graph_conv": False},
                "no_attention": {"use_attention": False},
                "only_fc": {"use_feature_selection": False, "use_graph_conv": False, "use_attention": False},
            }.get(ablation_name, {})
            cfg.update(abl_cfg)
            model = build_model(mname, num_features, num_classes, cfg=cfg, device=DEVICE)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_{mname}_seed{seed}_{ablation_name}.pth")
            metrics, hist = train_pytorch_model(
                mname, model, train_loader, val_loader, test_loader,
                adj=adj,
                epochs=COMMON_HYPERPARAMS["epochs"],
                lr=COMMON_HYPERPARAMS["lr"],
                weight_decay=COMMON_HYPERPARAMS["weight_decay"],
                patience=COMMON_HYPERPARAMS["early_stopping_patience"],
                checkpoint_path=ckpt,
                model_name_for_fwd=mname,
            )
        elif mname == "GCN":
            cfg = BASELINE_CONFIGS["GCN"]
            model = build_model(mname, num_features, num_classes, cfg=cfg, device=DEVICE)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_{mname}_seed{seed}.pth")
            metrics, hist = train_pytorch_model(
                mname, model, train_loader, val_loader, test_loader,
                adj=adj,
                epochs=cfg["epochs"],
                lr=cfg["lr"],
                weight_decay=COMMON_HYPERPARAMS["weight_decay"],
                patience=COMMON_HYPERPARAMS["early_stopping_patience"],
                checkpoint_path=ckpt,
                model_name_for_fwd=mname,
            )
        elif mname == "DNN":
            cfg = BASELINE_CONFIGS["DNN"]
            model = build_model(mname, num_features, num_classes, cfg=cfg, device=DEVICE)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_{mname}_seed{seed}.pth")
            metrics, hist = train_pytorch_model(
                mname, model, train_loader, val_loader, test_loader,
                adj=None,
                epochs=cfg["epochs"],
                lr=cfg["lr"],
                weight_decay=COMMON_HYPERPARAMS["weight_decay"],
                patience=COMMON_HYPERPARAMS["early_stopping_patience"],
                checkpoint_path=ckpt,
                model_name_for_fwd=mname,
            )
        elif mname == "CNN":
            cfg = BASELINE_CONFIGS["CNN"]
            model = build_model(mname, num_features, num_classes, cfg=cfg, device=DEVICE)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_{mname}_seed{seed}.pth")
            metrics, hist = train_pytorch_model(
                mname, model, train_loader, val_loader, test_loader,
                adj=None,
                epochs=cfg["epochs"],
                lr=cfg["lr"],
                weight_decay=COMMON_HYPERPARAMS["weight_decay"],
                patience=COMMON_HYPERPARAMS["early_stopping_patience"],
                checkpoint_path=ckpt,
                model_name_for_fwd=mname,
            )
        elif mname == "Autoencoder":
            cfg = BASELINE_CONFIGS["Autoencoder"]
            model = build_model(mname, num_features, num_classes, cfg=cfg, device=DEVICE)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_{mname}_seed{seed}.pth")
            metrics, hist = train_pytorch_model(
                mname, model, train_loader, val_loader, test_loader,
                adj=None,
                epochs=cfg["epochs"],
                lr=cfg["lr"],
                weight_decay=COMMON_HYPERPARAMS["weight_decay"],
                patience=COMMON_HYPERPARAMS["early_stopping_patience"],
                checkpoint_path=ckpt,
                model_name_for_fwd=mname,
            )
        else:
            continue

        results[mname] = metrics

    # ----- sklearn models (only for full experiment, not ablation) -----
    if ablation_name == "full":
        for mname in ["LogisticRegression", "RandomForest", "XGBoost"]:
            print(f"  [{dataset_name}] Seed {seed} | Training {mname} ...")
            metrics = train_sklearn_model(mname, X_train, y_train, X_test, y_test, seed=seed)
            results[mname] = metrics

    return results


# ------------------------------------------------------------------
# Sensitivity analysis runner
# ------------------------------------------------------------------

def run_sensitivity(dataset_name, param_name, param_values, seed=42):
    """Run AFS-GN with varying values of a single hyperparameter."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    paths = {
        "NSL-KDD": (
            r"D:\datasets\network_security\NSL-KDD\KDDTrain+.txt",
            r"D:\datasets\network_security\NSL-KDD\KDDTest+.txt",
            load_nsl_kdd,
        ),
        "UNSW-NB15": (
            r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_training-set.csv",
            r"D:\datasets\network_security\UNSW-NB15\UNSW_NB15_testing-set.csv",
            load_unsw_nb15,
        ),
    }
    train_path, test_path, load_fn = paths[dataset_name]
    X_train_full, X_test, y_train_full, y_test, scaler, num_features, num_classes, label_names = load_fn(
        train_path, test_path, binary=True
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=seed, stratify=y_train_full
    )

    sensitivity_results = []
    for val in param_values:
        print(f"  [{dataset_name}] Sensitivity {param_name}={val}")
        adj = build_feature_graph(X_train, threshold=AFSGN_CONFIG["feature_graph_threshold"])
        train_loader, val_loader, test_loader = get_dataloaders(
            X_train, y_train, X_val, y_val, X_test, y_test,
            batch_size=COMMON_HYPERPARAMS["batch_size"]
        )
        cfg = AFSGN_CONFIG.copy()
        cfg[param_name] = val
        model = build_model("AFS-GN", num_features, num_classes, cfg=cfg, device=DEVICE)
        metrics, _ = train_pytorch_model(
            "AFS-GN", model, train_loader, val_loader, test_loader,
            adj=adj,
            epochs=COMMON_HYPERPARAMS["epochs"],
            lr=cfg.get("lr", COMMON_HYPERPARAMS["lr"]),
            weight_decay=COMMON_HYPERPARAMS["weight_decay"],
            patience=COMMON_HYPERPARAMS["early_stopping_patience"],
            checkpoint_path=None,
            model_name_for_fwd="AFS-GN",
        )
        metrics["param_value"] = val
        sensitivity_results.append(metrics)

    return sensitivity_results


if __name__ == "__main__":
    print("Use main_experiment.py to run the full pipeline.")
