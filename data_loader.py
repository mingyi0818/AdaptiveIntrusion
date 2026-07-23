"""
Data loading and preprocessing for NSL-KDD and UNSW-NB15 datasets.
Handles categorical encoding, normalization, and PyTorch Dataset creation.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------
# NSL-KDD column definitions
# ------------------------------------------------------------------
NSL_KDD_COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

NSL_KDD_CAT_COLS = ["protocol_type", "service", "flag"]

# Mapping of NSL-KDD attack labels to binary (normal vs attack)
NSL_KDD_ATTACK_TYPES = {
    "normal": "normal",
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos", "apache2": "dos",
    "processtable": "dos", "udpstorm": "dos", "worm": "dos",
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "sendmail": "r2l", "named": "r2l", "snmpgetattack": "r2l",
    "snmpguess": "r2l", "xlock": "r2l", "xsnoop": "r2l", "httptunnel": "r2l",
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r", "rootkit": "u2r",
    "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


class IntrusionDataset(Dataset):
    """PyTorch Dataset wrapper for tabular intrusion detection data."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_nsl_kdd(train_path, test_path, binary=True, scaler=None, fit_scaler=True):
    """
    Load and preprocess NSL-KDD dataset.

    Returns:
        X_train, X_test, y_train, y_test, scaler, num_features, num_classes, label_names
    """
    # Load raw data (no header, comma-separated)
    df_train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLS)
    df_test = pd.read_csv(test_path, header=None, names=NSL_KDD_COLS)

    # Drop difficulty column (not a feature)
    df_train = df_train.drop(columns=["difficulty"])
    df_test = df_test.drop(columns=["difficulty"])

    # Handle categorical columns
    for col in NSL_KDD_CAT_COLS:
        le = LabelEncoder()
        combined = pd.concat([df_train[col], df_test[col]], axis=0)
        le.fit(combined.astype(str))
        df_train[col] = le.transform(df_train[col].astype(str))
        df_test[col] = le.transform(df_test[col].astype(str))

    # Map labels
    if binary:
        df_train["label"] = df_train["label"].apply(
            lambda x: 0 if str(x).strip().lower() == "normal" else 1
        )
        df_test["label"] = df_test["label"].apply(
            lambda x: 0 if str(x).strip().lower() == "normal" else 1
        )
        label_names = ["normal", "attack"]
        num_classes = 2
    else:
        df_train["label"] = df_train["label"].apply(
            lambda x: NSL_KDD_ATTACK_TYPES.get(str(x).strip().lower(), "unknown")
        )
        df_test["label"] = df_test["label"].apply(
            lambda x: NSL_KDD_ATTACK_TYPES.get(str(x).strip().lower(), "unknown")
        )
        le_label = LabelEncoder()
        combined_labels = pd.concat([df_train["label"], df_test["label"]], axis=0)
        le_label.fit(combined_labels)
        df_train["label"] = le_label.transform(df_train["label"])
        df_test["label"] = le_label.transform(df_test["label"])
        label_names = le_label.classes_.tolist()
        num_classes = len(label_names)

    # Separate features and labels
    feature_cols = [c for c in df_train.columns if c != "label"]
    X_train_raw = df_train[feature_cols].values.astype(np.float32)
    X_test_raw = df_test[feature_cols].values.astype(np.float32)
    y_train = df_train["label"].values.astype(np.int64)
    y_test = df_test["label"].values.astype(np.int64)

    # Scale features
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
    else:
        X_train = scaler.transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

    # Replace any NaN/Inf
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    num_features = X_train.shape[1]
    return X_train, X_test, y_train, y_test, scaler, num_features, num_classes, label_names


def load_unsw_nb15(train_path, test_path, binary=True, scaler=None, fit_scaler=True):
    """
    Load and preprocess UNSW-NB15 dataset.

    Returns:
        X_train, X_test, y_train, y_test, scaler, num_features, num_classes, label_names
    """
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Drop id column if exists
    if "id" in df_train.columns:
        df_train = df_train.drop(columns=["id"])
        df_test = df_test.drop(columns=["id"])

    # Identify categorical columns
    cat_cols = df_train.select_dtypes(include=["object"]).columns.tolist()
    # attack_cat may be present; keep it for possible multi-class but drop for binary
    if binary and "attack_cat" in cat_cols:
        cat_cols.remove("attack_cat")
        df_train = df_train.drop(columns=["attack_cat"])
        df_test = df_test.drop(columns=["attack_cat"])

    # Encode categorical columns
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([df_train[col], df_test[col]], axis=0)
        # Handle unseen categories in test by filling with a placeholder
        combined = combined.fillna("missing")
        df_train[col] = df_train[col].fillna("missing")
        df_test[col] = df_test[col].fillna("missing")
        le.fit(combined.astype(str))
        df_train[col] = le.transform(df_train[col].astype(str))
        df_test[col] = le.transform(df_test[col].astype(str))

    # Labels
    if binary:
        y_train = df_train["label"].values.astype(np.int64)
        y_test = df_test["label"].values.astype(np.int64)
        label_names = ["Normal", "Attack"]
        num_classes = 2
    else:
        if "attack_cat" in df_train.columns:
            le_label = LabelEncoder()
            combined_labels = pd.concat([df_train["attack_cat"], df_test["attack_cat"]], axis=0)
            le_label.fit(combined_labels.fillna("unknown").astype(str))
            y_train = le_label.transform(df_train["attack_cat"].fillna("unknown").astype(str))
            y_test = le_label.transform(df_test["attack_cat"].fillna("unknown").astype(str))
            label_names = le_label.classes_.tolist()
            num_classes = len(label_names)
        else:
            y_train = df_train["label"].values.astype(np.int64)
            y_test = df_test["label"].values.astype(np.int64)
            label_names = ["Normal", "Attack"]
            num_classes = 2

    # Features
    feature_cols = [c for c in df_train.columns if c not in ["label", "attack_cat"]]
    X_train_raw = df_train[feature_cols].values.astype(np.float32)
    X_test_raw = df_test[feature_cols].values.astype(np.float32)

    # Handle NaN/Inf in raw features
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_raw = np.nan_to_num(X_test_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
    else:
        X_train = scaler.transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    num_features = X_train.shape[1]
    return X_train, X_test, y_train, y_test, scaler, num_features, num_classes, label_names


def build_feature_graph(X, threshold=0.5):
    """
    Build a feature correlation graph from the data matrix X (N x D).
    Each feature is a node; edges exist if absolute Pearson correlation >= threshold.

    Returns:
        adj: (D x D) adjacency matrix as torch.FloatTensor
    """
    if isinstance(X, torch.Tensor):
        X_np = X.detach().cpu().numpy()
    else:
        X_np = np.array(X)

    # Compute correlation matrix (D x D)
    corr = np.corrcoef(X_np.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    # Threshold + self-loops
    adj = (np.abs(corr) >= threshold).astype(np.float32)
    np.fill_diagonal(adj, 1.0)

    # Normalize adjacency: D^{-1/2} A D^{-1/2}
    degree = adj.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0
    D_inv_sqrt = np.diag(degree_inv_sqrt)
    adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt
    adj_norm = np.nan_to_num(adj_norm, nan=0.0, posinf=0.0, neginf=0.0)

    return torch.FloatTensor(adj_norm)


def get_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=256):
    """Create PyTorch DataLoaders for train/val/test."""
    train_ds = IntrusionDataset(X_train, y_train)
    val_ds = IntrusionDataset(X_val, y_val)
    test_ds = IntrusionDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
