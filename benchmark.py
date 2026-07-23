import time
import torch
import numpy as np
from config import DEVICE, COMMON_HYPERPARAMS, AFSGN_CONFIG
from data_loader import load_nsl_kdd, build_feature_graph, get_dataloaders
from models import build_model
from sklearn.model_selection import train_test_split

print(f"Device: {DEVICE}")
t0 = time.time()

X_train_full, X_test, y_train_full, y_test, scaler, num_features, num_classes, _ = load_nsl_kdd(
    r"D:\datasets\network_security\NSL-KDD\KDDTrain+.txt",
    r"D:\datasets\network_security\NSL-KDD\KDDTest+.txt",
    binary=True
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)
adj = build_feature_graph(X_train, threshold=AFSGN_CONFIG["feature_graph_threshold"])
train_loader, val_loader, test_loader = get_dataloaders(
    X_train, y_train, X_val, y_val, X_test, y_test, batch_size=512
)
print(f"Data loading: {time.time()-t0:.1f}s")

model = build_model("AFS-GN", num_features, num_classes, cfg=AFSGN_CONFIG, device=DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

# Run 3 epochs
t1 = time.time()
for epoch in range(3):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb, adj.to(DEVICE))
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} done")
t2 = time.time()
epoch_time = (t2 - t1) / 3
print(f"Avg epoch time: {epoch_time:.2f}s")
print(f"Estimated 20 epochs: {epoch_time*20/60:.1f} min")
print(f"Estimated full run (8 models * 5 seeds * 2 datasets * 20 epochs): {epoch_time*20*8*5*2/3600:.1f} hours")
