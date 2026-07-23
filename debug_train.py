import torch
import torch.nn as nn
from config import DEVICE, AFSGN_CONFIG
from data_loader import load_nsl_kdd, build_feature_graph, get_dataloaders
from models import build_model
from sklearn.model_selection import train_test_split

print("Loading data...")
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
    X_train, y_train, X_val, y_val, X_test, y_test, batch_size=1024
)

print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

model = build_model("AFS-GN", num_features, num_classes, cfg=AFSGN_CONFIG, device=DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

print("Running one train epoch...")
model.train()
for i, (xb, yb) in enumerate(train_loader):
    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
    optimizer.zero_grad()
    logits = model(xb, adj.to(DEVICE))
    loss = criterion(logits, yb)
    loss.backward()
    optimizer.step()
    if i == 0:
        print(f"First batch loss: {loss.item():.4f}")
    if i >= 2:
        break
print("Success!")
