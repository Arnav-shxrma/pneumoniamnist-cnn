"""PneumoniaMNIST: logistic regression baseline vs. a small CNN.

Label 0 = normal, 1 = pneumonia. Every choice (C, epoch) is made on the
validation set; the test set is only used for the final numbers.
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, log_loss

DATA = "data/pneumoniamnist.npz"
SEEDS = [0, 1, 2, 3, 4]  # seed 0 is the headline run, fixed before seeing results
EPOCHS = 30
BATCH = 64


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "sensitivity": tp / (tp + fn),  # share of pneumonia cases caught
        "specificity": tn / (tn + fp),  # share of normal cases cleared
    }


def load(split, npz):
    x = npz[f"{split}_images"].astype(np.float32) / 255.0  # (N, 28, 28) in [0, 1]
    y = npz[f"{split}_labels"].ravel().astype(np.int64)
    return x, y


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7 -> 3
        nn.Flatten(),
        nn.Linear(64 * 3 * 3, 64), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(64, 1),  # one logit: > 0 means pneumonia
    )


def train_cnn(seed, x_train, y_train, x_val, y_val):
    torch.manual_seed(seed)
    model = make_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(x_train)).split(BATCH):
            opt.zero_grad()
            loss_fn(model(x_train[idx]).squeeze(1), y_train[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val).squeeze(1), y_val).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def save_confusion(y_true, y_pred, title, path):
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["normal", "pneumonia"], cmap="Blues"
    )
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def show(name, m):
    print(f"{name:32s}" + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))


def main():
    # self-check: 1 TN, 1 FP, 1 FN, 3 TP
    check = metrics([0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1])
    assert check == {"accuracy": 4 / 6, "sensitivity": 0.75, "specificity": 0.5}

    npz = np.load(DATA)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = (
        load(s, npz) for s in ("train", "val", "test")
    )
    for name, y in (("train", y_train), ("val", y_val), ("test", y_test)):
        print(f"{name}: {len(y)} images, {(y == 0).sum()} normal, {(y == 1).sum()} pneumonia")
    print()

    # Reference point: a "model" that always says pneumonia
    show("Always pneumonia", metrics(y_test, np.ones_like(y_test)))

    # Baseline: logistic regression on the 784 raw pixels; C picked on validation loss
    flat = lambda x: x.reshape(len(x), -1)
    candidates = [
        LogisticRegression(C=c, max_iter=5000).fit(flat(x_train), y_train)
        for c in (0.001, 0.01, 0.1, 1.0)
    ]
    baseline = min(candidates, key=lambda m: log_loss(y_val, m.predict_proba(flat(x_val))))
    base_pred = baseline.predict(flat(x_test))
    show(f"Logistic regression (C={baseline.C})", metrics(y_test, base_pred))
    save_confusion(y_test, base_pred, "Logistic regression (test)", "results/confusion_baseline.png")

    # CNN
    to_x = lambda x: torch.from_numpy(x).unsqueeze(1)  # add the channel dimension
    to_y = lambda y: torch.from_numpy(y).float()
    runs = []
    for seed in SEEDS:
        model, epoch = train_cnn(seed, to_x(x_train), to_y(y_train), to_x(x_val), to_y(y_val))
        with torch.no_grad():
            pred = (model(to_x(x_test)).squeeze(1) > 0).long().numpy()  # logit 0 = probability 0.5
        runs.append(metrics(y_test, pred))
        show(f"CNN seed {seed} (best epoch {epoch})", runs[-1])
        if seed == SEEDS[0]:
            save_confusion(y_test, pred, "Small CNN, seed 0 (test)", "results/confusion_cnn.png")

    print(f"\nCNN over {len(SEEDS)} seeds (mean +/- std):")
    for k in runs[0]:
        v = [r[k] for r in runs]
        print(f"  {k}: {np.mean(v):.3f} +/- {np.std(v):.3f}")
    print(f"\nCNN parameters: {sum(p.numel() for p in make_cnn().parameters())}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    main()
