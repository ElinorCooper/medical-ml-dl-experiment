"""基于 PyTorch 的三隐藏层表格深度神经网络。"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import SEED


class DeepTabularMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64, 32), dropout=0.2):
        super().__init__()
        layers = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(1)


class TorchMLPPredictor:
    """保存预处理器、网络结构和 CPU state_dict 的轻量预测器。"""

    def __init__(self, preprocessor, input_dim, hidden_dims, dropout, state_dict):
        self.preprocessor = preprocessor
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.state_dict = {key: value.detach().cpu() for key, value in state_dict.items()}

    def predict_proba(self, X, batch_size=4096):
        transformed = self.preprocessor.transform(X).astype(np.float32)
        model = DeepTabularMLP(
            self.input_dim, self.hidden_dims, self.dropout
        ).cpu()
        model.load_state_dict(self.state_dict)
        model.eval()
        values = []
        with torch.no_grad():
            for start in range(0, len(transformed), batch_size):
                logits = model(torch.from_numpy(transformed[start : start + batch_size]))
                values.append(torch.sigmoid(logits).numpy())
        positive = np.concatenate(values)
        return np.column_stack([1 - positive, positive])


def train_torch_mlp(
    X_train,
    y_train,
    X_valid,
    y_valid,
    output_dir: Path,
    max_epochs=150,
    patience=15,
    batch_size=1024,
    learning_rate=1e-3,
    hidden_dims=(128, 64, 32),
    dropout=0.2,
    seed=SEED,
    weighted=True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    train_array = preprocessor.fit_transform(X_train).astype(np.float32)
    valid_array = preprocessor.transform(X_valid).astype(np.float32)
    train_labels = np.asarray(y_train, dtype=np.float32)
    valid_labels = np.asarray(y_valid, dtype=np.float32)

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_array), torch.from_numpy(train_labels)
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    valid_x = torch.from_numpy(valid_array).to(device)
    valid_y = torch.from_numpy(valid_labels).to(device)

    model = DeepTabularMLP(
        train_array.shape[1], hidden_dims=hidden_dims, dropout=dropout
    ).to(device)
    positive_weight = float((train_labels == 0).sum() / (train_labels == 1).sum())
    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight, device=device)
        )
        if weighted
        else nn.BCEWithLogitsLoss()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )

    history, best_state, best_loss_state = [], None, None
    best_ap, best_epoch, stale = -np.inf, 0, 0
    best_valid_loss, best_loss_epoch = np.inf, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss, total_count = 0.0, 0
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            total_count += len(labels)

        model.eval()
        with torch.no_grad():
            valid_logits = model(valid_x)
            valid_loss = criterion(valid_logits, valid_y).item()
            valid_probability = torch.sigmoid(valid_logits).cpu().numpy()
        valid_ap = average_precision_score(valid_labels, valid_probability)
        valid_auc = roc_auc_score(valid_labels, valid_probability)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "valid_loss": valid_loss,
                "valid_ap": valid_ap,
                "valid_roc_auc": valid_auc,
            }
        )
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_loss_epoch = epoch
            best_loss_state = copy.deepcopy(model.state_dict())
        if valid_ap > best_ap + 1e-4:
            best_ap, best_epoch, stale = valid_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    predictor = TorchMLPPredictor(
        preprocessor,
        train_array.shape[1],
        hidden_dims,
        dropout,
        best_state,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history_frame = __import__("pandas").DataFrame(history)
    history_frame.to_csv(output_dir / "pytorch_mlp_history.csv", index=False)
    joblib.dump(predictor, output_dir / "pytorch_mlp_predictor.joblib", compress=3)
    loss_predictor = TorchMLPPredictor(
        preprocessor,
        train_array.shape[1],
        hidden_dims,
        dropout,
        best_loss_state,
    )
    joblib.dump(
        loss_predictor,
        output_dir / "pytorch_mlp_predictor_best_validation_loss.joblib",
        compress=3,
    )
    torch.save(
        {key: value.detach().cpu() for key, value in best_state.items()},
        output_dir / "best_by_ap.pt",
    )
    torch.save(
        {key: value.detach().cpu() for key, value in best_loss_state.items()},
        output_dir / "best_by_validation_loss.pt",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history_frame["epoch"], history_frame["train_loss"], label="Train")
    axes[0].plot(history_frame["epoch"], history_frame["valid_loss"], label="Validation")
    axes[0].axvline(best_epoch, color="k", linestyle="--", label=f"Best={best_epoch}")
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE loss", title="Loss curves")
    axes[1].plot(history_frame["epoch"], history_frame["valid_ap"], label="AP")
    axes[1].plot(
        history_frame["epoch"], history_frame["valid_roc_auc"], label="ROC-AUC"
    )
    axes[1].axvline(best_epoch, color="k", linestyle="--")
    axes[1].set(xlabel="Epoch", ylabel="Score", title="Validation metrics")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "pytorch_mlp_training_curves.png", dpi=180)
    plt.close(fig)

    metadata = {
        "device": str(device),
        "architecture": [train_array.shape[1], *hidden_dims, 1],
        "dropout": dropout,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "actual_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_ap": float(best_ap),
        "best_validation_loss": float(best_valid_loss),
        "best_validation_loss_epoch": best_loss_epoch,
        "positive_weight": positive_weight,
        "weighted_loss": weighted,
        "seed": seed,
    }
    (output_dir / "pytorch_mlp_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return predictor, history_frame, metadata


def refit_torch_mlp_full(
    X,
    y,
    epochs,
    output_dir: Path,
    batch_size=1024,
    learning_rate=1e-3,
    hidden_dims=(128, 64, 32),
    dropout=0.2,
    seed=SEED,
    weighted=True,
):
    """使用已由验证集确定的 epoch 数，在完整训练集上重新拟合最终网络。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    array = preprocessor.fit_transform(X).astype(np.float32)
    labels = np.asarray(y, dtype=np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(array), torch.from_numpy(labels)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )
    model = DeepTabularMLP(
        array.shape[1], hidden_dims=hidden_dims, dropout=dropout
    ).to(device)
    positive_weight = float((labels == 0).sum() / (labels == 1).sum())
    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight, device=device)
        )
        if weighted
        else nn.BCEWithLogitsLoss()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    losses = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        total_loss, total_count = 0.0, 0
        for features, target in loader:
            features = features.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(target)
            total_count += len(target)
        losses.append({"epoch": epoch, "train_loss": total_loss / total_count})

    predictor = TorchMLPPredictor(
        preprocessor,
        array.shape[1],
        hidden_dims,
        dropout,
        model.state_dict(),
    )
    joblib.dump(
        predictor, output_dir / "pytorch_mlp_predictor_full_train.joblib", compress=3
    )
    __import__("pandas").DataFrame(losses).to_csv(
        output_dir / "pytorch_mlp_full_refit_loss.csv", index=False
    )
    return predictor
