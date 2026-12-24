import copy
import random

import mlflow
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn

from data_prep import load_splits

# Fixed random seed so that results can be repeated
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

train, val, test, features = load_splits()

# Scale the features and the target using TRAIN statistics only
x_scaler = StandardScaler().fit(train[features])
y_mean = float(train["target"].mean())
y_std = float(train["target"].std())


def to_tensors(part):
    X = torch.tensor(x_scaler.transform(part[features]), dtype=torch.float32)
    y = torch.tensor((part["target"].values - y_mean) / y_std, dtype=torch.float32)
    return X, y.unsqueeze(1)


X_train, y_train = to_tensors(train)
X_val, y_val = to_tensors(val)


class MLP(nn.Module):
    def __init__(self, n_in, hidden1, hidden2, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, X, true_values):
    """Return MAE and RMSE in real AQI units."""
    model.eval()
    with torch.no_grad():
        scaled = model(X).squeeze(1).numpy()
    pred = scaled * y_std + y_mean
    mae = mean_absolute_error(true_values, pred)
    rmse = float(np.sqrt(mean_squared_error(true_values, pred)))
    return mae, rmse


def fit(params, max_epochs=300, patience=25, log_epochs=True):
    """Train one model. Uses the validation set only for early stopping."""
    torch.manual_seed(SEED)  # every run starts from the same random state
    batch_size = params.get("batch_size", 64)
    model = MLP(X_train.shape[1], params["hidden1"], params["hidden2"], params["dropout"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = nn.MSELoss()

    best_mae, best_epoch, best_state, wait = float("inf"), 0, None, 0
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(X_train))
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)

        val_mae, _ = evaluate(model, X_val, val["target"].values)
        if log_epochs:
            mlflow.log_metric("train_loss", total / len(order), step=epoch)
            mlflow.log_metric("val_mae", val_mae, step=epoch)

        if val_mae < best_mae - 1e-3:
            best_mae, best_epoch, wait = val_mae, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    mae, rmse = evaluate(model, X_val, val["target"].values)
    return model, mae, rmse, best_epoch