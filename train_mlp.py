import copy
import random

import mlflow
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from data_prep import load_splits

# ---------------------------------------------------------------
# 1. Setup: fixed random seeds so that results can be repeated
# ---------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

train, val, test, features = load_splits()

# Scale the features and the target using TRAIN statistics only.
# Validation and test data must never influence these numbers.
x_scaler = StandardScaler().fit(train[features])
y_mean = float(train["target"].mean())
y_std = float(train["target"].std())


def to_tensors(part):
    X = torch.tensor(x_scaler.transform(part[features]), dtype=torch.float32)
    y = torch.tensor((part["target"].values - y_mean) / y_std, dtype=torch.float32)
    return X, y.unsqueeze(1)


X_train, y_train = to_tensors(train)
X_val, y_val = to_tensors(val)


# ---------------------------------------------------------------
# 2. The neural network: a small MLP (multi-layer perceptron)
# ---------------------------------------------------------------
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


# ---------------------------------------------------------------
# 3. The training loop
# ---------------------------------------------------------------
def fit(params, max_epochs=300, patience=25, batch_size=64):
    model = MLP(X_train.shape[1], params["hidden1"], params["hidden2"], params["dropout"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    loss_fn = nn.MSELoss()

    best_mae, best_epoch, best_state, wait = float("inf"), 0, None, 0
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(X_train))  # shuffle the training days
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()                         # clear old gradients
            loss = loss_fn(model(X_train[idx]), y_train[idx])  # how wrong is the model?
            loss.backward()                               # work out how to improve
            optimizer.step()                              # update the weights
            total += loss.item() * len(idx)

        val_mae, _ = evaluate(model, X_val, val["target"].values)
        mlflow.log_metric("train_loss", total / len(order), step=epoch)
        mlflow.log_metric("val_mae", val_mae, step=epoch)

        # Early stopping: keep the best version, stop when it no longer improves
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


# ---------------------------------------------------------------
# 4. MLflow: record every experiment
# ---------------------------------------------------------------
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("lahore-aqi-forecast")


def log_baseline(name, prediction):
    mae = mean_absolute_error(val["target"], prediction)
    rmse = float(np.sqrt(mean_squared_error(val["target"], prediction)))
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", name)
        mlflow.log_metric("final_val_mae", mae)
        mlflow.log_metric("final_val_rmse", rmse)
    return mae


log_baseline("baseline-tomorrow-equals-today", val["us_aqi"])
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
ridge.fit(train[features], train["target"])
ridge_mae = log_baseline("baseline-ridge", ridge.predict(val[features]))

# ---------------------------------------------------------------
# 5. First neural network run with default settings
# ---------------------------------------------------------------
params = {"hidden1": 64, "hidden2": 32, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-4}

with mlflow.start_run(run_name="mlp-default"):
    mlflow.log_params(params)
    mlflow.log_param("model_type", "pytorch-mlp")
    mlflow.log_param("n_features", len(features))

    model, mae, rmse, best_epoch = fit(params)

    mlflow.log_metric("best_epoch", best_epoch)
    mlflow.log_metric("final_val_mae", mae)
    mlflow.log_metric("final_val_rmse", rmse)

    torch.save(model.state_dict(), "model_state.pt")
    mlflow.log_artifact("model_state.pt")

print(f"Neural network (MLP) validation MAE: {mae:.1f}  (best epoch: {best_epoch})")
print(f"Ridge baseline validation MAE:       {ridge_mae:.1f}")
print("All runs are saved. To see them, run:")
print("    mlflow ui --backend-store-uri sqlite:///mlflow.db")