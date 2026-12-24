import json

import mlflow
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlp_core import fit, to_tensors, train, test, features, x_scaler, y_mean, y_std

# ---------------------------------------------------------------
# 1. Load the best settings found by Optuna
# ---------------------------------------------------------------
with open("best_params.json") as f:
    params = json.load(f)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("lahore-aqi-forecast")

CATEGORIES = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
              "Unhealthy", "Very Unhealthy", "Hazardous"]


def category(values):
    """Turn AQI numbers into category numbers 0 to 5."""
    return np.digitize(values, [50, 100, 150, 200, 300], right=True)


def scores(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return round(float(mae), 2), round(rmse, 2)


with mlflow.start_run(run_name="final-model"):
    mlflow.log_params(params)
    mlflow.log_param("model_type", "pytorch-mlp-final")

    # -----------------------------------------------------------
    # 2. Train the final model (same seed, so it matches the Optuna trial)
    # -----------------------------------------------------------
    model, val_mae, val_rmse, best_epoch = fit(params)
    print(f"Validation MAE of the final model: {val_mae:.2f}  (best epoch {best_epoch})")

    # -----------------------------------------------------------
    # 3. THE FINAL EXAM: the test set, used only once
    # -----------------------------------------------------------
    X_test, _ = to_tensors(test)
    y_test = test["target"].values

    model.eval()
    with torch.no_grad():
        nn_pred = model(X_test).squeeze(1).numpy() * y_std + y_mean

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(train[features], train["target"])
    ridge_pred = ridge.predict(test[features])
    today_pred = test["us_aqi"].values

    results = {
        "neural_network": scores(y_test, nn_pred),
        "ridge": scores(y_test, ridge_pred),
        "tomorrow_equals_today": scores(y_test, today_pred),
    }
    exact = float((category(nn_pred) == category(y_test)).mean())
    within_one = float((np.abs(category(nn_pred) - category(y_test)) <= 1).mean())

    print("\nTEST SET RESULTS (lower is better)")
    print(f"{'Model':<28}{'MAE':>8}{'RMSE':>8}")
    for name, (mae, rmse) in results.items():
        print(f"{name:<28}{mae:>8}{rmse:>8}")
    print(f"\nCorrect AQI category:          {exact:.0%}")
    print(f"Correct or one category off:   {within_one:.0%}")

    mlflow.log_metric("test_mae", results["neural_network"][0])
    mlflow.log_metric("test_rmse", results["neural_network"][1])
    mlflow.log_metric("test_mae_ridge", results["ridge"][0])
    mlflow.log_metric("test_mae_today", results["tomorrow_equals_today"][0])
    mlflow.log_metric("category_accuracy", exact)

    # -----------------------------------------------------------
    # 4. Export the weights as plain numbers, so that the web app
    #    does not need PyTorch (it is very large to install online)
    # -----------------------------------------------------------
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    np.savez(
        "model_weights.npz",
        w0=state["net.0.weight"], b0=state["net.0.bias"],
        w1=state["net.3.weight"], b1=state["net.3.bias"],
        w2=state["net.6.weight"], b2=state["net.6.bias"],
        x_mean=x_scaler.mean_, x_scale=x_scaler.scale_,
        y_mean=np.array(y_mean), y_std=np.array(y_std),
    )

    # Check: the exported numbers must give the same answers as PyTorch
    w = np.load("model_weights.npz")
    x = (test[features].values - w["x_mean"]) / w["x_scale"]
    h = np.maximum(x @ w["w0"].T + w["b0"], 0)
    h = np.maximum(h @ w["w1"].T + w["b1"], 0)
    numpy_pred = (h @ w["w2"].T + w["b2"]).ravel() * float(w["y_std"]) + float(w["y_mean"])
    print("\nMax difference between PyTorch and numpy predictions:",
          round(float(np.abs(numpy_pred - nn_pred).max()), 5))

    with open("features.json", "w") as f:
        json.dump(features, f)
    with open("results.json", "w") as f:
        json.dump({
            "test_days": int(len(y_test)),
            "test_period": [str(test["date"].min().date()), str(test["date"].max().date())],
            "mae_rmse": results,
            "category_accuracy": round(exact, 3),
            "within_one_category": round(within_one, 3),
            "params": params,
        }, f, indent=2)

    torch.save(model.state_dict(), "final_model_state.pt")
    for path in ["final_model_state.pt", "model_weights.npz", "results.json", "features.json"]:
        mlflow.log_artifact(path)

print("\nSaved: model_weights.npz, features.json, results.json")