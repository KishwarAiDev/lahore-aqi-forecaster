import json

import mlflow
import optuna

from mlp_core import fit

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("lahore-aqi-forecast")


def objective(trial):
    """Optuna calls this function again and again with different settings."""
    params = {
        "hidden1": trial.suggest_categorical("hidden1", [16, 32, 64, 128]),
        "hidden2": trial.suggest_categorical("hidden2", [8, 16, 32, 64]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
    }
    # Every trial is saved in MLflow as a child run of the study
    with mlflow.start_run(run_name=f"optuna-trial-{trial.number}", nested=True):
        mlflow.log_params(params)
        mlflow.log_param("model_type", "pytorch-mlp")
        model, mae, rmse, best_epoch = fit(params, log_epochs=False)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("final_val_mae", mae)
        mlflow.log_metric("final_val_rmse", rmse)
    return mae  # Optuna tries to make this number as small as possible


def show_progress(study, trial):
    print(f"Trial {trial.number}: validation MAE = {trial.value:.2f}   "
          f"(best so far: {study.best_value:.2f})")


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
)

with mlflow.start_run(run_name="optuna-study"):
    study.optimize(objective, n_trials=30, callbacks=[show_progress])
    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    mlflow.log_metric("best_val_mae", study.best_value)

# Save the best settings so that the final step can use them
with open("best_params.json", "w") as f:
    json.dump(study.best_params, f, indent=2)

print("\nBest validation MAE:", round(study.best_value, 2))
print("Best settings:", study.best_params)
print("Saved to best_params.json")