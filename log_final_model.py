import json

import mlflow
import mlflow.pytorch

from mlp_core import fit, X_val

with open("best_params.json") as f:
    params = json.load(f)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("lahore-aqi-forecast")

# Train the same final model again (same seed, so the same weights as before)
model, val_mae, val_rmse, best_epoch = fit(params, log_epochs=False)
print(f"Validation MAE: {val_mae:.2f} (it should be 12.21, the same as before)")

# A few example rows (scaled features), needed by MLflow to record the model
example = X_val[:5].numpy()

# Find the existing "final-model" run and log the model inside it
runs = mlflow.search_runs(
    experiment_names=["lahore-aqi-forecast"],
    filter_string="tags.mlflow.runName = 'final-model'",
    order_by=["start_time DESC"],
)
run_id = runs.iloc[0]["run_id"]

with mlflow.start_run(run_id=run_id):
    try:
        mlflow.pytorch.log_model(model, name="pytorch-model", input_example=example)
    except Exception as error:
        print("The default format did not work:", error)
        print("Trying the pickle format instead...")
        mlflow.pytorch.log_model(
            model, name="pytorch-model", input_example=example, serialization_format="pickle"
        )

print("Final model logged in MLflow (run", run_id[:8] + ")")