"""Train and evaluate ANN models for California housing price prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_SCALE_USD = 100_000
RANDOM_STATE = 42
ANN_CONFIGS = {
    "ann_raw_64": {"hidden_layer_sizes": (64,), "normalize": False},
    "ann_scaled_64": {"hidden_layer_sizes": (64,), "normalize": True},
    "ann_scaled_128_64": {"hidden_layer_sizes": (128, 64), "normalize": True},
}


def build_ann(hidden_layer_sizes: tuple[int, ...], normalize: bool, seed: int) -> Any:
    """Create an MLPRegressor, optionally preceded by training-only scaling."""
    regressor = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=400,
        early_stopping=False,
        random_state=seed,
    )
    if normalize:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", regressor),
            ]
        )
    return regressor


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return regression metrics in USD, except the unitless R-squared."""
    return {
        "MAE_USD": float(mean_absolute_error(y_true, y_pred) * TARGET_SCALE_USD),
        "RMSE_USD": float(np.sqrt(mean_squared_error(y_true, y_pred)) * TARGET_SCALE_USD),
        "R2": float(r2_score(y_true, y_pred)),
    }


def make_plots(
    output_dir: Path,
    validation_results: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    loss_curve: list[float],
    training_mse: list[float],
    validation_mse: list[float],
) -> None:
    """Save validation, learning-curve, and test-prediction plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    chart = validation_results.set_index("model")["RMSE_USD"].sort_values()
    ax = chart.plot(kind="bar", figsize=(9, 5), color="#4472C4")
    ax.set_title("RMSE validasi per model")
    ax.set_ylabel("RMSE (USD)")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "validation_rmse.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_curve) + 1), loss_curve, color="#ED7D31")
    plt.title("Loss pelatihan ANN terpilih")
    plt.xlabel("Iterasi")
    plt.ylabel("Loss MSE (target dalam satuan $100.000)")
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    epochs = range(1, len(training_mse) + 1)
    plt.plot(epochs, training_mse, label="Data training", color="#4472C4")
    plt.plot(epochs, validation_mse, label="Data validation", color="#ED7D31")
    plt.title("Kurva MSE training dan validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (target dalam satuan $100.000)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_validation_mse.png", dpi=160)
    plt.close()

    actual_usd = y_test * TARGET_SCALE_USD
    predicted_usd = y_pred * TARGET_SCALE_USD
    low = float(min(actual_usd.min(), predicted_usd.min()))
    high = float(max(actual_usd.max(), predicted_usd.max()))
    plt.figure(figsize=(6, 6))
    plt.scatter(actual_usd, predicted_usd, alpha=0.35, s=12)
    plt.plot([low, high], [low, high], "--", color="red")
    plt.title("Nilai aktual dan prediksi (data testing)")
    plt.xlabel("Nilai aktual (USD)")
    plt.ylabel("Nilai prediksi (USD)")
    plt.tight_layout()
    plt.savefig(output_dir / "test_actual_vs_predicted.png", dpi=160)
    plt.close()


def run_experiment(output_dir: Path, seed: int = RANDOM_STATE) -> dict[str, Any]:
    """Fetch data, compare ANN configurations, and evaluate once on the test set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    housing = fetch_california_housing(as_frame=True)
    features = housing.data
    target = housing.target
    feature_summary = pd.DataFrame(
        {
            "minimum": features.min(),
            "median": features.median(),
            "maximum": features.max(),
        }
    ).to_dict(orient="index")
    target_quantiles = target.quantile([0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
    dataset_summary = {
        "samples": int(len(features)),
        "feature_count": int(features.shape[1]),
        "missing_feature_cells": int(features.isna().sum().sum()),
        "missing_target_values": int(target.isna().sum()),
        "feature_summary": feature_summary,
        "target_quantiles_usd": {
            str(quantile): float(value * TARGET_SCALE_USD)
            for quantile, value in target_quantiles.items()
        },
        "target_max_dataset_units": float(target.max()),
        "target_max_usd": float(target.max() * TARGET_SCALE_USD),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2), encoding="utf-8"
    )

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        features, target, test_size=0.15, random_state=seed
    )
    validation_fraction_of_train_val = 0.15 / 0.85
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_val,
        y_train_val,
        test_size=validation_fraction_of_train_val,
        random_state=seed,
    )

    validation_rows = []
    for model_name, config in ANN_CONFIGS.items():
        model = build_ann(
            config["hidden_layer_sizes"], config["normalize"], seed
        )
        model.fit(x_train, y_train)
        validation_rows.append(
            {
                "model": model_name,
                **regression_metrics(y_validation.to_numpy(), model.predict(x_validation)),
            }
        )

    dummy = DummyRegressor(strategy="mean")
    dummy.fit(x_train, y_train)
    validation_rows.append(
        {
            "model": "baseline_mean",
            **regression_metrics(
                y_validation.to_numpy(), dummy.predict(x_validation)
            ),
        }
    )
    validation_results = pd.DataFrame(validation_rows).sort_values("RMSE_USD")
    validation_results.to_csv(output_dir / "validation_metrics.csv", index=False)

    selected_ann_rows = validation_results[
        validation_results["model"].isin(ANN_CONFIGS)
    ]
    selected_name = str(selected_ann_rows.iloc[0]["model"])
    selected_config = ANN_CONFIGS[selected_name]

    training_mse, validation_mse = learning_curve_mse(
        selected_config["hidden_layer_sizes"],
        selected_config["normalize"],
        x_train,
        y_train,
        x_validation,
        y_validation,
        seed,
    )
    pd.DataFrame(
        {
            "epoch": range(1, len(training_mse) + 1),
            "training_mse": training_mse,
            "validation_mse": validation_mse,
        }
    ).to_csv(output_dir / "training_validation_curve.csv", index=False)

    x_final_train = pd.concat([x_train, x_validation])
    y_final_train = pd.concat([y_train, y_validation])
    final_model = build_ann(
        selected_config["hidden_layer_sizes"], selected_config["normalize"], seed
    )
    final_model.fit(x_final_train, y_final_train)

    test_predictions = final_model.predict(x_test)
    final_test_metrics = regression_metrics(y_test.to_numpy(), test_predictions)
    final_dummy = DummyRegressor(strategy="mean")
    final_dummy.fit(x_final_train, y_final_train)
    dummy_test_metrics = regression_metrics(
        y_test.to_numpy(), final_dummy.predict(x_test)
    )
    test_metrics = pd.DataFrame(
        [
            {"model": selected_name, **final_test_metrics},
            {"model": "baseline_mean", **dummy_test_metrics},
        ]
    )
    test_metrics.to_csv(output_dir / "test_metrics.csv", index=False)

    predictions = pd.DataFrame(
        {
            "nilai_aktual_usd": y_test.to_numpy() * TARGET_SCALE_USD,
            "nilai_prediksi_usd": test_predictions * TARGET_SCALE_USD,
            "galat_absolut_usd": (
                np.abs(y_test.to_numpy() - test_predictions) * TARGET_SCALE_USD
            ),
        },
        index=y_test.index,
    ).rename_axis("id_sampel")
    predictions.to_csv(output_dir / "test_predictions.csv")
    joblib.dump(final_model, output_dir / "best_model.joblib")

    final_regressor = (
        final_model.named_steps["mlp"]
        if isinstance(final_model, Pipeline)
        else final_model
    )
    make_plots(
        output_dir,
        validation_results,
        y_test.to_numpy(),
        test_predictions,
        final_regressor.loss_curve_,
        training_mse,
        validation_mse,
    )

    metadata = {
        "dataset": "California Housing",
        "dataset_source": "scikit-learn fetch_california_housing; original source: StatLib",
        "dataset_license": "CC BY 4.0 (as documented by scikit-learn)",
        "samples": int(len(features)),
        "features": list(features.columns),
        "target": "Median house value per California census block, in units of $100,000",
        "target_note": (
            "The maximum observed target is 5.00001 ($500,001); "
            "the dataset is top-coded at approximately $500,000."
        ),
        "split": {
            "train": int(len(x_train)),
            "validation": int(len(x_validation)),
            "test": int(len(x_test)),
            "seed": seed,
        },
        "selected_model": selected_name,
        "selected_architecture": list(selected_config["hidden_layer_sizes"]),
        "normalized_features": bool(selected_config["normalize"]),
        "activation": "ReLU",
        "optimizer": "Adam",
        "loss": "Mean squared error",
        "alpha": 1e-4,
        "batch_size": "auto",
        "learning_rate_init": 1e-3,
        "max_iter": 400,
        "actual_iterations": int(final_regressor.n_iter_),
        "learning_curve_epochs": len(training_mse),
        "final_test_metrics": final_test_metrics,
        "baseline_test_metrics": dummy_test_metrics,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def learning_curve_mse(
    hidden_layer_sizes: tuple[int, ...],
    normalize: bool,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    seed: int,
    epochs: int = 400,
) -> tuple[list[float], list[float]]:
    """Track training and validation MSE without using the held-out test set."""
    if normalize:
        scaler = StandardScaler()
        train_features = scaler.fit_transform(x_train)
        validation_features = scaler.transform(x_validation)
    else:
        train_features = x_train.to_numpy()
        validation_features = x_validation.to_numpy()

    regressor = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=epochs,
        early_stopping=False,
        random_state=seed,
    )
    train_target = y_train.to_numpy()
    validation_target = y_validation.to_numpy()
    training_mse = []
    validation_mse = []
    for _ in range(epochs):
        regressor.partial_fit(train_features, train_target)
        training_mse.append(
            float(mean_squared_error(train_target, regressor.predict(train_features)))
        )
        validation_mse.append(
            float(
                mean_squared_error(
                    validation_target, regressor.predict(validation_features)
                )
            )
        )
    return training_mse, validation_mse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate ANN models for California house values."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for metrics, plots, predictions, and the trained model.",
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_STATE, help="Random seed for data splits."
    )
    args = parser.parse_args()

    metadata = run_experiment(args.output_dir, args.seed)
    print(f"Model terpilih: {metadata['selected_model']}")
    print("Metrik pengujian (USD):")
    for name, value in metadata["final_test_metrics"].items():
        print(f"  {name}: {value:.4f}")
    print(f"Hasil eksperimen disimpan di: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
