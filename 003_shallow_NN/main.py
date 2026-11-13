import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras import Sequential, Input
from keras.layers import Dense
from keras.optimizers import Adam


def load_data(data_percentage=1.0, seed=42):
    # Load the data: first 16 columns are the inputs X, last 2 columns are the targets Y
    if data_percentage <= 0 or data_percentage > 1:
        raise ValueError("data_percentage must be between 0 and 1.")

    data_path = Path(__file__).parent / "dataset" / "data.txt"
    # The file is space-separated, so we use a whitespace separator
    data = pd.read_csv(data_path, sep=r"\s+", header=None)

    # Optionally use only a random fraction of the data (faster experiments)
    if data_percentage < 1:
        data = data.sample(frac=data_percentage, random_state=seed)

    data = data.to_numpy()
    X = data[:, :16]
    Y = data[:, 16:]
    return X, Y


def scale_data(X, Y, train_indices, validation_indices, test_indices):
    # Min-Max scaling fitted only on the training set (no information leak)
    x_scaler = MinMaxScaler()
    # Targets in [0.1, 0.9]: not required with a linear output, but harmless
    y_scaler = MinMaxScaler(feature_range=(0.1, 0.9))
    x_scaler.fit(X[train_indices])
    y_scaler.fit(Y[train_indices])

    X_train = x_scaler.transform(X[train_indices])
    Y_train = y_scaler.transform(Y[train_indices])
    X_validation = x_scaler.transform(X[validation_indices])
    Y_validation = y_scaler.transform(Y[validation_indices])
    X_test = x_scaler.transform(X[test_indices])
    Y_test = y_scaler.transform(Y[test_indices])
    return X_train, Y_train, X_validation, Y_validation, X_test, Y_test, y_scaler


def build_model(h, learning_rate=0.001):
    # Shallow network: 16 inputs -> h hidden units -> 2 linear outputs
    model = Sequential([
        Input(shape=(16,)),
        Dense(h, activation="relu"),
        Dense(2, activation="linear"),
    ])
    # Only the MSE loss: evaluate() then returns a single number
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mean_squared_error")
    return model


def train_with_restarts(X_train, Y_train, X_validation, Y_validation, h, restarts=3, epochs=100, batch_size=64, seed=42, learning_rate=0.001):
    # Multi-start: train several fresh models and keep the one with the lowest training MSE
    # The validation data are only monitored (and evaluated), never used to choose the restart
    results = []
    for restart in range(restarts):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed + restart)
        model = build_model(h, learning_rate=learning_rate)
        history = model.fit(
            X_train,
            Y_train,
            validation_data=(X_validation, Y_validation),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
        )
        train_mse = float(model.evaluate(X_train, Y_train, verbose=0))
        validation_mse = float(model.evaluate(X_validation, Y_validation, verbose=0))
        print(f"    restart {restart + 1}: train MSE = {train_mse:.6f} | validation MSE = {validation_mse:.6f}")
        results.append({
            "model": model,
            "history": history.history,
            "train_mse": train_mse,
            "mse": validation_mse,
            "restart": restart + 1,
        })

    # Best restart = best minimum reached by the optimiser (lowest training MSE)
    best = results[0]
    for result in results:
        if result["train_mse"] < best["train_mse"]:
            best = result
    return best, results


def plot_histories(results, title="Loss history of all restarts"):
    # Plot all restarts, highlighting the best (good minimum) and the worst (bad minimum)
    best = results[0]
    worst = results[0]
    for result in results:
        if result["train_mse"] < best["train_mse"]:
            best = result
        if result["train_mse"] > worst["train_mse"]:
            worst = result

    for result in results:
        if result is best:
            color = "green"
            label = f"restart {result['restart']} (best, MSE={result['train_mse']:.2e})"
        elif result is worst:
            color = "red"
            label = f"restart {result['restart']} (worst, MSE={result['train_mse']:.2e})"
        else:
            color = "gray"
            label = f"restart {result['restart']}"
        plt.plot(result["history"]["loss"], color=color, linestyle="-", label=label + " training")
        plt.plot(result["history"]["val_loss"], color=color, linestyle="--", alpha=0.6)

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (log scale) - solid: training, dashed: validation")
    plt.title(title)
    plt.legend()
    plt.show()


def train_final_model(data_percentage=1.0, restarts=5, epochs=100, seed=42, learning_rate=0.001, h=10):
    # 1) Load data
    X, Y = load_data(data_percentage, seed)

    # 2) Simple cross-validation: hold out a test set (20%), then a validation set (20% of total)
    indices = np.arange(len(X))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=seed)
    train_indices, validation_indices = train_test_split(train_indices, test_size=0.25, random_state=seed)

    # 3) Prepare (normalise) the data
    X_train, Y_train, X_validation, Y_validation, X_test, Y_test, y_scaler = scale_data(
        X, Y, train_indices, validation_indices, test_indices
    )

    # 4) Multi-start training
    print(f"TASK 2 - h = {h}, restarts = {restarts}, epochs = {epochs}")
    best, results = train_with_restarts(
        X_train, Y_train, X_validation, Y_validation, h, restarts, epochs,
        seed=seed, learning_rate=learning_rate
    )

    # 5) Final test on the held-out test set (used only here)
    test_mse = float(best["model"].evaluate(X_test, Y_test, verbose=0))
    predictions = best["model"].predict(X_test, verbose=0)
    original_mse = np.mean((y_scaler.inverse_transform(predictions) - Y[test_indices]) ** 2)

    print(f"\nBest restart: {best['restart']}")
    print(f"Test MSE (scaled targets): {test_mse:.6f}")
    print(f"Test MSE (original targets): {original_mse:.3e}")

    # 6) Loss histories: good vs bad minima
    plot_histories(results, f"Loss history of all restarts (h={h})")


if __name__ == "__main__":
    train_final_model(data_percentage=1.0)
