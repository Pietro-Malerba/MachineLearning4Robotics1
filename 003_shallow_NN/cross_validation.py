# K-fold cross-validation and selection of the number of hidden units h

import numpy as np
import tensorflow as tf
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split

import main as m


H_VALUES = [1, 2, 4, 8, 16, 32]
K_FOLDS = 5
RESTARTS = 3
EPOCHS = 100
BATCH_SIZE = 64
# Fraction of the dataset used (1.0 = all data; lower values only to speed up the experiments)
DATA_PERCENTAGE = 1.0
SEED = 42
# Weight of the relative spread in the selection score (bias/variance trade-off)
SPREAD_WEIGHT = 1.0


def main():
    tf.keras.utils.set_random_seed(SEED)
    x, y = m.load_data(DATA_PERCENTAGE, SEED)

    # Hold out a final test set, never used during model selection
    all_indices = np.arange(len(x))
    development_idx, final_test_idx = train_test_split(all_indices, test_size=0.2, random_state=SEED)
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)

    statistics = []
    histories = {}

    print("=" * 78)
    print("K-FOLD CROSS-VALIDATION")
    print("=" * 78)
    print(f"Dataset: {len(x):,} samples ({DATA_PERCENTAGE:.1%}) | folds: {K_FOLDS} | restarts/fold: {RESTARTS} | epochs: {EPOCHS}")

    # Loop 1: values of h
    for hidden_units in H_VALUES:
        fold_mse = []
        histories[hidden_units] = []
        print(f"\nHidden units: h={hidden_units}")

        # Loop 2: folds
        fold = 0
        for train_pos, test_pos in kfold.split(development_idx):
            fold = fold + 1
            train_idx = development_idx[train_pos]
            test_idx = development_idx[test_pos]
            x_train, y_train, x_test, y_test, _, _, _ = m.scale_data(x, y, train_idx, test_idx, test_idx)

            # Loop 3: restarts (best restart chosen on training MSE, not on the fold test set)
            best, results = m.train_with_restarts(
                x_train, y_train, x_test, y_test, hidden_units,
                RESTARTS, EPOCHS, BATCH_SIZE,
                seed=SEED + fold * 1000 + hidden_units,
            )
            # Quality estimate of this fold = test MSE of the best restart
            fold_mse.append(best["mse"])
            histories[hidden_units].append(results)
            print(f"  Fold {fold}/{K_FOLDS}: best restart {best['restart']} -> fold test MSE = {best['mse']:.6f}")

        # Statistics on the k estimates: median and interquartile range
        lower, typical, upper = np.percentile(fold_mse, [25, 50, 75])
        # Relative spread (log-scale reasoning); eps avoids division by zero if the median is 0
        relative_iqr = (upper - lower) / max(typical, np.finfo(float).eps)
        # Two criteria combined: low typical error and narrow relative range
        score = typical * (1 + SPREAD_WEIGHT * relative_iqr)
        statistics.append([hidden_units, typical, lower, upper, relative_iqr, score])
        print(f"  Summary: median = {typical:.6f} | IQR = [{lower:.6f}, {upper:.6f}] | relative IQR = {relative_iqr:.3f}")

    # Select h with the lowest score
    selected = statistics[0]
    for row in statistics:
        if row[5] < selected[5]:
            selected = row
    selected_h = selected[0]

    print("\n" + "=" * 78)
    print("MODEL SELECTION SUMMARY")
    print("=" * 78)
    print(f"{'h':>5} {'median MSE':>15} {'IQR':>25} {'rel. IQR':>12} {'score':>15}")
    print("-" * 78)
    for h, typical, lower, upper, relative_iqr, score in statistics:
        marker = ""
        if h == selected_h:
            marker = "  <-- selected"
        print(f"{h:>5} {typical:>15.6f} [{lower:.6f}, {upper:.6f}] {relative_iqr:>12.3f} {score:>15.6f}{marker}")

    # Explanation of the choice (bias/variance dilemma)
    print(f"\nSelected h = {selected_h} with score = median MSE * (1 + relative IQR).")
    print("The median measures the typical error (bias), the relative IQR measures how stable")
    print("the error is across folds (variance / generalisation). Using the relative IQR instead")
    print("of the absolute one compares spreads on a log scale, since larger errors tend to vary more.")
    print("A small h underfits (high median); a large h may give a low median but a wider spread.")

    # Final model: retrain the selected h on the development set and test on the held-out set
    final_train_idx, final_validation_idx = train_test_split(development_idx, test_size=0.2, random_state=SEED)
    x_train, y_train, x_validation, y_validation, x_test, y_test, y_scaler = m.scale_data(
        x, y, final_train_idx, final_validation_idx, final_test_idx
    )
    print(f"\nFinal training with h = {selected_h}")
    best, _ = m.train_with_restarts(
        x_train, y_train, x_validation, y_validation, selected_h,
        RESTARTS, EPOCHS, BATCH_SIZE, seed=SEED,
    )
    final_test_mse = float(best["model"].evaluate(x_test, y_test, verbose=0))
    predictions = best["model"].predict(x_test, verbose=0)
    final_original_mse = np.mean((y_scaler.inverse_transform(predictions) - y[final_test_idx]) ** 2)

    print("\nFINAL INDEPENDENT TEST")
    print(f"Selected h: {selected_h}")
    print(f"Test MSE (scaled targets):   {final_test_mse:.6f}")
    print(f"Test MSE (original targets): {final_original_mse:.3e}")

    # Plot: for the selected h, the fold where restarts differ the most (good vs bad minimum)
    chosen_fold = 0
    largest_gap = -1.0
    for i in range(K_FOLDS):
        train_values = []
        for result in histories[selected_h][i]:
            train_values.append(result["train_mse"])
        gap = max(train_values) - min(train_values)
        if gap > largest_gap:
            largest_gap = gap
            chosen_fold = i
    m.plot_histories(histories[selected_h][chosen_fold], f"Restarts for h={selected_h}, fold {chosen_fold + 1}")

    return statistics, histories


if __name__ == "__main__":
    main()
