# Entrypoint for running the MNIST basic autoencoder assignment.

import matplotlib.pyplot as plt
import numpy as np

from autoencoder import train_autoencoder
from data import load_mnist_pair
from masking import apply_masks

# Parametric two-class selection (any two digits from 0..9)
CLASSES = (5, 7)

# Set which task(s) to run: 2, 3, or "all"
TASK_TO_RUN = 3

# Task 2 hyperparameters
TASK2_LR = 1e-3
TASK2_EPOCHS = 50
TASK2_BATCH_SIZE = 64
TASK2_TARGET_MSE = 0.07
TASK2_MAX_TRIALS = 5

# Task 3 hyperparameters
TASK3_HIDDEN_UNITS = 128
TASK3_LR = 1e-3
TASK3_EPOCHS = 40
TASK3_BATCH_SIZE = 64
TASK3_MASK_VALUE = 1.0

# Matched coverage levels (~14% to ~86% of 784 pixels) across mask types
COVERAGE_LEVELS = [
    ("14%", 4, (11, 10)),
    ("29%", 8, (15, 15)),
    ("43%", 12, (18, 19)),
    ("57%", 16, (21, 21)),
    ("71%", 20, (24, 23)),
    ("86%", 24, (26, 26)),
]


def plot_embeddings(embeddings, y_test, classes, test_mse, save_path):
    # Plot 2D hidden-layer outputs colored by true digit class
    plt.figure(figsize=(7, 6))
    for digit in classes:
        mask = y_test == digit
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            label=f"Digit {digit}",
            alpha=0.65,
            s=16,
        )

    plt.xlabel("Hidden unit 1")
    plt.ylabel("Hidden unit 2")
    plt.title(f"2D Autoencoder Embedding for Digits {classes[0]} vs {classes[1]} (Test MSE: {test_mse:.4f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_task2(X_train, X_test, y_test, classes):
    print("\n--- Task 2: 2D Embedding Autoencoder ---")
    encoder, full_model, train_mse = train_autoencoder(
        X_train,
        encoded_size=2,
        learning_rate=TASK2_LR,
        epochs=TASK2_EPOCHS,
        batch_size=TASK2_BATCH_SIZE,
        target_mse=TASK2_TARGET_MSE,
        max_trials=TASK2_MAX_TRIALS,
    )

    test_mse = full_model.evaluate(X_test, X_test, verbose=0)
    print(f"Best train MSE: {train_mse:.5f} | Test MSE: {test_mse:.5f}")

    embeddings = encoder.predict(X_test, verbose=0)
    plot_path = f"embedding_{classes[0]}_{classes[1]}.png"
    plot_embeddings(embeddings, y_test, classes, test_mse, plot_path)
    print(f"Saved embedding plot to {plot_path}")


def _evaluate_mask_condition(model, X_test, y_test, classes, mask_type, fixed_size, seed):
    # Generate masked test set and compute overall + per-class MSE
    X_masked = apply_masks(
        X_test,
        mask_type=mask_type,
        fixed_size=fixed_size,
        mask_value=TASK3_MASK_VALUE,
        seed=seed,
    )
    X_pred = model.predict(X_masked, verbose=0)
    sample_mse = np.mean((X_pred - X_test) ** 2, axis=1)

    overall_mse = float(np.mean(sample_mse))
    class_mse = {c: float(np.mean(sample_mse[y_test == c])) for c in classes}
    return overall_mse, class_mse, X_masked, X_pred


def plot_task3_examples(model, X_test, y_test, classes, save_path):
    # Show Masked | Reconstructed | Original for one sample per class and mask type
    sample_indices = [int(np.where(y_test == c)[0][0]) for c in classes]
    configs = [
        ("Horizontal (8 rows)", "horizontal", 8),
        ("Vertical (8 cols)", "vertical", 8),
        ("Patch (15x15)", "patch", (15, 15)),
    ]

    fig, axes = plt.subplots(len(configs), len(classes) * 3, figsize=(11, 5.5))
    for row, (label, mtype, size) in enumerate(configs):
        for c_idx, idx in enumerate(sample_indices):
            orig = X_test[idx : idx + 1]
            masked = apply_masks(
                orig,
                mask_type=mtype,
                fixed_size=size,
                mask_value=TASK3_MASK_VALUE,
                seed=100 + row * 10 + c_idx,
            )
            recon = np.clip(model.predict(masked, verbose=0), 0.0, 1.0)
            mse = float(np.mean((recon - orig) ** 2))

            panels = [
                (masked, f"Masked ({classes[c_idx]})"),
                (recon, f"Recon ({mse:.3f})"),
                (orig, "Original"),
            ]
            for p_idx, (img, title) in enumerate(panels):
                ax = axes[row, c_idx * 3 + p_idx]
                ax.imshow(np.reshape(img, (28, 28)), cmap="gray_r", vmin=0.0, vmax=1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0 or p_idx == 1:
                    ax.set_title(title, fontsize=9)
                if c_idx == 0 and p_idx == 0:
                    ax.set_ylabel(label, fontsize=9)

    plt.suptitle(f"Task 3 Restorations ({classes[0]} vs {classes[1]})", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_task3_sweep(model, X_test, y_test, classes, results, save_path):
    # Top rows: visual degradation across coverage levels; Bottom: MSE curves
    sample_indices = [int(np.where(y_test == c)[0][0]) for c in classes]
    n_levels = len(COVERAGE_LEVELS)

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, n_levels, height_ratios=[1, 1, 1.5])

    # Show patch masking sweep visually for one sample of each class
    for c_row, idx in enumerate(sample_indices):
        orig = X_test[idx : idx + 1]
        for col, (pct_label, _, patch_size) in enumerate(COVERAGE_LEVELS):
            masked = apply_masks(
                orig,
                mask_type="patch",
                fixed_size=patch_size,
                mask_value=TASK3_MASK_VALUE,
                seed=200 + col,
            )
            recon = np.clip(model.predict(masked, verbose=0), 0.0, 1.0)
            mse = float(np.mean((recon - orig) ** 2))

            # Stack masked (top) and reconstructed (bottom) side by side in one image
            pair_img = np.hstack([np.reshape(masked, (28, 28)), np.reshape(recon, (28, 28))])
            ax = fig.add_subplot(gs[c_row, col])
            ax.imshow(pair_img, cmap="gray_r", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{pct_label} | MSE={mse:.3f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Digit {classes[c_row]}\n(Mask | Recon)", fontsize=8)

    # Bottom left: MSE by mask type across coverage levels
    pct_values = [int(pct.rstrip("%")) for pct, _, _ in COVERAGE_LEVELS]
    ax_type = fig.add_subplot(gs[2, : n_levels // 2])
    for mtype in ("horizontal", "vertical", "patch"):
        ys = [results[mtype][i]["overall"] for i in range(n_levels)]
        ax_type.plot(pct_values, ys, marker="o", label=mtype.capitalize())
    ax_type.set_xlabel("Masked pixels (%)")
    ax_type.set_ylabel("Mean Test MSE")
    ax_type.set_title("Test MSE by Mask Type")
    ax_type.legend()
    ax_type.grid(True, alpha=0.3)

    # Bottom right: MSE by digit class (averaged over the 3 mask types)
    ax_cls = fig.add_subplot(gs[2, n_levels // 2 :])
    for c in classes:
        ys = [
            np.mean([results[mtype][i]["per_class"][c] for mtype in ("horizontal", "vertical", "patch")])
            for i in range(n_levels)
        ]
        ax_cls.plot(pct_values, ys, marker="s", label=f"Digit {c}")
    ax_cls.set_xlabel("Masked pixels (%)")
    ax_cls.set_ylabel("Mean Test MSE")
    ax_cls.set_title("Test MSE by Digit Class (Avg over Mask Types)")
    ax_cls.legend()
    ax_cls.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_task3(X_train, X_test, y_test, classes):
    print("\n--- Task 3: Masked Image Restoration Autoencoder ---")

    # Build augmented masked training set (2x) covering all mask types, positions, and sizes
    X_train_targets = np.concatenate([X_train, X_train], axis=0)
    X_train_masked = np.concatenate(
        [
            apply_masks(X_train, mask_type="mixed", min_frac=0.10, max_frac=0.65, mask_value=TASK3_MASK_VALUE, seed=1),
            apply_masks(X_train, mask_type="mixed", min_frac=0.10, max_frac=0.65, mask_value=TASK3_MASK_VALUE, seed=2),
        ],
        axis=0,
    )

    _, model, train_mse = train_autoencoder(
        X_train_masked,
        X_target=X_train_targets,
        encoded_size=TASK3_HIDDEN_UNITS,
        learning_rate=TASK3_LR,
        epochs=TASK3_EPOCHS,
        batch_size=TASK3_BATCH_SIZE,
        target_mse=0.03,
        max_trials=2,
    )
    print(f"Trained restoration model (hidden={TASK3_HIDDEN_UNITS}) | Train MSE: {train_mse:.5f}")

    # Evaluate across mask types and coverage levels
    results = {"horizontal": [], "vertical": [], "patch": []}
    print("\nMask % | Type       | Overall MSE | " + " | ".join(f"Digit {c}" for c in classes))
    print("-" * 62)

    for idx, (pct_label, stripe_size, patch_size) in enumerate(COVERAGE_LEVELS):
        for mtype, size in (("horizontal", stripe_size), ("vertical", stripe_size), ("patch", patch_size)):
            overall, per_class, _, _ = _evaluate_mask_condition(
                model, X_test, y_test, classes, mtype, size, seed=300 + idx
            )
            results[mtype].append({"overall": overall, "per_class": per_class})
            cls_str = " | ".join(f"{per_class[c]:.5f}" for c in classes)
            print(f"{pct_label:<6} | {mtype:<10} | {overall:<11.5f} | {cls_str}")

    examples_path = f"task3_examples_{classes[0]}_{classes[1]}.png"
    sweep_path = f"task3_mask_sweep_{classes[0]}_{classes[1]}.png"
    plot_task3_examples(model, X_test, y_test, classes, examples_path)
    plot_task3_sweep(model, X_test, y_test, classes, results, sweep_path)
    print(f"\nSaved visual examples to {examples_path}")
    print(f"Saved mask sweep plot to {sweep_path}")


def main():
    # Task 1: Load and preprocess data
    (X_train, y_train), (X_test, y_test) = load_mnist_pair(classes=CLASSES)
    print(f"Classes: {CLASSES} | Train: {X_train.shape} | Test: {X_test.shape}")

    if TASK_TO_RUN in (2, "all"):
        run_task2(X_train, X_test, y_test, CLASSES)
    if TASK_TO_RUN in (3, "all"):
        run_task3(X_train, X_test, y_test, CLASSES)


if __name__ == "__main__":
    main()
