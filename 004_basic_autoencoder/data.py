# Task 1: Load MNIST, select two digit classes, normalize, and flatten into 784-vectors.

import numpy as np
from keras.datasets import mnist


def load_mnist_pair(classes=(5, 7), normalize=True):
    # Load full MNIST dataset
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Keep only samples belonging to the two selected classes
    train_mask = np.isin(y_train, classes)
    test_mask = np.isin(y_test, classes)
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    X_test, y_test = X_test[test_mask], y_test[test_mask]

    # Convert to float32 and optionally scale pixels from [0, 255] to [0, 1]
    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)
    if normalize:
        X_train /= 255.0
        X_test /= 255.0

    # Flatten 28x28 images into 784-vectors for the MLP
    X_train = np.reshape(X_train, (X_train.shape[0], -1))
    X_test = np.reshape(X_test, (X_test.shape[0], -1))

    return (X_train, y_train), (X_test, y_test)
