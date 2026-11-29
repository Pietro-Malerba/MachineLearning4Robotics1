# Load and prepare the MNIST digits

import numpy as np
from keras.datasets import mnist


def load_mnist_pair(classes=(5, 7), normalize=True):
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    train_mask = np.isin(y_train, classes)
    test_mask = np.isin(y_test, classes)
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    X_test, y_test = X_test[test_mask], y_test[test_mask]

    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)
    if normalize:
        X_train /= 255.0
        X_test /= 255.0

    # One flat vector per image
    X_train = np.reshape(X_train, (X_train.shape[0], -1))
    X_test = np.reshape(X_test, (X_test.shape[0], -1))

    return (X_train, y_train), (X_test, y_test)
