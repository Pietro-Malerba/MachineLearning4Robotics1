# Autoencoder used for the MNIST reconstruction tasks.

from keras.initializers import RandomUniform
from keras.layers import Dense, Input
from keras.models import Model
from keras.optimizers import Adam


def build_autoencoder(input_size=784, encoded_size=2, learning_rate=1e-3):
    layer_0 = Input(shape=(input_size,))
    layer_1 = Dense(
        encoded_size,
        activation="sigmoid",
        kernel_initializer=RandomUniform(minval=-0.7, maxval=0.7),
    )(layer_0)
    layer_2 = Dense(input_size, activation="linear")(layer_1)

    # Keep a model that returns just the compressed representation.
    encoder = Model(inputs=layer_0, outputs=layer_1)
    full_model = Model(inputs=layer_0, outputs=layer_2)

    full_model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mse")
    return encoder, full_model


def train_autoencoder(
    X_input,
    X_target=None,
    encoded_size=2,
    learning_rate=1e-3,
    epochs=50,
    batch_size=64,
    target_mse=0.07,
    max_trials=5,
):
    if X_target is None:
        X_target = X_input

    input_size = X_input.shape[1]
    best_encoder = None
    best_model = None
    best_mse = float("inf")

    # Try a few initializations in case one gets stuck in a poor minimum.
    for trial in range(1, max_trials + 1):
        encoder, full_model = build_autoencoder(
            input_size=input_size,
            encoded_size=encoded_size,
            learning_rate=learning_rate,
        )
        history = full_model.fit(
            X_input,
            X_target,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            verbose=0,
        )
        final_mse = history.history["loss"][-1]
        print(f"Trial {trial}/{max_trials} - final train MSE: {final_mse:.5f}")

        if final_mse < best_mse:
            best_mse = final_mse
            best_encoder = encoder
            best_model = full_model

        if final_mse < target_mse:
            break

    return best_encoder, best_model, best_mse
