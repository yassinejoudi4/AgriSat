"""Five CNN architectures of increasing complexity for binary classification."""
import keras
from keras import layers


def build_cnn(name, filters, batch_norm=False, dense_units=None,
              input_shape=(64, 64, 3)):
    """Build a CNN from Conv blocks, an optional dense head and a sigmoid output."""
    model = keras.Sequential(name=name)
    model.add(keras.Input(shape=input_shape))

    # Feature extractor: Conv -> (BatchNorm) -> MaxPool
    for f in filters:
        model.add(layers.Conv2D(f, 3, padding="same", activation="relu",
                                kernel_initializer="he_uniform"))
        if batch_norm:
            model.add(layers.BatchNormalization())  # stabilizes training
        model.add(layers.MaxPooling2D())            # halves height and width

    model.add(layers.GlobalAveragePooling2D())      # one value per feature map

    # Optional dense head with dropout against overfitting
    if dense_units:
        model.add(layers.Dense(dense_units, activation="relu",
                               kernel_initializer="he_uniform"))
        model.add(layers.Dropout(0.4))

    model.add(layers.Dense(1, activation="sigmoid"))  # probability of "agri"
    return model


def get_models():
    """Return the five models to compare."""
    return [
        build_cnn("M1_baseline", [32, 64, 128]),
        build_cnn("M2_dense", [32, 64, 128], dense_units=64),
        build_cnn("M3_batchnorm", [32, 64, 128], batch_norm=True),
        build_cnn("M4_bn_dense", [32, 64, 128], batch_norm=True, dense_units=128),
        build_cnn("M5_deeper", [32, 64, 128, 256], batch_norm=True),
    ]


if __name__ == "__main__":
    # Quick check: layers and parameters of each model
    for m in get_models():
        print(f"{m.name}: {len(m.layers)} layers, {m.count_params():,} params")