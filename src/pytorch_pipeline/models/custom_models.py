"""Five CNN architectures, same as the Keras version."""
from torch import nn


def he_init(layer):
    """He uniform weights and zero bias, as in Keras."""
    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    nn.init.zeros_(layer.bias)
    return layer


def build_cnn(filters, batch_norm=False, dense_units=None):
    """Conv blocks, optional dense head and one output (logit)."""
    layers, channels = [], 3
    for f in filters:
        layers += [he_init(nn.Conv2d(channels, f, 3, padding=1)), nn.ReLU()]
        if batch_norm:
            layers.append(nn.BatchNorm2d(f, eps=1e-3, momentum=0.01))  # Keras defaults
        layers.append(nn.MaxPool2d(2))
        channels = f
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]  # global average pooling
    if dense_units:
        layers += [he_init(nn.Linear(channels, dense_units)), nn.ReLU(), nn.Dropout(0.4)]
        channels = dense_units
    output = nn.Linear(channels, 1)  # sigmoid is applied by the loss
    nn.init.xavier_uniform_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(*layers, output)


def get_models():
    """Return {name: model} for the five architectures."""
    return {
        "M1_baseline": build_cnn([32, 64, 128]),
        "M2_dense": build_cnn([32, 64, 128], dense_units=64),
        "M3_batchnorm": build_cnn([32, 64, 128], batch_norm=True),
        "M4_bn_dense": build_cnn([32, 64, 128], batch_norm=True, dense_units=128),
        "M5_deeper": build_cnn([32, 64, 128, 256], batch_norm=True),
    }