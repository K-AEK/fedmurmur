"""A synthetic task shared by the examples: recognise one of six road surfaces."""

import numpy as np

from fedmurmur import models

CLASSES, FEATURES = 6, 12
_rng = np.random.default_rng(7)
_CENTRES = _rng.normal(0, 1, (CLASSES, 2, FEATURES))


def readings(count, rng, labels=None):
    """Each surface produces two kinds of vibration, so a linear model is not enough."""
    y = rng.choice(CLASSES if labels is None else labels, count)
    x = _CENTRES[y, rng.integers(2, size=count)] + rng.normal(0, 0.6, (count, FEATURES))
    return x, y


def fleet(size, rng, samples=80, classes_each=None):
    """Private data for each vehicle. With `classes_each`, vehicles see only some surfaces."""
    data = {}
    for i in range(size):
        labels = rng.choice(CLASSES, classes_each, replace=False) if classes_each else None
        data[f"car-{i:02d}"] = readings(samples, rng, labels)
    return data


def new_model(rng):
    return models.init_mlp([FEATURES, 24, CLASSES], rng)
