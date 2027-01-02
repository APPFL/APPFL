import numpy as np


def accuracy(y_true, y_pred):
    """Return the percentage of correct predictions.

    Labels have shape (N,) or (N, 1). Predictions are either a flat array
    of scores to round or an (N, C) array of class scores.
    """
    if len(y_pred.shape) == 1:
        y_pred = np.round(y_pred)
    else:
        y_pred = y_pred.argmax(axis=1)
    # Comparing (N, 1) with (N,) would compare every label to every prediction.
    y_true = np.asanyarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true[:, 0]
    if y_true.shape != y_pred.shape:
        raise ValueError("Expected one label per prediction")
    return 100 * np.sum(y_pred == y_true) / y_pred.shape[0]
