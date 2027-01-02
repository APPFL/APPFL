# 🎯 Metric Functions
This directory contains the metric functions used in common machine learning tasks, such as [accuracy](./acc.py), and [mean absolute error](./mae.py). For specific ML task, user can define their own metric function in a similar way by creating a function which takes `y_true` and `y_pred` as the inputs. Specifically, `y_true` is an $N\times d_1$ `numpy.array` where $N$ is the number of samples and $d_1$ is the size of the label, and `y_pred` is an $N\times d_2$ `numpy.array` where $d_2$ is the size of the model output.

For image classification with $c$ classes, the model produces logits of shape $(N, c)$.
The class labels can have shape $(N,)$ or $(N, 1)$. For a single column,
use its values as a one-dimensional array before comparing them with the
predicted classes. Otherwise NumPy broadcasts the comparison to an $N \times N$ array.

```python
import numpy as np


def accuracy(y_true, y_pred):
    y_pred = y_pred.argmax(axis=1)
    y_true = np.asanyarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true[:, 0]
    if y_true.shape != y_pred.shape:
        raise ValueError("Expected one label per prediction")
    return 100 * np.sum(y_pred == y_true) / y_pred.shape[0]
```

The [F1 example](./f1score.py) accepts the same single-label shapes and
returns a score between 0 and 1. For labels `[0, 0, 0, 0, 1]` and five
predictions of class 0, `f1_micro` gives 4/5. The default `f1score`
uses the macro average of the two class scores, (8/9 + 0)/2 = 4/9.
