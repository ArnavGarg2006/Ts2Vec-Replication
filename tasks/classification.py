"""Stage 2 for classification: freeze the encoder, pool, fit a classifier.

Instance-level representations are obtained by max pooling the timestamp-level
representations over the whole series (Sec. 3.1), then an SVM with an RBF
kernel is trained on top of them.
"""

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize

from . import _eval_protocols as eval_protocols


def eval_classification(
    model,
    train_data,
    train_labels,
    test_data,
    test_labels,
    eval_protocol="svm",
):
    """Encode, fit the downstream classifier, and score it.

    Returns:
        out: dict with the frozen train/test representations.
        eval_res: dict with 'acc' (test accuracy) and 'auprc'.
    """
    assert train_labels.ndim in (1, 2)

    train_repr = model.encode(train_data, encoding_window="full_series")
    test_repr = model.encode(test_data, encoding_window="full_series")

    if eval_protocol == "linear":
        fit_clf = eval_protocols.fit_lr
    elif eval_protocol == "svm":
        fit_clf = eval_protocols.fit_svm
    elif eval_protocol == "knn":
        fit_clf = eval_protocols.fit_knn
    else:
        raise ValueError(f"unknown evaluation protocol: {eval_protocol}")

    def merge_dim01(array):
        return array.reshape(array.shape[0] * array.shape[1], *array.shape[2:])

    if train_labels.ndim == 2:
        train_repr = merge_dim01(train_repr)
        train_labels = merge_dim01(train_labels)
        test_repr = merge_dim01(test_repr)
        test_labels = merge_dim01(test_labels)

    clf = fit_clf(train_repr, train_labels)

    acc = clf.score(test_repr, test_labels)
    if eval_protocol == "linear":
        y_score = clf.predict_proba(test_repr)
    else:
        y_score = clf.decision_function(test_repr)

    n_classes = int(train_labels.max()) + 1
    test_labels_onehot = label_binarize(test_labels, classes=np.arange(n_classes))
    if test_labels_onehot.shape[1] == 1:  # binary task: AP of the positive class
        pos_score = y_score if y_score.ndim == 1 else y_score[:, 1]
        auprc = average_precision_score(test_labels_onehot.ravel(), pos_score)
    else:
        auprc = average_precision_score(test_labels_onehot, y_score)

    out = {"train_repr": train_repr, "test_repr": test_repr}
    eval_res = {"acc": acc, "auprc": auprc}
    return out, eval_res
