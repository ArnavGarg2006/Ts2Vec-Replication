"""Downstream classifiers/regressors fitted on top of frozen representations."""

import os

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# GridSearchCV parallelism. The UCR splits here are tiny, so 1 process is both
# faster and fully deterministic; override with SVM_N_JOBS if you want more.
SVM_N_JOBS = int(os.environ.get("SVM_N_JOBS", "1"))


def fit_svm(features, y, MAX_SAMPLES=10000):
    """SVM protocol of the paper (Appendix C.4).

    RBF-kernel SVM on the instance-level representations, with the penalty C
    grid-searched by 5-fold CV over {10^i : i in [-4, 4]} U {inf}. Splits that
    are too small for a meaningful CV fall back to a single C=inf fit, which is
    what the reference implementation does.
    """
    nb_classes = np.unique(y, return_counts=True)[1].shape[0]
    train_size = features.shape[0]

    svm = SVC(C=np.inf, gamma="scale")
    if train_size // nb_classes < 5 or train_size < 50:
        return svm.fit(features, y)

    grid_search = GridSearchCV(
        svm,
        {
            "C": [
                0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, np.inf
            ],
            "kernel": ["rbf"],
            "degree": [3],
            "gamma": ["scale"],
            "coef0": [0],
            "shrinking": [True],
            # `probability` is left at its default (False); passing it
            # explicitly triggers a deprecation warning from sklearn >= 1.9 and
            # it is unused here - the protocol scores decision_function.
            "tol": [0.001],
            "cache_size": [200],
            "class_weight": [None],
            "verbose": [False],
            "max_iter": [10000000],
            "decision_function_shape": ["ovr"],
            "random_state": [None],
        },
        cv=5,
        n_jobs=SVM_N_JOBS,
    )
    # Cap the search cost on very large training sets.
    if train_size > MAX_SAMPLES:
        split = train_test_split(
            features, y, train_size=MAX_SAMPLES, random_state=0, stratify=y
        )
        features = split[0]
        y = split[2]

    grid_search.fit(features, y)
    return grid_search.best_estimator_


def fit_lr(features, y, MAX_SAMPLES=100000):
    """Logistic-regression protocol (used with --eval-protocol linear)."""
    if features.shape[0] > MAX_SAMPLES:
        split = train_test_split(
            features, y, train_size=MAX_SAMPLES, random_state=0, stratify=y
        )
        features = split[0]
        y = split[2]

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(random_state=3407, max_iter=1000000),
    )
    return pipe.fit(features, y)


def fit_knn(features, y):
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(n_neighbors=1).fit(features, y)


def fit_ridge(train_features, train_y, valid_features, valid_y, MAX_SAMPLES=100000):
    """Ridge protocol for forecasting (Appendix C.4): alpha picked on valid."""
    alphas = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    if train_features.shape[0] > MAX_SAMPLES:
        idx = np.random.choice(train_features.shape[0], MAX_SAMPLES, replace=False)
        train_features = train_features[idx]
        train_y = train_y[idx]
    if valid_features.shape[0] > MAX_SAMPLES:
        idx = np.random.choice(valid_features.shape[0], MAX_SAMPLES, replace=False)
        valid_features = valid_features[idx]
        valid_y = valid_y[idx]

    valid_results = []
    for alpha in alphas:
        lr = Ridge(alpha=alpha).fit(train_features, train_y)
        valid_pred = lr.predict(valid_features)
        score = np.sqrt(((valid_pred - valid_y) ** 2).mean()) + np.abs(
            valid_pred - valid_y
        ).mean()
        valid_results.append(score)
    best_alpha = alphas[np.argmin(valid_results)]
    return Ridge(alpha=best_alpha).fit(train_features, train_y)
