"""AutoTS2Vec: hand it data, get a trained encoder and the right downstream result.

    model = AutoTS2Vec()
    model.fit(X_train, y_train)          # profiles, configures, trains
    print(model.report())
    result = model.evaluate(X_test, y_test, X_train=X_train, y_train=y_train)

Stage 1 stays fully unsupervised. Labels are used only to describe the task and
to fit the downstream head after the encoder is frozen; no encoder
hyper-parameter is chosen using labels, and the test split is never touched
during profiling, configuration or training.

The training loop itself is *not* reimplemented here - this class composes the
`TS2Vec` core that the replication verified, swapping in the extended encoder.
That way the auto path and the paper path can never silently diverge.
"""

import time

import numpy as np
import torch

from models.enhanced_encoder import EnhancedTSEncoder
from ts2vec import TS2Vec

from .config import derive_config
from .metrics import format_report, representation_report
from .profiler import profile_dataset


class AutoTS2Vec:
    def __init__(self, device="cpu", seed=42, enable_extensions=False,
                 paper_defaults=False, verbose=True, config_overrides=None,
                 zoo=None, transfer="auto"):
        """
        Args:
            enable_extensions: opt in to the experimental architectural
                extensions (variable attention, time embedding, adaptive mask).
                Off by default because the measured ablation does not support
                them - see `derive_config` for the numbers.
            zoo: optional ModelZoo for cross-dataset transfer.
            transfer: 'auto' uses a zoo donor when one is similar enough,
                'off' always trains from scratch, 'zero-shot' uses the donor
                without any training at all.
        """
        self.device = device
        self.seed = seed
        self.enable_extensions = enable_extensions
        self.paper_defaults = paper_defaults
        self.verbose = verbose
        self.config_overrides = config_overrides or {}
        self.zoo = zoo
        self.transfer = transfer

        self.profile = None
        self.config = None
        self.core = None          # the TS2Vec instance doing the real work
        self.loss_log = []
        self.train_time = None
        self.transfer_info = None
        self._scaler = None
        self._clf = None

    # ---------------------------------------------------------------- utils
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    @property
    def _net(self):
        return self.core._net if self.core else None

    def _prepare(self, X, fit_scaler=False):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 2:
            X = X[..., np.newaxis]
        if self.config is not None and self.config.normalize:
            if fit_scaler:
                flat = X.reshape(-1, X.shape[-1])
                mu, sd = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
                sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
                self._scaler = (mu, sd)
            if self._scaler is not None:
                mu, sd = self._scaler
                X = (X - mu) / sd
        return X

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None, task=None, zoo_name=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.profile = profile_dataset(X, y, task=task)
        self._log("── Dataset profile " + "─" * 50)
        self._log(self.profile.summary())

        self.config = derive_config(
            self.profile,
            enable_extensions=self.enable_extensions,
            paper_defaults=self.paper_defaults,
        )
        for k, v in self.config_overrides.items():
            setattr(self.config, k, v)
            self.config.reasons[k] = (v, "explicit override by caller")

        self._log("\n── Derived configuration " + "─" * 44)
        self._log(self.config.explain())

        X = self._prepare(X, fit_scaler=True)
        cfg = self.config

        encoder = EnhancedTSEncoder(
            input_dims=X.shape[-1], **cfg.encoder_kwargs()
        )

        # ---- transfer from the zoo, if a similar enough donor exists --------
        donor = None
        if self.zoo is not None and self.transfer != "off":
            found = self.zoo.best_donor(self.profile, exclude={zoo_name})
            if found:
                sim, entry = found
                stats = self.zoo.load_into(entry, encoder)
                donor = {"name": entry["name"], "similarity": sim, **stats}
                self._log(
                    f"\n── Transfer " + "─" * 57
                    + f"\ndonor '{entry['name']}' (profile similarity {sim:.3f}), "
                    f"loaded {stats['loaded_tensors']}/{stats['total_tensors']} tensors"
                )
        self.transfer_info = donor

        self.core = TS2Vec(
            input_dims=X.shape[-1],
            device=self.device,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            max_train_length=cfg.max_train_length,
            temporal_unit=cfg.temporal_unit,
            hard_negative_beta=cfg.hard_negative_beta,
            encoder=encoder,
        )

        n_params = sum(p.numel() for p in self.core._net.parameters())
        self._log(
            f"\n── Training " + "─" * 57
            + f"\nencoder: {self.core._net.describe()} | {n_params:,} parameters"
        )

        if self.transfer == "zero-shot" and donor is not None:
            self._log("zero-shot: using the donor encoder without any training")
            self.loss_log, self.train_time = [], 0.0
        else:
            t0 = time.time()
            self.loss_log = self.core.fit(X, n_iters=cfg.n_iters, verbose=False)
            self.train_time = time.time() - t0
            if self.loss_log:
                self._log(
                    f"done in {self.train_time:.1f}s | {self.core.n_iters} iters | "
                    f"loss {self.loss_log[0]:.3f} -> {self.loss_log[-1]:.3f}"
                )

        if self.zoo is not None and zoo_name:
            self.zoo.add(zoo_name, self.core._net, self.profile, self.config)
        return self

    # --------------------------------------------------------------- encode
    def encode(self, X, pooling="full_series", **kwargs):
        X = self._prepare(X)
        return self.core.encode(X, encoding_window=pooling, **kwargs)

    # ------------------------------------------------------- self-assessment
    def self_assess(self, X, n_probe=256):
        """Label-free judgement of representation quality.

        Encodes the data twice under independently sampled masks to measure
        alignment, plus spread/collapse diagnostics. Works when you have no
        labels at all, which is the case this whole system is built for.
        """
        Xp = self._prepare(X)[:n_probe]
        z = self.core.encode(Xp, encoding_window="full_series")
        was = self.core.net.training
        self.core.net.train()
        with torch.no_grad():
            v1 = self.core._eval_with_pooling(
                torch.from_numpy(Xp).to(torch.float), mask="binomial",
                encoding_window="full_series").squeeze(1).numpy()
            v2 = self.core._eval_with_pooling(
                torch.from_numpy(Xp).to(torch.float), mask="binomial",
                encoding_window="full_series").squeeze(1).numpy()
        self.core.net.train(was)
        rep = representation_report(z, None)
        from .metrics import alignment
        rep["alignment"] = alignment(v1, v2)
        return rep

    # ------------------------------------------------------------- evaluate
    def evaluate(self, X_test=None, y_test=None, X_train=None, y_train=None,
                 labels=None, **kwargs):
        """Route to the protocol matching the inferred task."""
        task = self.profile.task
        if task == "classification":
            return self._evaluate_classification(X_test, y_test, X_train, y_train)
        if task == "anomaly":
            return self._evaluate_anomaly(X_test, labels, **kwargs)
        if task == "forecasting":
            return self._evaluate_forecasting(**kwargs)
        return self._evaluate_representation(X_test if X_test is not None else X_train)

    def _evaluate_classification(self, X_test, y_test, X_train, y_train):
        from sklearn.metrics import average_precision_score
        from sklearn.preprocessing import label_binarize
        from tasks import _eval_protocols as protocols

        if X_train is None or y_train is None:
            raise ValueError("pass X_train and y_train so the head can be fitted")

        tr, te = self.encode(X_train), self.encode(X_test)
        y_train = np.asarray(y_train).ravel()
        y_test = np.asarray(y_test).ravel()

        fit = {"svm": protocols.fit_svm, "linear": protocols.fit_lr,
               "knn": protocols.fit_knn}[self.config.eval_protocol]
        self._clf = fit(tr, y_train)
        acc = float(self._clf.score(te, y_test))

        score = (self._clf.predict_proba(te)
                 if self.config.eval_protocol == "linear"
                 else self._clf.decision_function(te))
        n_classes = int(y_train.max()) + 1
        oh = label_binarize(y_test, classes=np.arange(n_classes))
        if oh.shape[1] == 1:
            pos = score if score.ndim == 1 else score[:, 1]
            auprc = float(average_precision_score(oh.ravel(), pos))
        else:
            auprc = float(average_precision_score(oh, score))
        return {"task": "classification", "acc": acc, "auprc": auprc,
                "repr_dim": int(tr.shape[1])}

    def _evaluate_anomaly(self, series, labels, **kwargs):
        from tasks.anomaly import eval_anomaly_detection
        series = self._prepare(series)
        _, res = eval_anomaly_detection(self.core, series, labels, **kwargs)
        return {"task": "anomaly", **res}

    def _evaluate_forecasting(self, data=None, train_slice=None, valid_slice=None,
                              test_slice=None, scaler=None, pred_lens=None,
                              n_covariate_cols=0):
        from tasks.forecasting import eval_forecasting
        _, res = eval_forecasting(self.core, data, train_slice, valid_slice,
                                  test_slice, scaler, pred_lens, n_covariate_cols)
        return {"task": "forecasting", **res}

    def _evaluate_representation(self, X):
        rep = self.self_assess(X)
        return {"task": "representation", **rep}

    def predict(self, X):
        if self._clf is None:
            raise RuntimeError("call evaluate() first to fit the downstream head")
        return self._clf.predict(self.encode(X))

    # ---------------------------------------------------------------- report
    def report(self):
        parts = ["═" * 70, "AutoTS2Vec report", "═" * 70,
                 self.profile.summary(), "", "Configuration:", self.config.explain(),
                 "", f"Encoder: {self.core._net.describe()}",
                 f"Parameters: {sum(p.numel() for p in self.core._net.parameters()):,}"]
        if self.transfer_info:
            t = self.transfer_info
            parts.append(
                f"Transfer: from '{t['name']}' (similarity {t['similarity']:.3f}, "
                f"{t['coverage']:.0%} of tensors)"
            )
        parts.append(f"Training: {self.core.n_iters} iters in {self.train_time:.1f}s")
        if self.loss_log:
            parts.append(f"Loss: {self.loss_log[0]:.3f} -> {self.loss_log[-1]:.3f}")
        parts.append("═" * 70)
        return "\n".join(parts)

    def variable_importance(self):
        """Attention mass each input variable received (multivariate only)."""
        net = self.core._net
        if not getattr(net, "use_variable_attention", False):
            return None
        w = net.last_variable_weights
        return None if w is None else w.mean(dim=0).mean(dim=0).cpu().numpy()
