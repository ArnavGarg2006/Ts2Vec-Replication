"""A profile-indexed model zoo: the system gets better as it sees more data.

Every `AutoTS2Vec.fit` can deposit its trained encoder here, tagged with the
DatasetProfile it was trained on. When a new dataset arrives, the zoo finds the
most similar profile it has seen and offers that encoder for:

  * zero-shot    - use the cached encoder as-is, no training at all
  * warm start   - initialise from it and fine-tune briefly

This is what turns a per-dataset script into something that accumulates
competence. It is also the honest version of "works on any dataset": rather
than pretending one model fits everything, it keeps a library and picks by
measured similarity, and it reports that similarity so you can judge whether
to trust the transfer.

Similarity is computed on *label-free* profile features only, so choosing a
donor encoder never touches the new dataset's labels.
"""

import json
import os
import time

import numpy as np
import torch

# Profile fields used for matching, with the scale each is compared on.
# Sizes are compared in log space because the jump from 30 to 300 instances
# matters far more than 3000 to 3300.
_FEATURES = [
    ("n_timestamps", "log"),
    ("n_features", "log"),
    ("n_instances", "log"),
    ("seasonality_strength", "linear"),
    ("trend_strength", "linear"),
    ("noise_ratio", "linear"),
    ("stationarity", "linear"),
    ("inter_variable_corr", "linear"),
    ("missing_rate", "linear"),
]


def profile_vector(profile):
    """Map a DatasetProfile to a fixed-length vector for similarity search."""
    d = profile.to_dict() if hasattr(profile, "to_dict") else dict(profile)
    v = []
    for name, scale in _FEATURES:
        x = d.get(name) or 0.0
        v.append(np.log1p(float(x)) if scale == "log" else float(x))
    return np.asarray(v, dtype=np.float64)


def profile_similarity(a, b):
    """Similarity in [0, 1] between two profile vectors.

    Each dimension is scaled by a typical spread so no single field dominates,
    then combined with an RBF kernel. Returns 1.0 for identical datasets.
    """
    a, b = np.asarray(a), np.asarray(b)
    # Typical spread per feature: log-scale fields span ~10, ratios span ~1.
    spread = np.array([3.0, 1.5, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    d = (a - b) / spread
    return float(np.exp(-np.sqrt((d ** 2).mean())))


class ModelZoo:
    def __init__(self, root="model_zoo"):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.index_path = os.path.join(self.root, "index.json")
        self.index = self._load_index()

    def _load_index(self):
        if os.path.exists(self.index_path):
            with open(self.index_path) as f:
                return json.load(f)
        return []

    def _save_index(self):
        with open(self.index_path, "w") as f:
            json.dump(self.index, f, indent=2, default=float)

    # ------------------------------------------------------------------ add
    def add(self, name, encoder, profile, config, metrics=None):
        """Deposit a trained encoder under `name`."""
        weights = os.path.join(self.root, f"{name}.pt")
        torch.save(encoder.state_dict(), weights)
        entry = {
            "name": name,
            "weights": os.path.basename(weights),
            "profile": profile.to_dict() if hasattr(profile, "to_dict") else profile,
            "vector": profile_vector(profile).tolist(),
            "config": {k: v for k, v in vars(config).items() if k != "reasons"},
            "metrics": metrics or {},
            "added": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.index = [e for e in self.index if e["name"] != name] + [entry]
        self._save_index()
        return entry

    # ----------------------------------------------------------------- find
    def find_similar(self, profile, top_k=3, exclude=None):
        """Rank cached encoders by profile similarity to `profile`."""
        v = profile_vector(profile)
        scored = []
        for e in self.index:
            if exclude and e["name"] in exclude:
                continue
            scored.append((profile_similarity(v, np.asarray(e["vector"])), e))
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]

    def best_donor(self, profile, min_similarity=0.5, exclude=None,
                   require_same_features=True):
        """The most similar usable donor, or None.

        `require_same_features` matters: an encoder trained on univariate data
        has an input projection of the wrong shape for a 6-variable dataset, so
        its weights cannot be loaded at all. Rejecting these up front is more
        honest than silently loading a subset of the tensors.
        """
        for sim, entry in self.find_similar(profile, top_k=len(self.index) or 1,
                                            exclude=exclude):
            if sim < min_similarity:
                break
            if require_same_features:
                if entry["profile"].get("n_features") != getattr(
                    profile, "n_features", None
                ):
                    continue
            return sim, entry
        return None

    def load_into(self, entry, encoder, strict=False):
        """Load cached weights into `encoder`, reporting what actually matched."""
        path = os.path.join(self.root, entry["weights"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        own = encoder.state_dict()
        usable = {
            k: v for k, v in state.items()
            if k in own and own[k].shape == v.shape
        }
        encoder.load_state_dict(usable, strict=strict)
        return {
            "loaded_tensors": len(usable),
            "total_tensors": len(own),
            "coverage": len(usable) / max(len(own), 1),
        }

    def describe(self):
        if not self.index:
            return "model zoo is empty"
        lines = [f"model zoo: {len(self.index)} encoder(s) at {self.root}"]
        for e in self.index:
            p = e["profile"]
            m = e.get("metrics") or {}
            acc = f"  acc {m['acc']:.3f}" if "acc" in m else ""
            lines.append(
                f"  {e['name']:<24} {p['n_instances']:>5} x {p['n_timestamps']:<5} "
                f"x {p['n_features']:<3} {p['task']:<15}{acc}"
            )
        return "\n".join(lines)
