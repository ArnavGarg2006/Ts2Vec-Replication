"""Turn a DatasetProfile into a concrete model configuration.

Every decision here is deterministic and carries a stated reason, so the config
can be audited rather than taken on faith. `AutoConfig.explain()` prints the
reasoning next to each value.

Nothing in this module looks at labels or at test data.
"""

from dataclasses import dataclass, field
from typing import Optional

from models.enhancements import depth_for_length, receptive_field


@dataclass
class AutoConfig:
    # Encoder
    output_dims: int = 320
    hidden_dims: int = 64
    depth: int = 10

    # Optimisation
    batch_size: int = 8
    lr: float = 0.001
    n_iters: int = 200
    max_train_length: int = 3000
    temporal_unit: int = 0

    # Extensions
    use_variable_attention: bool = False
    use_channel_attention: bool = False
    use_time_embedding: bool = False
    use_adaptive_mask: bool = False
    hard_negative_beta: float = 0.0

    # Downstream
    eval_protocol: str = "svm"
    normalize: bool = False

    reasons: dict = field(default_factory=dict)

    def encoder_kwargs(self):
        return dict(
            output_dims=self.output_dims,
            hidden_dims=self.hidden_dims,
            depth=self.depth,
            use_variable_attention=self.use_variable_attention,
            use_channel_attention=self.use_channel_attention,
            use_time_embedding=self.use_time_embedding,
            use_adaptive_mask=self.use_adaptive_mask,
        )

    def explain(self):
        width = max(len(k) for k in self.reasons) if self.reasons else 20
        lines = []
        for key, (value, why) in self.reasons.items():
            lines.append(f"  {key:<{width}}  {str(value):<10}  {why}")
        return "\n".join(lines)


def derive_config(profile, enable_extensions=False, paper_defaults=False):
    """Derive a configuration from a profile.

    Args:
        profile: a DatasetProfile.
        enable_extensions: allow the experimental architectural extensions.
            **Defaults to False, and that default is evidence-based.** Measured
            over 7 real datasets (4 UCR univariate + 3 UEA multivariate, 3 seeds
            each, see results/ablation.json):

                paper     0.9424 mean accuracy
                auto      0.9379   (-0.005, ~25% fewer params, ~40% faster)
                auto+all  0.9364   (-0.006)

            Variable attention helped on exactly one of three real multivariate
            datasets (BasicMotions, 6 variables: 0.975 -> 1.000) and hurt on the
            other two (NATOPS 24 vars: 0.944 -> 0.904; ArticularyWordRecognition
            9 vars: 0.986 -> 0.978). One win in three is not a result, so the
            extensions stay opt-in until there is evidence for them.
        paper_defaults: force the paper's exact settings, ignoring the profile.
            Use this to reproduce published numbers.
    """
    cfg = AutoConfig()
    r = cfg.reasons

    if paper_defaults:
        r["mode"] = ("paper", "forced to Appendix C.2 defaults, profile ignored")
        cfg.n_iters = 200 if profile.n_values <= 100_000 else 600
        r["n_iters"] = (cfg.n_iters, "paper rule: 200 under 100k values, else 600")
        return cfg

    # --- Depth: cover the series, do not pay for more ------------------------
    needed = depth_for_length(profile.n_timestamps)
    cfg.depth = needed
    rf = receptive_field(needed)
    r["depth"] = (
        cfg.depth,
        f"receptive field {rf} >= series length {profile.n_timestamps} "
        f"(paper uses 10 -> {receptive_field(10)}, more than needed here)",
    )

    # --- Representation width ------------------------------------------------
    # 320 is the paper's value, chosen for comparability with T-Loss. Keep it
    # unless the dataset is so small that 320 dims would exceed the sample count
    # by more than an order of magnitude.
    if profile.n_instances < 32:
        cfg.output_dims = 128
        r["output_dims"] = (
            cfg.output_dims,
            f"only {profile.n_instances} training instances; 320 dims would be "
            "10x the sample count and the SVM would fit noise",
        )
    else:
        r["output_dims"] = (320, "paper default, comparable with published results")

    # --- Batch size ----------------------------------------------------------
    # Batch size sets the number of instance-wise negatives. Too large and the
    # last incomplete batch is dropped, wasting scarce data.
    if profile.n_instances < 16:
        cfg.batch_size = 2
    elif profile.n_instances < 64:
        cfg.batch_size = 4
    else:
        cfg.batch_size = 8
    r["batch_size"] = (
        cfg.batch_size,
        f"{profile.n_instances} instances -> keeps enough batches per epoch "
        "while retaining instance-wise negatives",
    )

    # --- Iterations ----------------------------------------------------------
    cfg.n_iters = 200 if profile.n_values <= 100_000 else 600
    r["n_iters"] = (
        cfg.n_iters,
        f"paper rule on dataset size ({profile.n_values:,} values)",
    )

    # --- Temporal unit -------------------------------------------------------
    # Contrasting individual timestamps on a very long series is expensive and
    # dominated by locally-smooth easy pairs; start a level or two up.
    if profile.n_timestamps > 2000:
        cfg.temporal_unit = 2
    elif profile.n_timestamps > 512:
        cfg.temporal_unit = 1
    r["temporal_unit"] = (
        cfg.temporal_unit,
        f"series length {profile.n_timestamps}; skips the finest temporal "
        "levels where neighbouring timestamps are near-duplicates"
        if cfg.temporal_unit
        else "short series, contrast at every level",
    )

    # --- Normalisation -------------------------------------------------------
    cfg.normalize = not profile.is_normalized
    r["normalize"] = (
        cfg.normalize,
        "data is not z-normalized; scaling with training statistics"
        if cfg.normalize
        else "already z-normalized in the archive, left untouched",
    )

    # --- Downstream protocol -------------------------------------------------
    if profile.task == "classification":
        cfg.eval_protocol = "svm"
        r["eval_protocol"] = ("svm", "paper protocol: RBF SVM on pooled representations")

    if not enable_extensions:
        r["extensions"] = ("off", "disabled by caller; paper-equivalent architecture")
        return cfg

    # --- Extensions, each gated on measured evidence -------------------------
    if profile.n_features > 1 and profile.inter_variable_corr > 0.15:
        cfg.use_variable_attention = True
        cfg.use_channel_attention = True
        r["variable_attention"] = (
            True,
            f"{profile.n_features} variables with mean |corr| "
            f"{profile.inter_variable_corr:.2f} - inter-variable structure exists to model",
        )
    elif profile.n_features > 1:
        r["variable_attention"] = (
            False,
            f"{profile.n_features} variables but |corr| "
            f"{profile.inter_variable_corr:.2f} is low - little to gain",
        )
    else:
        r["variable_attention"] = (False, "univariate; the module would be a no-op")

    if profile.missing_rate > 0.05:
        cfg.use_time_embedding = True
        r["time_embedding"] = (
            True,
            f"{profile.missing_rate:.1%} missing - gaps need to be explicit, "
            "not implied by convolution index",
        )
    else:
        r["time_embedding"] = (
            False,
            f"regularly sampled ({profile.missing_rate:.1%} missing)",
        )

    # Hard negatives pay off most when negatives are scarce (small batch) or
    # the signal is smooth enough that most negatives are trivially easy.
    if profile.n_instances < 128 or profile.noise_ratio < 0.25:
        cfg.hard_negative_beta = 0.5
        r["hard_negative_beta"] = (
            0.5,
            f"few negatives ({profile.n_instances} instances) / smooth signal "
            f"(noise {profile.noise_ratio:.2f}) - most negatives are easy",
        )
    else:
        r["hard_negative_beta"] = (0.0, "plenty of diverse negatives already")

    return cfg
