import pytest
import numpy as np
from sklearn.metrics import f1_score

from stutter.metrics import bootstrap_ci, classification_metrics, macro_f1, paired_bootstrap


def test_perfect_predictions():
    y = np.arange(6).repeat(3)
    m = classification_metrics(y, y)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert np.trace(np.array(m["confusion_matrix"])) == len(y)


def test_macro_f1_matches_sklearn_and_counts_absent_classes_as_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 300)
    p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 6, 300))
    assert abs(macro_f1(y, p) - f1_score(y, p, average="macro")) < 1e-12
    # A class never predicted and never present still counts (F1 = 0) in the
    # 6-way macro average, as in the published baseline numbers.
    y2 = np.array([0, 0, 1, 1])
    assert abs(macro_f1(y2, y2) - 2 / 6) < 1e-12


def test_metrics_reproduce_published_baseline_from_its_confusion_matrix():
    cm = np.array([[42, 19, 114, 3, 11, 15], [2, 137, 78, 1, 3, 21], [14, 37, 842, 4, 1, 19],
                   [7, 12, 49, 36, 0, 0], [23, 9, 53, 7, 18, 14], [2, 19, 90, 4, 1, 43]])
    y = np.concatenate([[i] * cm[i].sum() for i in range(6)])
    p = np.concatenate([np.repeat(np.arange(6), cm[i]) for i in range(6)])
    m = classification_metrics(y, p)
    assert round(m["accuracy"] * 100, 2) == 63.89
    assert round(m["macro_f1"] * 100, 2) == 44.11
    assert round(m["weighted_f1"] * 100, 2) == 59.67
    assert m["confusion_matrix"] == cm.tolist()


def test_bootstrap_ci_brackets_point_estimate_and_clusters_widen_it():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 6, 600)
    p = np.where(rng.random(600) < 0.7, y, rng.integers(0, 6, 600))
    lo, hi = bootstrap_ci(y, p, n_boot=300)
    assert lo <= macro_f1(y, p) <= hi
    # Make errors episode-correlated: whole episodes are all wrong or all right.
    groups = np.arange(600) // 50
    p_corr = np.where(np.isin(groups, [0, 1, 2]), (y + 1) % 6, y)
    iid = np.subtract(*bootstrap_ci(y, p_corr, n_boot=300)[::-1])
    clustered = np.subtract(*bootstrap_ci(y, p_corr, groups=groups, n_boot=300)[::-1])
    assert clustered > iid


def test_paired_bootstrap_detects_a_better_model():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 6, 500)
    good = np.where(rng.random(500) < 0.8, y, (y + 1) % 6)
    bad = np.where(rng.random(500) < 0.5, y, (y + 1) % 6)
    delta, lo, hi, p_not_better = paired_bootstrap(y, good, bad, n_boot=300)
    assert delta > 0 and lo > 0 and p_not_better < 0.01


def test_ensemble_averages_probabilities_on_aligned_clips():
    import numpy as np
    import pandas as pd
    from stutter.ensemble import PROB_COLUMNS, average_predictions

    keys = pd.DataFrame({"Show": ["A", "A", "B"], "EpId": [0, 0, 1], "ClipId": [0, 1, 0],
                         "label": [0, 1, 2]})
    p1 = np.eye(6)[[0, 0, 2]] * 0.9 + 0.1 / 6
    p2 = np.eye(6)[[0, 1, 1]] * 0.6 + 0.4 / 6
    a = keys.assign(**dict(zip(PROB_COLUMNS, p1.T)))
    b = keys.assign(**dict(zip(PROB_COLUMNS, p2.T))).iloc[::-1]  # different row order
    ens = average_predictions([a, b])
    assert np.allclose(ens[PROB_COLUMNS].to_numpy(), (p1 + p2) / 2)
    assert ens["pred"].tolist() == [0, 0, 2]
    with pytest.raises(ValueError):
        average_predictions([a, b.assign(label=[5, 5, 5])])


def test_noise_plan_is_paired_and_snr_is_exact():
    import torch
    from stutter.augment import mix_at_snr
    from stutter.noisy_eval import noise_plan

    noises = {"A": torch.randn(100_000), "B": torch.randn(80_000)}
    plan = noise_plan(50, noises, seed=0)
    assert plan == noise_plan(50, noises, seed=0)          # same clip -> same noise, every run
    assert plan[:10] == noise_plan(10, noises, seed=0)      # independent of how many clips
    assert {env for env, _ in plan} == {"A", "B"}
    clean = torch.randn(48_000)
    for snr in (20, 0):
        mixed = mix_at_snr(clean, noises["A"][:48_000], snr)
        noise = mixed - clean
        measured = 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())
        assert abs(measured.item() - snr) < 1e-3
