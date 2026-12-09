import pandas as pd

from stutter.data import (
    ID_TO_LABEL, LABEL_TO_ID, LABELS, VOTE_COLUMNS, class_counts,
    inverse_frequency_weights, majority_label,
)


def test_label_ids_are_a_fixed_bijection():
    # Checkpoints store logits in this order; changing it silently breaks them.
    assert LABELS == ["Block", "Interjection", "NoStutteredWords",
                      "Prolongation", "SoundRep", "WordRep"]
    assert all(ID_TO_LABEL[LABEL_TO_ID[l]] == l for l in LABELS)
    assert sorted(LABEL_TO_ID.values()) == list(range(6))
    assert set(VOTE_COLUMNS) == set(LABELS)


def votes(**kw):
    row = {c: 0 for c in VOTE_COLUMNS}
    row.update(kw)
    return row


def test_majority_label_needs_two_of_three_votes_and_breaks_ties_by_column_order():
    df = pd.DataFrame([
        votes(Block=2, NoStutteredWords=1),
        votes(Interjection=1, NoStutteredWords=1, WordRep=1),  # no majority
        votes(Prolongation=2, Block=2),  # tie -> first vote column (Prolongation)
        votes(NoStutteredWords=3),
    ])
    out = majority_label(df)
    assert out.iloc[0] == "Block"
    assert pd.isna(out.iloc[1])
    assert out.iloc[2] == "Prolongation"
    assert out.iloc[3] == "NoStutteredWords"


def test_inverse_frequency_weights_reproduce_legacy_formula():
    df = pd.DataFrame({"majority_label": ["NoStutteredWords"] * 6 + ["Block"] * 2 + LABELS})
    counts = class_counts(df)
    w = inverse_frequency_weights(df).numpy()
    assert counts.sum() == len(df)
    for i in range(6):
        assert abs(w[i] - len(df) / (6 * counts[i])) < 1e-6
    assert w[LABEL_TO_ID["Block"]] > w[LABEL_TO_ID["NoStutteredWords"]]


def test_config_names_are_not_inherited(tmp_path):
    from stutter.common import load_config

    (tmp_path / "base.yaml").write_text("name: base_run\ntrain: {epochs: 3}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\ntrain: {loss: focal}\n")
    cfg = load_config(tmp_path / "child.yaml", ["train.batch_size=4", "name=x2"])
    assert cfg["train"]["epochs"] == 3 and cfg["train"]["loss"] == "focal"
    assert cfg["train"]["batch_size"] == 4 and cfg["name"] == "x2"
    assert load_config(tmp_path / "child.yaml")["name"] == "child"


def test_override_into_empty_section(tmp_path):
    from stutter.common import load_config

    (tmp_path / "c.yaml").write_text("train: {epochs: 1}\n")
    cfg = load_config(tmp_path / "c.yaml", ["augment.noise_dir=noise_train", "augment.p_speed=0.5"])
    assert cfg["augment"] == {"noise_dir": "noise_train", "p_speed": 0.5}
