import pandas as pd
import pytest

from config import DATA_DIR
from stutter.data import check_episode_disjoint, read_manifest


def frame(rows):
    return pd.DataFrame(rows, columns=["Show", "EpId"])


def test_disjoint_check_passes_for_disjoint_episodes():
    check_episode_disjoint({"a": frame([("S", 1), ("S", 2)]), "b": frame([("S", 3), ("T", 1)])})


def test_disjoint_check_catches_shared_episode():
    # Same EpId under different shows is a different episode; same pair is a leak.
    with pytest.raises(AssertionError, match="S', 2"):
        check_episode_disjoint({"a": frame([("S", 2)]), "b": frame([("T", 2), ("S", 2)])})


def test_disjoint_check_strips_whitespace_in_show():
    with pytest.raises(AssertionError):
        check_episode_disjoint({"a": frame([(" S", 1)]), "b": frame([("S", 1)])})


SPLITS = ["train", "val", "test"]


@pytest.mark.data
@pytest.mark.skipif(not all((DATA_DIR / f"{s}.csv").exists() for s in SPLITS),
                    reason="SEP-28k manifests not present")
def test_real_splits_are_episode_disjoint_and_match_published_sizes():
    dfs = {s: read_manifest(DATA_DIR / f"{s}.csv") for s in SPLITS}
    check_episode_disjoint(dfs)
    assert {s: len(d) for s, d in dfs.items()} == {"train": 21500, "val": 2500, "test": 2441}
    for s in ["train", "val", "test"]:
        audio = DATA_DIR / f"{s}_audio.csv"
        if audio.exists():  # audio manifests are subsets of their split
            sub = read_manifest(audio)
            keys = set(zip(dfs[s]["Show"], dfs[s]["EpId"], dfs[s]["ClipId"]))
            assert set(zip(sub["Show"], sub["EpId"], sub["ClipId"])) <= keys


def test_asr_shards_are_disjoint_and_cover_in_order():
    import pandas as pd
    from stutter.asr_cache import shard_rows

    df = pd.DataFrame({"i": range(21341)})
    parts = [shard_rows(df, k, 4) for k in range(4)]
    assert pd.concat(parts).i.tolist() == df.i.tolist()
