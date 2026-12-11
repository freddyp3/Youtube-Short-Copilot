import numpy as np
import pandas as pd

from src.tools.audience import comments as A


def raw():
    return pd.DataFrame({
        "video_id": ["a", "a", "a", "a", "b"], "is_reply": [False, True, False, False, False],
        "author_channel_id": ["u1", "u2", "OWNER", "u3", "u4"], "author_display_name": ["@x"] * 5,
        "text_original": ["@alfie369k so lucky", "a reply", "thanks!", "first", "@someone"],
        "like_count": [2, 9, 50, 7, 1]})


def test_clean_drops_replies_owner_mentions_and_empty():
    c = A.clean_comments(raw(), "OWNER")
    assert c["text"].tolist() == ["first", "so lucky"] and c["like_count"].tolist() == [7, 2]
    assert list(c.columns) == ["video_id", "text", "like_count"]


def test_top_comments_truncates():
    c = pd.DataFrame({"video_id": ["a"] * 3, "text": ["x" * 500, "y", "z"], "like_count": [3, 2, 1]})
    out = A.top_comments(c, "a", n=2, max_chars=10)
    assert out == [{"text": "x" * 10, "likes": 3}, {"text": "y", "likes": 2}]


def test_neighbour_test_finds_planted_structure_and_ignores_noise():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(6), 10)
    base = rng.normal(size=(6, 16))
    cent = base[group] + 0.3 * rng.normal(size=(60, 16))
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    sim = (group[:, None] == group[None, :]).astype(float) + 0.01 * rng.random((60, 60))
    good = A.neighbour_test(sim, cent, np.ones(60, bool))
    assert good["difference"] > 0.2 and good["p"] < 0.01
    noise = A.neighbour_test(rng.random((60, 60)), cent, np.ones(60, bool))
    assert noise["p"] > 0.05


def test_clean_drops_nan_and_none_text():
    df = pd.DataFrame({
        "video_id": ["a", "a", "a"],
        "is_reply": [False, False, False],
        "author_channel_id": ["u1", "u2", "u3"],
        "author_display_name": ["@x", "@y", "@z"],
        "text_original": [np.nan, None, "real comment"],
        "like_count": [10, 5, 1],
    })
    c = A.clean_comments(df, "OWNER")
    assert c["text"].tolist() == ["real comment"]


def test_centroids_closes_npz_handle(tmp_path):
    p = tmp_path / "emb.npz"
    np.savez(p, ids=np.array(["v1"]), cent=np.array([[1.0, 0.0]]), n=np.array([3]))
    cent, n = A.centroids(pd.DataFrame({"video_id": [], "text": []}), ["v1"], path=p)
    assert cent.shape == (1, 2) and n.tolist() == [3]
    # On Windows/strict handles this would fail if still open; verify file can be unlinked cleanly.
    p.unlink()
    assert not p.exists()
