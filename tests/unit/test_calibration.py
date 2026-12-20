# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the calibration pipeline."""
import json
import pathlib
import pytest

from packages.calibration.schema import PostSample, CommentSample, CalibrationResult
from packages.calibration.analyzer import analyze, _compute_emoji_weights, _compute_code_switch_rate, _compute_avg_length, _compute_openers
from packages.calibration.collector import load_from_export
from packages.calibration.pipeline import run_calibration


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_post(reactions=None, comments=None) -> PostSample:
    return PostSample(
        id="test_1",
        message="Test post",
        reactions=reactions or {"like": 10, "love": 5, "haha": 3, "wow": 1, "sad": 1, "angry": 0},
        comments=comments or [],
    )


def _sample_posts(n=20) -> list[PostSample]:
    posts = []
    for i in range(n):
        comments = [
            CommentSample(
                text=f"تعليق رقم {i} بجد كويس",
                replies=[CommentSample(text="رد على التعليق")] if i % 3 == 0 else [],
            )
        ]
        posts.append(PostSample(
            id=f"post_{i}",
            message=f"بوست رقم {i}",
            reactions={"like": 20, "love": 10, "haha": 8, "wow": 3, "sad": 2, "angry": 1},
            comments=comments,
        ))
    return posts


# ── PostSample properties ─────────────────────────────────────────────────────

def test_post_sample_total_reactions():
    post = _make_post(reactions={"like": 10, "love": 5, "haha": 3, "wow": 1, "sad": 1, "angry": 0})
    assert post.total_reactions == 20


def test_post_sample_total_comments():
    post = _make_post(comments=[CommentSample("c1"), CommentSample("c2")])
    assert post.total_comments == 2


def test_post_sample_total_replies():
    post = _make_post(comments=[
        CommentSample("c1", replies=[CommentSample("r1"), CommentSample("r2")]),
        CommentSample("c2"),
    ])
    assert post.total_replies == 2


# ── Analyzer: emoji weights ───────────────────────────────────────────────────

def test_emoji_weights_sum_to_one():
    posts = _sample_posts(20)
    weights = _compute_emoji_weights(posts)
    assert abs(sum(weights.values()) - 1.0) < 0.01


def test_emoji_weights_all_keys_present():
    posts = _sample_posts(5)
    weights = _compute_emoji_weights(posts)
    assert set(weights.keys()) == {"like", "love", "haha", "wow", "sad", "angry"}


def test_emoji_weights_reflect_distribution():
    """Most common emoji should have highest weight."""
    posts = [PostSample(
        id="p", message="m",
        reactions={"like": 100, "love": 10, "haha": 5, "wow": 1, "sad": 1, "angry": 1},
        comments=[],
    )]
    weights = _compute_emoji_weights(posts)
    assert weights["like"] > weights["love"] > weights["haha"]


def test_emoji_weights_empty_posts_returns_defaults():
    posts = [PostSample(id="p", message="m", reactions={}, comments=[])]
    weights = _compute_emoji_weights(posts)
    assert "like" in weights
    assert sum(weights.values()) > 0


# ── Analyzer: code-switch rate ────────────────────────────────────────────────

def test_code_switch_rate_all_arabic():
    comments = ["مرحبا يا صديقي", "كيف الأحوال", "تمام شكراً"]
    assert _compute_code_switch_rate(comments) == 0.0


def test_code_switch_rate_all_english():
    comments = ["hello how are you", "great post", "thanks"]
    assert _compute_code_switch_rate(comments) == 1.0


def test_code_switch_rate_mixed():
    comments = ["مرحبا", "hello", "تمام ok", "شكراً"]
    rate = _compute_code_switch_rate(comments)
    assert 0.0 < rate < 1.0


def test_code_switch_rate_empty():
    assert _compute_code_switch_rate([]) == 0.0


# ── Analyzer: comment length ──────────────────────────────────────────────────

def test_avg_length_basic():
    comments = ["word", "two words", "one two three"]
    avg = _compute_avg_length(comments)
    assert avg == pytest.approx(2.0)


def test_avg_length_empty():
    assert _compute_avg_length([]) == 0.0


# ── Analyzer: openers ─────────────────────────────────────────────────────────

def test_openers_returns_tuples():
    comments = ["بجد كده", "بجد مش معقول", "تمام ok", "بجد؟"] * 10
    top, avoid = _compute_openers(comments, n_comments=len(comments))
    assert isinstance(top, list)
    assert all(isinstance(t, tuple) and len(t) == 2 for t in top)


def test_avoid_openers_flagged_when_dominant():
    """Opener appearing in >8% of comments should appear in avoid list."""
    # "بجد" appears in 40% of comments → should be flagged
    comments = ["بجد كده"] * 40 + ["تمام ok"] * 60
    _, avoid = _compute_openers(comments, n_comments=100)
    assert "بجد" in avoid


# ── Analyzer: full analyze() ─────────────────────────────────────────────────

def test_analyze_returns_result():
    posts = _sample_posts(20)
    result = analyze(posts, country="eg", source="test")
    assert result is not None
    assert result.country == "eg"
    assert result.n_posts == 20


def test_analyze_insufficient_data_returns_none():
    posts = _sample_posts(5)
    result = analyze(posts, country="eg", source="test", min_posts=10)
    assert result is None


def test_analyze_comment_rate():
    posts = [PostSample(
        id=f"p{i}", message="m",
        reactions={"like": 10, "love": 0, "haha": 0, "wow": 0, "sad": 0, "angry": 0},
        comments=[CommentSample("c1"), CommentSample("c2")],
    ) for i in range(20)]
    result = analyze(posts, country="eg", source="test")
    # 40 comments / 200 reactions = 0.2
    assert result.comment_rate == pytest.approx(0.2, abs=0.01)


def test_analyze_reply_rate():
    posts = [PostSample(
        id=f"p{i}", message="m",
        reactions={"like": 5, "love": 0, "haha": 0, "wow": 0, "sad": 0, "angry": 0},
        comments=[
            CommentSample("c1", replies=[CommentSample("r1")]),
            CommentSample("c2"),  # no reply
        ],
    ) for i in range(20)]
    result = analyze(posts, country="eg", source="test")
    # 20 comments with replies out of 40 total = 0.5
    assert result.reply_rate == pytest.approx(0.5, abs=0.01)


def test_analyze_emoji_weights_present():
    result = analyze(_sample_posts(20), country="eg", source="test")
    assert set(result.emoji_weights.keys()) == {"like", "love", "haha", "wow", "sad", "angry"}
    assert abs(sum(result.emoji_weights.values()) - 1.0) < 0.01


# ── Collector: load_from_export ───────────────────────────────────────────────

def test_load_from_export_valid(tmp_path):
    data = [
        {
            "id": "1",
            "message": "Post text",
            "reactions": {"like": 10, "love": 5, "haha": 2, "wow": 1, "sad": 0, "angry": 0},
            "comments": [
                {"message": "Comment 1", "replies": [{"message": "Reply 1"}]},
                {"message": "Comment 2", "replies": []},
            ],
        }
    ]
    f = tmp_path / "posts.json"
    f.write_text(json.dumps(data), encoding="utf-8")

    posts = load_from_export(f)
    assert len(posts) == 1
    assert posts[0].total_reactions == 18
    assert posts[0].total_comments == 2
    assert posts[0].total_replies == 1


def test_load_from_export_missing_fields(tmp_path):
    """Posts with missing fields should use defaults, not crash."""
    data = [{"id": "1", "message": "minimal post"}]
    f = tmp_path / "posts.json"
    f.write_text(json.dumps(data), encoding="utf-8")

    posts = load_from_export(f)
    assert len(posts) == 1
    assert posts[0].total_reactions == 0
    assert posts[0].total_comments == 0


def test_load_from_export_not_found():
    with pytest.raises(FileNotFoundError):
        load_from_export("/nonexistent/path.json")


def test_load_from_export_not_array(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text('{"key": "value"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_from_export(f)


# ── Pipeline: run_calibration ─────────────────────────────────────────────────

def test_run_calibration_from_export(tmp_path):
    posts_data = [
        {
            "id": str(i),
            "message": f"Post {i}",
            "reactions": {"like": 20, "love": 10, "haha": 8, "wow": 2, "sad": 2, "angry": 1},
            "comments": [{"message": "تعليق جيد", "replies": []}],
        }
        for i in range(15)
    ]
    f = tmp_path / "posts.json"
    f.write_text(json.dumps(posts_data), encoding="utf-8")

    result = run_calibration(
        country="eg", source="export",
        export_path=f, dry_run=True,
    )
    assert result is not None
    assert result.n_posts == 15
    assert result.comment_rate > 0


def test_run_calibration_dry_run_does_not_write_register(tmp_path, monkeypatch):
    """dry_run=True should not call save_register."""
    import packages.calibration.pipeline as pipe_mod

    saved = []
    monkeypatch.setattr(
        "packages.calibration.pipeline._apply_to_register",
        lambda result, **kw: saved.append(result),
    )

    posts_data = [
        {"id": str(i), "message": f"p{i}",
         "reactions": {"like": 5, "love": 2, "haha": 1, "wow": 0, "sad": 0, "angry": 0},
         "comments": []}
        for i in range(15)
    ]
    f = tmp_path / "p.json"
    f.write_text(json.dumps(posts_data))

    run_calibration(country="eg", source="export", export_path=f, dry_run=True)
    assert saved == []  # _apply_to_register should NOT have been called


def test_run_calibration_writes_register(tmp_path, monkeypatch):
    """Non-dry-run should call _apply_to_register."""
    import packages.calibration.pipeline as pipe_mod

    applied = []
    monkeypatch.setattr(
        "packages.calibration.pipeline._apply_to_register",
        lambda result, **kw: applied.append(result),
    )

    posts_data = [
        {"id": str(i), "message": f"p{i}",
         "reactions": {"like": 5, "love": 2, "haha": 1, "wow": 0, "sad": 0, "angry": 0},
         "comments": []}
        for i in range(15)
    ]
    f = tmp_path / "p.json"
    f.write_text(json.dumps(posts_data))

    run_calibration(country="eg", source="export", export_path=f, dry_run=False)
    assert len(applied) == 1


def test_run_calibration_unknown_source():
    with pytest.raises(ValueError, match="Unknown source"):
        run_calibration(country="eg", source="twitter")


def test_run_calibration_export_missing_path():
    with pytest.raises(ValueError, match="export_path"):
        run_calibration(country="eg", source="export")


def test_calibration_result_applies_to_register(tmp_path, monkeypatch):
    """After applying, register should have calibrated=True and updated emoji_weights."""
    import packages.persona_core.register as reg_mod
    monkeypatch.setattr(reg_mod, "_REGISTERS_DIR", tmp_path)

    # Write a minimal eg.json
    eg_data = {"humor_style": "absurdist_escalation", "humor_frequency": 0.65}
    (tmp_path / "eg.json").write_text(json.dumps(eg_data), encoding="utf-8")
    (tmp_path / "default.json").write_text(json.dumps({}), encoding="utf-8")

    from packages.calibration.pipeline import _apply_to_register
    result = CalibrationResult(
        country="eg",
        emoji_weights={"like": 0.20, "love": 0.30, "haha": 0.20,
                       "wow": 0.10, "sad": 0.10, "angry": 0.10},
        comment_rate=0.15,
        reply_rate=0.42,
        source="test",
    )
    _apply_to_register(result)

    reg = reg_mod.load_register("eg")
    assert reg.calibrated is True
    assert reg.emoji_weights["love"] == pytest.approx(0.30)
    assert reg.comment_rate == pytest.approx(0.15)
    assert reg.reply_rate == pytest.approx(0.42)
