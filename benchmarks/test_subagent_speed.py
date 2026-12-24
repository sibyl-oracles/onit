"""Unit tests for the subagent-vs-solo speed measurement helpers."""

from benchmarks.subagent_speed import _pair_table, _sections_answered


def test_sections_answered_counts_numbered_markers():
    answer = "1. HTTPS revocation ...\n\n2. Optimistic locking ...\n\n3. Bloom filter ..."
    assert _sections_answered(answer, 3) == 3


def test_sections_answered_counts_hash_headers():
    answer = "## 1 HTTPS\n\n## 2 concurrency\n\nnot a section"
    assert _sections_answered(answer, 3) == 2


def test_sections_answered_empty_is_zero():
    assert _sections_answered("", 3) == 0


def test_pair_table_renders_a_single_row():
    table = _pair_table(
        {
            "run": 2,
            "solo_seconds": 4.0,
            "subagent_seconds": 2.0,
            "speedup": 2.0,
            "solo_answered": 3,
            "subagent_answered": 3,
            "subtasks_total": 3,
        },
        row=2,
    )
    assert " 2 |" in table
    assert "2.00x" in table
    assert "3/3" in table
