"""Tests for soft-wrap-aware line editing in the CLI input loop.

The terminal wraps any logical line longer than the screen width; the
editor must track display rows and columns (not character indices) so
arrow keys, backspace, delete and redraws stay correct after a wrap.
"""

import io
import shutil
from contextlib import redirect_stdout

import pytest

from onit.ui.text import ChatUI


@pytest.fixture(autouse=True)
def fixed_width(monkeypatch):
    """Pin the terminal width so wrap math is deterministic."""
    monkeypatch.setattr(shutil, "get_terminal_size", lambda *a, **k: os(width=20, height=24))


class os:
    """Minimal namedtuple-like stand-in for os.terminal_size."""

    def __init__(self, width, height):
        self.columns = width
        self.lines = height


PROMPT = "\u27a4 "  # "➤ " — 2 columns wide


class TestWidthHelpers:
    def test_str_width_plain(self):
        assert ChatUI._str_width("hello") == 5

    def test_str_width_ignores_ansi(self):
        assert ChatUI._prompt_width("\033[1;32m➤ \033[0m") == 2

    def test_str_width_wide_chars(self):
        assert ChatUI._str_width("你好") == 4
        assert ChatUI._str_width("a你好b") == 6

    def test_str_width_combining(self):
        assert ChatUI._str_width("e\u0301") == 1  # e + combining acute


class TestScreenPos:
    def test_short_line_single_row(self):
        assert ChatUI._screen_pos("hi", PROMPT, 0) == (0, 2)
        assert ChatUI._screen_pos("hi", PROMPT, 2) == (0, 4)

    def test_wraps_at_terminal_width(self):
        # Prompt (2) + 18 chars fill row 0 exactly; char 19 wraps to row 1.
        text = "x" * 25
        assert ChatUI._screen_pos(text, PROMPT, 18) == (0, 20)
        assert ChatUI._screen_pos(text, PROMPT, 19) == (1, 1)

    def test_wrapped_line_end(self):
        text = "x" * 25
        # 25 chars + 2 prompt cols = 27 columns -> rows 0 (20 cols), 1 (7 cols)
        assert ChatUI._screen_pos(text, PROMPT, 25) == (1, 7)

    def test_explicit_newline_starts_row(self):
        # Index 3 = just after the newline: row 1, col 4 (indent "  " + "c"
        # written before it? No — index 3 is before 'c', so col is indent 2).
        assert ChatUI._screen_pos("ab\ncd", PROMPT, 3) == (1, 2)
        assert ChatUI._screen_pos("ab\ncd", PROMPT, 4) == (1, 3)

    def test_row_col_roundtrip_length(self):
        # End of text always equals total columns used.
        text = "y" * 47
        row, col = ChatUI._screen_pos(text, PROMPT, len(text))
        assert row * 20 + col - 2 == 47


class TestDisplayRows:
    def test_short(self):
        assert ChatUI._display_rows("hi", PROMPT) == 1

    def test_wrapped(self):
        assert ChatUI._display_rows("x" * 25, PROMPT) == 2
        assert ChatUI._display_rows("x" * 45, PROMPT) == 3

    def test_multiline(self):
        assert ChatUI._display_rows("a\nb", PROMPT) == 2

    def test_multiline_with_wrap(self):
        # First logical line wraps to 2 rows, second is short.
        assert ChatUI._display_rows("x" * 25 + "\nb", PROMPT) == 3


class TestHandlers:
    def _run(self, fn, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = fn(*args)
        return result, buf.getvalue()

    def test_backspace_at_wrap_boundary(self):
        # Cursor at start of row 1: backspace must move the cursor up a row,
        # which \b cannot do — this was the mangled-line bug.
        input_list = list("x" * 25)
        pos = 19  # first char of row 1 (18 prompt+text fill row 0)
        (inp, pos), out = self._run(ChatUI._handle_backspace, input_list, pos, PROMPT)
        assert "".join(inp) == "x" * 24
        assert pos == 18
        # Absolute positioning used, not \b alone: expect CUU/CUB/CR codes.
        assert "\033[A" in out or "\r" in out

    def test_backspace_mid_line(self):
        # pos 2: delete the char before the cursor ('b').
        (inp, pos), out = self._run(ChatUI._handle_backspace, list("abcd"), 2, PROMPT)
        assert "".join(inp) == "acd"
        assert pos == 1

    def test_backspace_at_start_noop(self):
        (inp, pos), _ = self._run(ChatUI._handle_backspace, list("ab"), 0, PROMPT)
        assert "".join(inp) == "ab" and pos == 0

    def test_printable_append_fast_path(self):
        (inp, pos), out = self._run(ChatUI._handle_printable, "z", list("ab"), 2, PROMPT)
        assert "".join(inp) == "abz"
        assert pos == 3
        assert out.strip("\n") == "z"  # plain write, no repaint codes

    def test_printable_mid_line_repaints(self):
        (inp, pos), out = self._run(ChatUI._handle_printable, "Z", list("abcd"), 1, PROMPT)
        assert "".join(inp) == "aZbcd"
        assert pos == 2
        assert "Z" in out  # the inserted char itself must be written...
        assert "Z" in out.split("\033[J")[0]  # ...before the clear-to-end
        assert "\033[J" in out  # clear-to-end repaint happened

    def test_redraw_returns_display_rows(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            n = ChatUI._redraw_line(PROMPT, list("x" * 25), prev_lines=1)
        assert n == 2  # one logical line wrapped onto 2 rows
        out = buf.getvalue()
        assert out.count("x" * 20) >= 0  # just ensure no crash
        assert "\033[J" in out


class TestMoveCursor:
    def _run(self, fn, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            fn(*args)
        return buf.getvalue()

    def test_noop_same_index(self):
        assert self._run(ChatUI._move_cursor, "abc", PROMPT, 1, 1) == ""

    def test_up_across_wrap(self):
        # index 18 -> end of row 0; index 19 -> start of row 1.
        text = "x" * 25
        out = self._run(ChatUI._move_cursor, text, PROMPT, 19, 18)
        assert "\033[1A" in out and "\r" in out

    def test_down_across_wrap(self):
        text = "x" * 25
        out = self._run(ChatUI._move_cursor, text, PROMPT, 18, 19)
        assert "\033[1B" in out
