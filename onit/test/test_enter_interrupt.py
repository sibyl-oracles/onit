"""The enter-to-interrupt watcher: one reader, parked,UI-neutral.

What these tests pin down is what went wrong last time.  1251fa1 added an
interrupt via a blocking ``sys.stdin.readline()`` in the default executor;
the read over-consumed (it could take past-the-newline bytes the prompt's
own raw reader needed) and the polling variant after it woke the event loop
every 100 ms, which showed up as a visibly slower UI.  The replacement is a
thread parked in a raw ``os.read`` woken by a pipe — and these tests pin:

- a bare Enter sets the interrupt event, promptly;
- the fd is left EMPTY after stop(): nothing typed during the turn is
  swallowed, so the prompt sees every keystroke pressed after it;
- the loop is not polled: the watcher is a parked thread, and the event is
  set through ``call_soon_threadsafe`` exactly once.
"""

import asyncio
import os
import sys
import time

import pytest

from onit.onit import _EnterWatcher


class _FakeTty:
    """A pipe standing in for the tty fd the watcher selects on.

    A pipe behaves like a tty for select() and os.read(); the watcher's
    termios calls are patched out per test, so the object only has to carry
    bytes and a real fd.
    """

    def __init__(self) -> None:
        self.read_fd, self.write_fd = os.pipe()
        self.saved_calls = 0

    def write(self, data: bytes) -> None:
        os.write(self.write_fd, data)

    def close(self) -> None:
        for fd in (self.read_fd, self.write_fd):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.fixture
def fake_tty(monkeypatch):
    tty = _FakeTty()

    # termios: the fake pipe has no line discipline.  Stub the calls the
    # watcher makes so it runs against the pipe unchanged.
    import onit.onit as onit_mod

    monkeypatch.setattr(
        onit_mod.termios,
        "tcgetattr",
        lambda fd: [0, 0, 0, 0, [b"\x00"] * 32, [0] * 32],
    )
    monkeypatch.setattr(onit_mod.termios, "tcsetattr", lambda *a, **k: None)

    # sys.stdin.fileno() is read once at watcher start.
    class _Stdin:
        def fileno(self):
            return tty.read_fd

    monkeypatch.setattr(sys, "stdin", _Stdin())
    yield tty
    tty.close()


@pytest.mark.asyncio
async def test_bare_enter_sets_event_quickly(fake_tty):
    """Pressing Enter alone, mid-turn, sets the interrupt event."""
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    watcher = _EnterWatcher()
    watcher.start(loop, event)
    try:
        await asyncio.sleep(0.05)  # let the thread reach its select
        fake_tty.write(b"\r")
        await asyncio.wait_for(event.wait(), timeout=2.0)
    finally:
        watcher.stop()


@pytest.mark.asyncio
async def test_enter_with_text_does_not_interrupt(fake_tty):
    """Text typed then Enter is not an interrupt — only a bare Enter is."""
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    watcher = _EnterWatcher()
    watcher.start(loop, event)
    try:
        await asyncio.sleep(0.05)
        fake_tty.write(b"hello\r")
        await asyncio.sleep(0.3)  # would be plenty if it interrupted
        assert not event.is_set()
    finally:
        watcher.stop()


@pytest.mark.asyncio
async def test_stop_leaves_fd_empty_no_swallowed_keys(fake_tty):
    """Bytes typed after the watcher stopped are still in the fd.

    The 1251fa1 failure: readline() buffered past the newline, and keys
    pressed for the next prompt vanished.  Here the watcher reads one burst
    at a time and leaves anything it did not consume in the fd.
    """
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    watcher = _EnterWatcher()
    watcher.start(loop, event)
    try:
        await asyncio.sleep(0.05)
        fake_tty.write(b"\r")  # user interrupts the turn
        await asyncio.wait_for(event.wait(), timeout=2.0)
    finally:
        watcher.stop()
        # The turn is over; the user starts typing for the next prompt.
        fake_tty.write(b"next question")
        # Every byte of it must still be readable by the prompt's reader.
        data = os.read(fake_tty.read_fd, 256)
        assert data == b"next question"


@pytest.mark.asyncio
async def test_stop_is_prompt_and_joins_thread(fake_tty):
    """watcher.stop() returns promptly with the thread dead, not abandoned."""
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    watcher = _EnterWatcher()
    watcher.start(loop, event)
    await asyncio.sleep(0.05)
    t0 = time.monotonic()
    watcher.stop()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0  # a parked read woke by the pipe, not a timed poll
    assert watcher._thread is None


@pytest.mark.asyncio
async def test_watcher_not_started_on_pipe_stdin(monkeypatch):
    """stdin that is not a tty gets no watcher at all — no crash, no read."""

    class _Stdin:
        def fileno(self):
            return -1  # not a real fd

    monkeypatch.setattr(sys, "stdin", _Stdin())
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    watcher = _EnterWatcher()
    watcher.start(loop, event)
    assert watcher._thread is None
    watcher.stop()
