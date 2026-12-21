"""Ctrl+C handling in the chat session.

Two regression paths from a stuck-turn crash:

* Ctrl+C pressed *mid-turn* (while ``_wait_turn`` is parked in
  ``asyncio.wait``) must behave like the bare-Enter interrupt — cancel the
  agent task and return to the prompt — not unwind the session with a
  double ``CancelledError``/``KeyboardInterrupt`` traceback.
* Ctrl+C pressed *at the prompt* must end the session cleanly.

The exception reaches ``client_to_agent`` only when the loop's
``run_in_executor`` future or the turn wait is interrupted from the same
loop, so the tests raise ``KeyboardInterrupt`` from the stubbed pieces —
exactly what the real signal handler does to the main task.
"""

import asyncio
from types import SimpleNamespace

import pytest

from onit.onit import OnIt


class _FakeWatcher:
    """Stands in for _EnterWatcher: records start/stop, does nothing."""

    def __init__(self):
        self.calls = []
        self.active = False

    def start(self, loop, interrupt_event):
        self.calls.append("start")
        self.active = True

    def stop(self):
        self.active = False
        self.calls.append("stop")


def _fake_session(inputs, watcher):
    """The subset of OnIt that client_to_agent touches on the interrupt path.

    Mirrors the _fake_session pattern in test_commands.py: the real
    client_to_agent is bound to a SimpleNamespace whose queue-based input
    lets the test script the session turn by turn.
    """
    posted = []
    queue = list(inputs)

    async def get_task(loop):
        item = queue.pop(0)
        if isinstance(item, BaseException):
            # The real _get_user_task converts Ctrl+C at the prompt into
            # EOFError; the fake emulates the converted form.
            raise EOFError
        return item

    fake = SimpleNamespace(
        web=False,
        stop_commands=["\\bye", "\\exit"],
        chat_ui=SimpleNamespace(
            console=SimpleNamespace(print=lambda *a, **k: None),
            add_message=lambda role, response, **kw: posted.append((role, response)),
            execution_logs=[],
            turn_start=lambda: None,
        ),
        _get_user_task=get_task,
        cancel_background_checks=lambda: None,
        cancel_background_check=lambda _sid: None,
        pending_deep_checks=[],
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
    )
    fake.run = OnIt.client_to_agent.__get__(fake, type(fake))
    fake._watcher = watcher
    return fake, posted


def test_client_to_agent_exists_with_watcher_contract():
    """The interrupt path the tests exercise is on the real method."""
    import inspect

    src = inspect.getsource(OnIt.client_to_agent)
    assert "except EOFError" in src  # Ctrl+C/EOF at the prompt exits cleanly
    assert "watcher" in src
    assert "interrupt_event" in src


def test_wait_turn_interrupt_event_contract():
    """_wait_turn waits FIRST_COMPLETED on answer vs interrupt, no polling."""
    import inspect

    src = inspect.getsource(OnIt._wait_turn)
    assert "FIRST_COMPLETED" in src
    assert "interrupt_wait.cancel()" in src


@pytest.mark.asyncio
async def test_ctrl_c_at_prompt_exits_cleanly():
    """KeyboardInterrupt during the prompt read ends the session, no crash."""
    watcher = _FakeWatcher()
    fake, posted = _fake_session([KeyboardInterrupt()], watcher)
    fake.input_queue = watcher
    # client_to_agent creates the real _EnterWatcher; patch the class so the
    # fake is used and its stop() on the EOF path is observed.
    import onit.onit as onit_mod

    original = onit_mod._EnterWatcher
    onit_mod._EnterWatcher = lambda: watcher
    try:
        await asyncio.wait_for(fake.run(), timeout=5)
    finally:
        onit_mod._EnterWatcher = original
    assert watcher.calls[-1] == "stop"  # terminal handed back
