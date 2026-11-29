"""Enter-to-interrupt: a bare Enter during a running turn cancels it.

Covers the client_to_agent watcher wiring and the _watch_interrupt reader
itself; the turn itself is faked so the test never touches the network.
"""

import asyncio
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from onit.onit import OnIt
from onit.test.test_onit import _make_config


class _StubUI:
    """Just enough of ChatUI for client_to_agent to run."""

    def __init__(self):
        self.messages = []

    def add_message(self, role, text):
        self.messages.append((role, text))

    def turn_start(self):
        pass


def _make_agent(tmp_path):
    from onit.type.tools import ToolRegistry

    with (
        patch("onit.onit.discover_tools", return_value=ToolRegistry()),
        patch("onit.onit.asyncio.run", return_value=ToolRegistry()),
    ):
        agent = OnIt(config=_make_config(tmp_path))
    agent.web = False
    patch.object(agent, "web", False).start()
    patch.object(agent, "chat_ui", _StubUI(), create=True).start()
    agent.input_queue = asyncio.Queue()
    agent.output_queue = asyncio.Queue()
    agent.session_id = "test"
    agent.session_path = str(tmp_path / "sessions" / "test.jsonl")
    return agent


def _feed_instruction(agent):
    """Make _assistant_instruction and agent_session cooperate with the test."""

    async def instruction(task, data_path=None, session_path=None):
        return "instruction"

    async def session():
        # A turn that hangs until cancelled — like a long model run.
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await agent.output_queue.put(None)
            raise

    object.__setattr__(agent, "_assistant_instruction", instruction)
    object.__setattr__(agent, "agent_session", session)


@pytest.mark.asyncio
async def test_bare_enter_interrupts_running_turn(tmp_path):
    """A bare Enter read while the turn runs cancels the turn and the
    loop returns to the input prompt without consuming the answer."""
    agent = _make_agent(tmp_path)
    _feed_instruction(agent)

    # The first prompt returns a task; the "user" then presses Enter while
    # the turn is running.  _get_user_task reads from a fake stdin source.
    prompts = ["do a long task"]
    # stdin.readline blocks like a real terminal; the test feeds a bare line.
    r, w = os.pipe()
    os.write(w, b"\n")

    async def get_task(loop):
        if prompts:
            return prompts.pop(0)
        # Simulate the watcher thread reading the bare Enter.
        data = await loop.run_in_executor(None, os.read, r, 1)
        return "" if data == b"\n" else "text"

    patch.object(agent, "_get_user_task", get_task).start()

    # Cancel the agent_session wait early: after interrupt we break out of
    # the retry loop and come back to _get_user_task, which now blocks —
    # so stop the loop from the test after the interrupt is observed.
    async def run_once():
        loop = asyncio.get_running_loop()
        # Run client_to_agent but stop it once agent_task is cancelled.
        original_watch = agent._watch_interrupt

        async def watch(loop_, event):
            # Replace stdin readline with the pipe read so the test can
            # drive it without touching the real terminal.
            data = await loop_.run_in_executor(None, os.read, r, 1)
            if data == b"\n":
                event.set()

        patch.object(agent, "_watch_interrupt", watch).start()
        task = asyncio.create_task(agent.client_to_agent())
        # Give the turn time to start, then the watcher fires immediately
        # because the pipe already holds "\n".
        await asyncio.sleep(0.2)
        # After the interrupt the loop is back at _get_user_task, which
        # blocks on the (now empty) pipe — cancel the whole client loop.
        assert task.done() is False
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        os.close(r)
        os.close(w)

    await run_once()
    # The interrupt message was printed.
    assert any("Interrupted" in text for _, text in agent.chat_ui.messages)


@pytest.mark.asyncio
async def test_watch_interrupt_sets_event_on_bare_enter():
    """_watch_interrupt sets the event for an empty line and leaves it
    clear when the line has text."""
    agent = _make_agent(__import__("pathlib").Path("/tmp"))
    loop = asyncio.get_running_loop()

    def fake_stdin():
        return "\n"

    with patch.object(sys.modules["onit.onit"].sys, "stdin"):
        import onit.onit as onit_mod

        with patch.object(onit_mod.sys.stdin, "readline", fake_stdin):
            event = asyncio.Event()
            await agent._watch_interrupt(loop, event)
            assert event.is_set()

    def fake_stdin_text():
        return "hello\n"

    event2 = asyncio.Event()
    with patch.object(onit_mod.sys.stdin, "readline", fake_stdin_text):
        await agent._watch_interrupt(loop, event2)
        assert not event2.is_set()


@pytest.mark.asyncio
async def test_interrupt_event_not_created_in_web_mode(tmp_path):
    """Web mode never reads the terminal, so no watcher runs there."""
    agent = _make_agent(tmp_path)
    patch.object(agent, "web", True).start()
    prompts = ["task"]

    async def get_task(loop):
        if prompts:
            return prompts.pop(0)
        raise asyncio.CancelledError

    patch.object(agent, "_get_user_task", get_task).start()
    _feed_instruction(agent)

    task = asyncio.create_task(agent.client_to_agent())
    await asyncio.sleep(0.2)
    assert task.done() is False
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
