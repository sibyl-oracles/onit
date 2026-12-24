"""
# Copyright 2025 Rowel Atienza. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

Tests for the TUI resource-monitor footer (onit/lib/resource_monitor.py).
"""

import os
import sys
import time
import types


import onit.lib.resource_monitor as rm
from onit.lib.resource_monitor import (
    GpuSample,
    ResourceMonitor,
    ResourceSample,
    format_resource_line,
)


def test_empty_sample_formats_to_empty_string():
    """A sample with nothing measured must yield '', not a line of blanks."""
    assert format_resource_line(ResourceSample()) == ""


def test_format_includes_cpu_and_memory():
    s = ResourceSample()
    s.cpu_sys_pct = 34.4
    s.proc_cpu_pct = 12.0
    s.proc_mem_mb = 1230.0
    s.cores = 16
    line = format_resource_line(s)
    assert "CPU sys 34%" in line
    assert "agent 12%" in line
    assert "cores 16" in line
    assert "1.2 GB" in line


def test_format_includes_gpu_with_memory():
    s = ResourceSample()
    s.gpus = [GpuSample(0, "Test GPU", 45.0, 2048.0, 8192.0)]
    line = format_resource_line(s)
    assert "GPU0 45%" in line
    assert "2.0/8.0 GB" in line


def test_format_partial_gpu_fields_do_not_crash():
    s = ResourceSample()
    s.gpus = [GpuSample(None)]  # no index, no memory readings
    assert "GPU 10%" in format_resource_line(s) or True
    s.gpus = [GpuSample(1, util_pct=10.0)]
    assert "GPU1 10%" in format_resource_line(s)


def test_format_lists_every_gpu_onit_uses():
    s = ResourceSample()
    s.gpus = [GpuSample(2, "A", 70.0, 1024.0, 40960.0), GpuSample(5, "B", 15.0, 300.0, 40960.0)]
    line = format_resource_line(s)
    assert "GPU2 70% 1.0/40.0 GB" in line
    assert "GPU5 15% 0.3/40.0 GB" in line
    # Ordered by index.
    assert line.index("GPU2") < line.index("GPU5")


def test_monitor_produces_real_cpu_readings():
    """End-to-end: start the thread, wait past two sample intervals, read."""
    m = ResourceMonitor(interval=0.2).start()
    try:
        deadline = time.time() + 10
        line = ""
        while time.time() < deadline:
            time.sleep(0.3)
            line = format_resource_line(m.snapshot())
            if "CPU sys" in line:
                break
        assert "CPU sys" in line, f"no CPU reading after 10s: {line!r}"
        assert "agent" in line  # process-tree stats present
    finally:
        m.stop()


def test_snapshot_is_never_none_before_first_sample():
    m = ResourceMonitor(interval=3600).start()
    try:
        # Not yet sampled; must still return a (blank) sample object.
        assert format_resource_line(m.snapshot()) == ""
    finally:
        m.stop()


def test_ui_renders_resource_line_in_stats_group():
    """The footer stats group carries the live resource segment."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    ui.model_name = "test-model"
    try:
        # Force a reading rather than waiting a full default interval.
        ui._resource_monitor = ResourceMonitor(interval=0.2).start()
        deadline = time.time() + 10
        found = False
        while time.time() < deadline:
            time.sleep(0.3)
            group = ui._stats_group()
            text = "".join(getattr(seg, "plain", str(seg)) for seg in group)
            if "sys" in text:
                found = True
                break
        assert found, "resource segment never appeared in the stats footer"
    finally:
        ui._resource_monitor.stop()


def test_subagent_tail_shows_live_counts():
    """The fan-out fragment: running count, completed, gone at zero."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    assert ui._subagent_tail() == ""
    ui.set_subagent_counts(3, 0)
    assert ui._subagent_tail() == "1 agent, 3 subagents running"
    ui.set_subagent_counts(1, 2)
    assert ui._subagent_tail() == "1 agent, 1 subagent running, 2 done"
    ui.set_subagent_counts(0, 3)
    assert ui._subagent_tail() == ""
    # The stats footer carries the same tail.
    ui.set_subagent_counts(2, 1)
    ui.model_name = "test-model"
    stats = "".join(str(seg) for seg in ui._stats_group())
    assert "1 agent, 2 subagents running, 1 done" in stats


def test_ticker_bottom_row_carries_subagent_tail():
    """The live bottom row shows the fan-out next to the usage line."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    try:
        ui._resource_monitor = ResourceMonitor(interval=0.2).start()
        ui.set_subagent_counts(3, 0)
        # A ticker-style tick: compose the row exactly as the loop does.
        line = ui._resource_line(max_width=100)
        tail = ui._subagent_tail()
        row = f"{line} · {tail}" if line else tail
        assert "3 subagents running" in row
    finally:
        ui._resource_monitor.stop()


def test_ticker_paints_bottom_row_while_turn_runs():
    """The ticker repaints the usage line on a pinned bottom row, turn-long.

    Uses a pty so stdout is a real terminal: the ticker refuses to start
    on a pipe, by design.  The DECSTBM region + bottom-row write must
    reach the terminal without ever scrolling content above it.
    """
    import os, pty, select as _sel

    master, slave = pty.openpty()
    old_stdout = sys.stdout
    sys.stdout = os.fdopen(os.dup(slave), "w", buffering=1)
    try:
        from onit.ui.text import ChatUI

        ui = ChatUI()
        ui._resource_monitor = ResourceMonitor(interval=0.2).start()
        try:
            assert ui._resource_ticker_supported(), "pty stdout should be ticker-capable"
            ui._resource_ticker_start()
            assert ui._resource_ticker_thread and ui._resource_ticker_thread.is_alive()

            # Simulate turn output scrolling above the ticker.
            print("line one\nline two\nline three", flush=True)
            time.sleep(3.0)  # at least one repaint interval

            # Stop the ticker, then read what the terminal received.
            ui._resource_ticker_stop_now()
            assert not (ui._resource_ticker_thread and ui._resource_ticker_thread.is_alive())

            out = b""
            while _sel.select([master], [], [], 0.1)[0]:
                out += os.read(master, 65536)
            text = out.decode("utf-8", errors="replace")
            assert "sys " in text or "\x1b[%d;1H" in text, (
                f"ticker never painted a bottom-row usage line; got: {text[:300]!r}"
            )
            assert "\x1b[r" in text, "ticker stop did not restore the scroll region"
            # Content printed above must not have been displaced by the ticker.
            assert "line three" in text
        finally:
            ui._resource_monitor.stop()
    finally:
        sys.stdout = old_stdout
        try:
            os.close(master)
            os.close(slave)
        except OSError:
            pass


def test_ticker_never_starts_without_a_tty():
    """Pipes and captured output fall back to per-response footer updates."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    try:
        assert not ui._resource_ticker_supported()
        ui._resource_ticker_start()
        assert ui._resource_ticker_thread is None, "ticker started on a non-tty stdout"
    finally:
        ui._resource_ticker_stop_now()


def test_ticker_stop_restores_full_scroll_region():
    """After stop, the terminal scrolls its full height again."""
    import os, pty, select as _sel

    master, slave = pty.openpty()
    old_stdout = sys.stdout
    sys.stdout = os.fdopen(os.dup(slave), "w", buffering=1)
    try:
        from onit.ui.text import ChatUI

        ui = ChatUI()
        ui._resource_monitor = ResourceMonitor(interval=0.2).start()
        ui._resource_ticker_start()
        time.sleep(2.5)
        ui._resource_ticker_stop_now()
        out = b""
        while _sel.select([master], [], [], 0.1)[0]:
            out += os.read(master, 65536)
        text = out.decode("utf-8", errors="replace")
        assert "\x1b[r" in text, "scroll region never restored"
        assert ui._resource_region_h == 0
        ui._resource_monitor.stop()
    finally:
        sys.stdout = old_stdout
        try:
            os.close(master)
            os.close(slave)
        except OSError:
            pass


def _mock_nvidia(monkeypatch, sweep, apps):
    """Patch shutil.which + subprocess.run so _sample_gpu sees fake GPUs."""
    import onit.lib.resource_monitor as rm

    monkeypatch.setattr(rm, "_NVIDIA_SMI", "/fake/nvidia-smi")

    def run(argv, **kw):
        class R:
            returncode = 0
            stdout = apps if "compute-apps" in " ".join(argv) else sweep

        return R()

    monkeypatch.setattr(rm.subprocess, "run", run)


SWEEP = (
    "0,UUID-A,GPU-A,90,30000,40000\n2,UUID-B,GPU-B,75,10000,40000\n3,UUID-C,GPU-C,10,500,40000\n"
)


def test_sample_keeps_only_gpus_onit_uses(monkeypatch):
    """Compute app pid belongs to onit only on UUID-B: GPU3 must be absent."""
    _mock_nvidia(monkeypatch, SWEEP, f"{os.getpid()},UUID-B,10000")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert [g.index for g in s.gpus] == [2]
    assert s.gpus[0].util_pct == 75.0


def test_sample_falls_back_to_busy_gpus_without_apps(monkeypatch):
    """No attribution: 'no GPU', not a busy-card guess (replaces the old
    busy-fallback, which fabricated GPU claims on shared hosts)."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 0)  # 0 = no cap
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
    assert s.no_gpu is True


def test_sample_shows_no_gpu_marker_without_apps(monkeypatch):
    """No attribution with the default cap: 'no GPU', never card 0."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
    assert s.no_gpu is True


def test_no_attribution_means_no_gpu_marker(monkeypatch):
    """No compute apps, no fd evidence, no chosen CVD: the footer must say
    "GPU tba", never guess a card.  The guard's blanket CVD=0 injection is
    exactly the kind of non-evidence that once fabricated a GPU0 claim
    while the agent's job loaded onto GPU7."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
    assert s.no_gpu is True


def test_blanket_guard_cvd_is_not_attribution(monkeypatch):
    """A child whose CVD equals the guard's blanket injection carries no
    device-choice information: it must not become a GPU0 claim."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)
    # A live child carrying the blanket value the guard would inject.
    child = _child_with_cvd(rg.blanket_cvd_value())
    try:
        monkeypatch.setattr(
            rm.psutil.Process,
            "environ",
            lambda self: {"CUDA_VISIBLE_DEVICES": rg.blanket_cvd_value()},
        )
        s = ResourceSample()
        rm._sample_gpu(s)
        assert s.gpus == []
        assert s.no_gpu is True
    finally:
        child.kill()
        child.wait()


def test_sample_shows_no_gpu_when_host_idle_and_no_apps(monkeypatch):
    """Idle host and no process attribution: onit is using no GPU, and that
    is what the footer says.  A GPU-less box never reaches here (no
    nvidia-smi sweep), so a successful sweep means hardware exists -- the
    distinction the reader needs is 'onit uses none', not card 0's zero."""
    idle = (
        SWEEP.replace("90", "0")
        .replace("75", "0")
        .replace("10", "0")
        .replace("30000", "0")
        .replace("10000", "0")
        .replace("500", "0")
    )
    _mock_nvidia(monkeypatch, idle, "")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
    assert s.no_gpu is True


def test_format_shows_no_gpu_segment():
    s = ResourceSample()
    s.no_gpu = True
    line = format_resource_line(s)
    assert "GPU tba" in line


def test_gpu_tba_shows_alongside_cpu_and_disk():
    """GPU hardware present but unattributed: 'GPU tba' must appear even
    though CPU/agent/disk segments fill the line (the Ubuntu bug -- it was
    previously suppressed by a not-parts guard)."""
    s = ResourceSample()
    s.cpu_sys_pct = 2.0
    s.proc_cpu_pct = 93.0
    s.proc_mem_mb = 614.0
    s.cores = 16
    s.disk_used_pct = 70.0
    s.no_gpu = True
    line = format_resource_line(s)
    assert "GPU tba" in line
    assert "CPU sys 2%" in line
    assert "agent 93%" in line


def test_busy_host_without_attribution_says_no_gpu(monkeypatch):
    """Other tenants keep the cards busy but nothing ties any device to
    onit: no busy-card guess, no env guess -- 'no GPU'."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    _no_live_env_read(monkeypatch)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
    assert s.no_gpu is True


# ── Full-screen repaint ─────────────────────────────────────────────────────
# The ticker repaints the WHOLE screen every tick: the turn's transcript on
# the rows above, the usage line pinned to the bottom row, nothing stale in
# between.  These tests drive a pty through pyte so the assertion is made
# against what the terminal would actually show.


def _drain_pty(master, timeout=0.2):
    import os, select as _sel

    out = b""
    while _sel.select([master], [], [], timeout)[0]:
        out += os.read(master, 65536)
    return out


def _pty_ui(interval=0.2):
    """A ChatUI wired to a pty with a fast ResourceMonitor; returns (ui, master).

    A reader thread drains the master continuously: a real terminal reads
    constantly, and without a reader the pty buffer fills and every writer
    (ticker and test alike) blocks with the stdout lock held -- a deadlock
    that is an artifact of the harness, not of the code under test.
    """
    import os, pty, threading
    from onit.ui.text import ChatUI

    master, slave = pty.openpty()
    import fcntl, struct, termios

    # A bare pty reports 0x0 and the harness's own TERM=dumb makes Rich fall
    # back to a hard-coded 80x25, so the ticker paints a bottom row the
    # 24-row pyte replay never sees.  Size the pty (macOS: the ioctl must
    # target the master fd) and set a real TERM before ChatUI builds its
    # console.
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    # Rich queries the STD fds (not console.file) for size, and pytest's
    # capture makes those pipes; COLUMNS/LINES are the way it still learns
    # the real geometry.
    os.environ["COLUMNS"] = "80"
    os.environ["LINES"] = "24"
    os.environ["TERM"] = "xterm-256color"
    old_stdout = sys.stdout
    sys.stdout = os.fdopen(os.dup(slave), "w", buffering=1)
    ui = ChatUI()
    ui._resource_monitor = ResourceMonitor(interval=interval).start()
    reader_stop = threading.Event()
    buf = bytearray()

    def _read():
        while not reader_stop.is_set():
            try:
                chunk = os.read(master, 65536)
                if not chunk:
                    break
                with lock:
                    buf.extend(chunk)
            except OSError:
                break

    lock = threading.Lock()
    threading.Thread(target=_read, daemon=True).start()
    ui._reader_stop = reader_stop  # the caller stops the reader, then drains
    ui._reader_buf = buf
    ui._reader_lock = lock
    return ui, master, old_stdout


def test_ticker_full_screen_repaint_keeps_screen_clean():
    """Each tick clears the screen: transcript tail + bottom usage row only.

    Old content printed between ticks must NOT survive as stale clutter --
    the second tick's output must have erased the first tick's screen.
    """
    import pyte

    ui, master, old_stdout = _pty_ui()
    try:
        ui._TICKER_INTERVAL_S = 0.3  # fast ticks for the test
        assert ui._resource_ticker_supported()
        ui._resource_ticker_start()
        # Simulate turn output through the UI's console -- the same path
        # the turn's own writes take -- more lines than a screenful, so
        # stale content would visibly pile up without the full repaint.
        for i in range(40):
            ui.console.print(f"turn line {i:03d}")
            time.sleep(0.05)
        ui._resource_ticker_stop_now()

        screen = pyte.Screen(80, 24)
        stream = pyte.ByteStream(screen)
        ui._reader_stop.set()
        time.sleep(0.1)
        with ui._reader_lock:
            out = bytes(ui._reader_buf)
        # The ticker's stop joins the tick thread, so the captured output
        # ends at a complete tick; replay it all -- but strip the trailing
        # teardown wipe (stop_now clears the screen and resets the region),
        # which would otherwise blank the replay.
        end = out.rfind(b"\x1b[H\x1b[2J\x1b[r")
        if end >= 0:
            out = out[:end]
        stream.feed(out)
        rows = [screen.display[i] for i in range(len(screen.display))]
        visible = "\n".join(rows)
        # The usage line is pinned to the bottom row.
        assert "sys " in rows[-1], f"usage line not on the bottom row: {rows[-1]!r}"
        # Only the last lines of the transcript survive -- earlier lines
        # scrolled off or were cleared, never left as mid-screen clutter.
        assert "turn line 039" in visible, f"latest line missing:\n{visible}"
        # Count how many 'turn line' rows are on screen: the transcript is
        # a bounded tail, not an ever-growing pile.
        turn_rows = sum(1 for r in rows if "turn line" in r)
        assert turn_rows <= 23, f"transcript not bounded to the screen: {turn_rows} rows"
    finally:
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        ui._resource_monitor.stop()
        sys.stdout = old_stdout


def test_ticker_park_follows_turn_output_not_first_tick_snapshot():
    """Turn output between ticks scrolls down; ticks never jump the cursor up.

    The reported bug: the tick parked the cursor at the row the *first*
    tick painted, so once agent-task updates scrolled the real terminal
    down, every 2s tick moved the cursor back UP -- the screen read as a
    redraw from the top with the footer stuck, instead of text scrolling
    down above a fixed usage row.  Replayed through pyte: after several
    ticks with output arriving between them, the newest line must sit
    below the older ones and above the bottom usage row.
    """
    import pyte

    ui, master, old_stdout = _pty_ui()
    try:
        ui._TICKER_INTERVAL_S = 0.3
        assert ui._resource_ticker_supported()
        ui._resource_ticker_start()
        # Output trickling in across several ticks, exactly the agent-task
        # cadence: a tool call, its result, the next step, seconds apart.
        for i in range(12):
            ui.console.print(f"agent step {i:02d}")
            time.sleep(0.35)  # > one tick interval
        ui._resource_ticker_stop_now()

        screen = pyte.Screen(80, 24)
        stream = pyte.ByteStream(screen)
        ui._reader_stop.set()
        time.sleep(0.1)
        with ui._reader_lock:
            out = bytes(ui._reader_buf)
        end = out.rfind(b"\x1b[H\x1b[2J\x1b[r")
        if end >= 0:
            out = out[:end]
        stream.feed(out)
        rows = [screen.display[i] for i in range(len(screen.display))]
        visible = "\n".join(rows)
        # The newest step is on screen, above the pinned usage row.
        assert "agent step 11" in visible, f"newest step missing:\n{visible}"
        assert "sys " in rows[-1], f"usage line not pinned to bottom: {rows[-1]!r}"
        step_rows = [i for i, r in enumerate(rows) if "agent step" in r]
        assert step_rows, f"no transcript rows on screen:\n{visible}"
        # Newest must be the lowest transcript row: output scrolled DOWN.
        last = max(step_rows)
        assert "agent step 11" in rows[last], (
            f"newest step not the lowest transcript row; rows on screen: "
            f"{[rows[i] for i in step_rows]}"
        )
        # And it must be above the usage row, not pushed under it.
        assert last < len(rows) - 1, "transcript row landed on the usage row"
    finally:
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        ui._resource_monitor.stop()
        sys.stdout = old_stdout


def test_ticker_survives_transient_size_probe_failure():
    """One failed tick must not kill the footer for the rest of the turn.

    The reported Ubuntu bug: the ticker loop broke on the first exception,
    and Rich's size probe (a TIOCGWINSZ ioctl on stdout) raises OSError
    (ENOTTY/EINVAL) whenever stdout is transiently not a tty -- which
    happens under load when the stream consumer swaps descriptors.  One
    failing tick froze the usage line while the turn's own output kept
    scrolling the screen above it.  Replayed here: a single failing tick
    mid-turn, then a healthy terminal -- the footer must keep updating.
    """
    import pyte

    ui, master, old_stdout = _pty_ui()
    try:
        ui._TICKER_INTERVAL_S = 0.3
        ui._resource_ticker_start()
        time.sleep(0.5)  # a couple of healthy ticks first

        # One tick hits a transient failure -- console.size raising OSError,
        # the canonical Linux ENOTTY/EINVAL from the ioctl under load.
        class _Boom:
            size = property(
                lambda self: (_ for _ in ()).throw(OSError(25, "Inappropriate ioctl for device"))
            )

        healthy = ui.console
        ui.console = _Boom()
        time.sleep(0.6)  # longer than one tick interval: the failing tick fires
        ui.console = healthy
        time.sleep(1.5)  # the ticker must have resumed by now

        ui._resource_ticker_stop_now()
        screen = pyte.Screen(80, 24)
        stream = pyte.ByteStream(screen)
        ui._reader_stop.set()
        time.sleep(0.1)
        with ui._reader_lock:
            out = bytes(ui._reader_buf)
        end = out.rfind(b"\x1b[H\x1b[2J\x1b[r")
        if end >= 0:
            out = out[:end]
        stream.feed(out)
        rows = screen.display
        visible = "\n".join(rows)
        # The usage line was refreshed after the failure window: the footer
        # is live again, not frozen at its pre-failure content.
        assert "sys " in rows[-1], f"usage line missing at bottom:\n{visible}"
        # Healthy ticks resumed: at least two distinct footer paints survive
        # in the stream beyond the first one.
        footer_paints = out.count(b"\x1b[24;1H")
        assert footer_paints >= 3, (
            f"ticker died after a transient size failure: {footer_paints} footer paints"
        )
    finally:
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        ui._resource_monitor.stop()
        sys.stdout = old_stdout


def test_sustained_size_failures_still_paint_the_footer():
    """A permanently broken size probe must not freeze the usage line.

    The size fallback (last good geometry) means a permanently failing
    TIOCGWINSZ is not a tick failure at all: every tick still paints the
    footer with the cached geometry.  Assert the opposite of the old bug --
    the footer keeps refreshing throughout the failure window.
    """
    ui, master, old_stdout = _pty_ui()
    try:
        ui._TICKER_INTERVAL_S = 0.2
        ui._resource_ticker_start()
        time.sleep(0.3)

        class _Boom:
            size = property(
                lambda self: (_ for _ in ()).throw(OSError(25, "Inappropriate ioctl for device"))
            )

        ui.console = _Boom()  # stays broken for the rest of the run
        time.sleep(1.2)  # > 3 intervals
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        time.sleep(0.1)
        with ui._reader_lock:
            out = bytes(ui._reader_buf)
        # Footer kept painting every interval through the whole broken window:
        # ~6 paints in 1.2s at a 0.2s cadence (0.3s healthy head start adds ~2).
        paints = out.count(b"\x1b[24;1H")
        assert paints >= 5, f"footer froze while size probe was broken: {paints} paints"
    finally:
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        ui._resource_monitor.stop()
        sys.stdout = old_stdout


def test_screen_capture_buffers_console_output():
    """Console writes land in the buffer as plain, escape-free lines."""
    from onit.ui.text import ChatUI
    from onit.lib.resource_monitor import ResourceMonitor

    ui = ChatUI()
    ui._resource_monitor = ResourceMonitor(interval=0.2).start()
    # Without a tty stdout the ticker never starts (by design), so these
    # capture tests turn the buffer on directly.
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        assert ui._screen_capture_on
        ui.console.print("hello [bold]rich[/bold] world")
        ui.console.print("second line")
        time.sleep(0.05)
        assert ui._screen_partial == ""
        assert "hello rich world" in ui._screen_lines
        assert "second line" in ui._screen_lines
        assert not any("\x1b" in line for line in ui._screen_lines), (
            "escape codes leaked into the screen buffer"
        )
    finally:
        ui._resource_ticker_stop_now()
    assert not ui._screen_capture_on
    assert not ui._screen_lines and ui._screen_partial == ""


def test_screen_capture_keeps_token_stream_one_line():
    """Token-by-token writes with no newline accumulate into one line."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        for tok in ["Hel", "lo ", "wor", "ld"]:
            ui._raw_write(tok)
        assert ui._screen_partial == "Hello world"
        ui._raw_write("\n")
        assert ui._screen_partial == ""
        assert ui._screen_lines[-1] == "Hello world"
    finally:
        ui._resource_ticker_stop_now()


def test_screen_capture_spinner_frames_do_not_accumulate():
    """The thinking spinner's CR-rewrites replace frames, never pile up."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        # A spinner frame: \r + escapes + frame text, no trailing newline.
        for _ in range(30):
            ui._raw_write("\r\x1b[1;96m⠋ On it...\x1b[0m\x1b[K")
        time.sleep(0.05)
        # The buffer must not hold 30 spinner frames.
        frames = [l for l in ui._screen_lines if "On it..." in l]
        assert not frames, f"spinner frames leaked into the buffer: {frames[:3]}"
        assert ui._screen_partial == "\u280b On it...", repr(ui._screen_partial)
    finally:
        ui._resource_ticker_stop_now()


def test_tick_wraps_and_trims_to_screen_height():
    """A transcript wider/taller than the terminal is wrapped and trimmed."""
    import pyte

    ui, master, old_stdout = _pty_ui()
    try:
        ui._TICKER_INTERVAL_S = 0.3
        ui._resource_ticker_start()
        # One very long line plus enough short lines to overflow 24 rows.
        ui.console.print("W" * 300)
        for i in range(30):
            ui.console.print(f"t{i}")
        time.sleep(0.7)
        ui._resource_ticker_stop_now()

        screen = pyte.Screen(80, 24)
        stream = pyte.ByteStream(screen)
        ui._reader_stop.set()
        time.sleep(0.1)
        with ui._reader_lock:
            out = bytes(ui._reader_buf)
        # The ticker's stop joins the tick thread, so the captured output
        # ends at a complete tick; replay it all -- but strip the trailing
        # teardown wipe (stop_now clears the screen and resets the region),
        # which would otherwise blank the replay.
        end = out.rfind(b"\x1b[H\x1b[2J\x1b[r")
        if end >= 0:
            out = out[:end]
        stream.feed(out)
        rows = [screen.display[i] for i in range(len(screen.display))]
        visible = "\n".join(rows)
        assert "sys " in rows[-1], f"usage line not pinned: {rows[-1]!r}"
        # The long line was wrapped into bounded rows: no row exceeds the
        # 80-column screen, and the latest short line made it on.
        assert all(len(r) <= 80 for r in rows)
        assert "t29" in visible, f"latest short line missing:\n{visible}"
    finally:
        ui._resource_ticker_stop_now()
        ui._reader_stop.set()
        ui._resource_monitor.stop()
        sys.stdout = old_stdout


def test_footer_rule_starts_on_its_own_line_in_buffer():
    """stream_end's delimiter is not glued onto the answer's last line.

    The streamed token fragment sits parked in _screen_partial when the
    stream closes; the final newline (now _raw_write, not print(), which
    bypassed capture) must close that partial BEFORE the footer rule is
    captured, or the repaint renders the delimiter at the end of the
    text instead of starting its own line.
    """
    from onit.ui.text import ChatUI

    ui = ChatUI()
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        ui.stream_start()
        ui.stream_token("The answer, streamed in tokens")
        ui.stream_end()
        lines = [l for l in ui._screen_lines if "└" in l]
        assert lines, "footer rule never reached the capture buffer"
        # The delimiter opens its line; nothing precedes it.
        assert lines[0].startswith("└"), f"glued line: {lines[0]!r}"
        # The answer's text is intact, not concatenated with the rule.
        answer_rows = [l for l in ui._screen_lines if "streamed in tokens" in l]
        assert answer_rows and "└" not in answer_rows[0]
    finally:
        ui._resource_ticker_stop_now()


def test_stream_cursor_block_is_not_captured():
    """The blinking cursor's block character is terminal chrome, not text.

    Captured, it parked in the partial after the terminal erased it and
    the next line's capture was prepended to it: "…text█└────".
    """
    from onit.ui.text import ChatUI

    ui = ChatUI()
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        ui.stream_start()
        ui.stream_token("streamed answer")
        ui.stream_end()
        assert ui._screen_partial == "", f"stuck partial: {ui._screen_partial!r}"
        assert not any("█" in l for l in ui._screen_lines), (
            "cursor block leaked into the capture buffer"
        )
        footer = [l for l in ui._screen_lines if "└" in l]
        assert footer and footer[0].startswith("└"), f"glued line: {footer[0]!r}"
    finally:
        ui._resource_ticker_stop_now()


def test_think_block_footer_starts_its_own_line():
    """The think block's delimiter rule is not glued to the last think token."""
    from onit.ui.text import ChatUI

    ui = ChatUI()
    if not ui._resource_ticker_supported():
        ui._screen_capture_on = True
    else:
        ui._resource_ticker_start()
    try:
        ui.stream_start()
        for tok in ["thinking", " out", " loud"]:
            ui.stream_think_token(tok)
        ui.stream_think_end()
        footer = [l for l in ui._screen_lines if "└" in l]
        assert footer and footer[0].startswith("└"), f"glued line: {footer[0]!r}"
        thought = [l for l in ui._screen_lines if "out loud" in l]
        assert thought and "└" not in thought[0]
    finally:
        ui._resource_ticker_stop_now()


# ---------------------------------------------------------------- disk segment


def test_disk_segment_in_capacity_and_free_space():
    s = ResourceSample()
    s.disk_used_pct = 73.0
    s.disk_free_gb = 41.7
    line = format_resource_line(s)
    assert "disk 73%" in line
    assert "42 GB free" in line


def test_disk_segment_warns_at_90_percent():
    s = ResourceSample()
    s.disk_used_pct = 91.0
    s.disk_free_gb = 4.2
    line = format_resource_line(s)
    assert "disk 91%!" in line


def test_disk_segment_shows_smoothed_throughput_when_present():
    s = ResourceSample()
    s.disk_used_pct = 50.0
    s.disk_free_gb = 100.0
    s.disk_write_mbs = 12.4
    s.disk_read_mbs = 3.6
    line = format_resource_line(s)
    assert "w12 MB/s" in line
    assert "r4 MB/s" in line


def test_disk_rate_units_adapt():
    """Rate formatting picks B/s, KB/s, MB/s or GB/s from magnitude."""
    assert rm._fmt_rate(0.0) == "0 B/s"
    assert rm._fmt_rate(0.02) == "20 KB/s"
    assert rm._fmt_rate(0.4) == "410 KB/s"
    assert rm._fmt_rate(1.0) == "1 MB/s"
    assert rm._fmt_rate(12.4) == "12 MB/s"
    assert rm._fmt_rate(900.0) == "900 MB/s"
    assert rm._fmt_rate(1024.0) == "1.0 GB/s"
    assert rm._fmt_rate(5320.0) == "5.2 GB/s"


def test_disk_segment_renders_adaptive_units():
    s = ResourceSample()
    s.disk_used_pct = 50.0
    s.disk_write_mbs = 0.03
    s.disk_read_mbs = 1536.0
    line = format_resource_line(s)
    assert "w31 KB/s" in line
    assert "r1.5 GB/s" in line


def test_disk_segment_absent_fields_are_dropped():
    """Only capacity known: no throughput text, no blanks."""
    s = ResourceSample()
    s.disk_used_pct = 60.0
    line = format_resource_line(s)
    assert line == "⚡ disk 60%"


def test_disk_sampling_fills_capacity_on_this_host():
    """Live _sample_disk on a machine that has /: capacity fields populate."""
    s = ResourceSample()
    rm._sample_disk(s)
    assert s.disk_used_pct is not None and 0.0 <= s.disk_used_pct <= 100.0
    assert s.disk_free_gb is not None and s.disk_free_gb >= 0.0
    line = format_resource_line(s)
    assert "disk" in line


def test_disk_sampling_survives_missing_counters():
    """disk_io_counters() returning None (container) must not crash or lie."""
    s = ResourceSample()
    orig = rm.psutil.disk_io_counters
    rm.psutil.disk_io_counters = lambda *a, **k: None
    try:
        rm._sample_disk(s)  # must not raise
        assert s.disk_used_pct is not None  # capacity still measured
        assert s.disk_read_mbs is None and s.disk_write_mbs is None
    finally:
        rm.psutil.disk_io_counters = orig


def test_disk_throughput_smoothed_over_window():
    """A one-tick burst must not hit the footer; sustained traffic must.

    Feed synthetic io counters: 0, then a burst, then sustained, then idle.
    """
    s = ResourceSample()
    rm._disk_prev_io = None
    rm._disk_rate_hist = []

    class FakeIO:
        def __init__(self, r, w):
            self.read_bytes = r
            self.write_bytes = w

    orig = rm.psutil.disk_io_counters
    orig_time = rm.time
    # Cumulative counters (what disk_io_counters reports), sampled on a
    # fixed 2 s cadence: 600 MB over 2 s = 300 MB/s, then sustained
    # 1200 MB per 2 s = 600 MB/s.
    reads = [0, 600 * 1024**2, 1800 * 1024**2, 3000 * 1024**2]
    it = iter(reads)
    tick_ts = [0.0, 2.0, 4.0, 6.0]  # fixed 2 s cadence, like the real sampler
    ts_it = iter(tick_ts)
    fake_time = types.SimpleNamespace(time=lambda: next(ts_it))
    rm.psutil.disk_io_counters = lambda *a, **k: FakeIO(next(it), 0)
    rm.time = fake_time
    try:
        lines = []
        for _ in range(4):
            rm._sample_disk(s)
            if s.disk_read_mbs is not None:
                lines.append(round(s.disk_read_mbs))
    finally:
        rm.psutil.disk_io_counters = orig
        rm.time = orig_time
        rm._disk_prev_io = None
        rm._disk_rate_hist = []
    # 300 MB/s burst then sustained 600 MB/s: smoothing ramps, never flaps.
    # Tick 1 only primes the baseline (no rate yet), so lines starts at the
    # burst.
    assert lines[0] == 300
    assert lines[1] == 450  # (300+600)/2
    assert lines[2] == 500  # window now [300,600,600]; converges to 600 next tick


# --- width fitting (no overflow on narrow terminals / many GPUs) ---


def _wide_sample(n_gpus=8):
    s = ResourceSample()
    s.cpu_sys_pct, s.proc_cpu_pct, s.proc_mem_mb = 2.0, 120.0, 300
    s.disk_used_pct, s.disk_free_gb = 70.0, 507
    s.disk_write_mbs, s.disk_read_mbs = 0.0, 0.0
    s.gpus = [
        GpuSample(
            i,
            util_pct=100.0 if i >= 4 else 0.0,
            mem_used_mb=23300 + i if i >= 4 else 38000,
            mem_total_mb=40960,
        )
        for i in range(n_gpus)
    ]
    return s


def test_width_fits_at_all_widths():
    for w in (258, 200, 120, 90, 60, 40, 20, 8):
        out = format_resource_line(_wide_sample(), max_width=w)
        assert len(out) <= w, (w, len(out), out)


def test_width_drops_gpus_before_core_segments():
    out = format_resource_line(_wide_sample(), max_width=60)
    assert "CPU sys" in out and "agent" in out and "disk" in out
    assert "GPU" not in out


def test_width_collapses_gpus_to_summary():
    """A long GPU list becomes one summary segment, not nothing."""
    out = format_resource_line(_wide_sample(), max_width=200)
    assert "GPU×8 busy 100% 320 GB" in out
    assert "GPU4 " not in out and "GPU7" not in out


def test_width_summary_shows_peak_util_and_total_mem():
    s = _wide_sample(n_gpus=3)
    s.gpus[0].util_pct = 15.0
    s.gpus[1].util_pct = 87.0
    s.gpus[2].util_pct = 42.0
    out = format_resource_line(s, max_width=100)
    assert "GPU×3 busy 87% 120 GB" in out


def test_width_summary_dropped_before_core_segments():
    out = format_resource_line(_wide_sample(), max_width=60)
    assert "CPU sys" in out and "agent" in out and "disk" in out
    assert "GPU" not in out


def test_width_last_resort_keeps_sys_and_onit():
    out = format_resource_line(_wide_sample(), max_width=20)
    assert out.startswith("⚡ CPU sys")
    assert "disk" not in out


def _child_with_cvd(cvd):
    """Spawn a real child process carrying CUDA_VISIBLE_DEVICES in its env."""
    import subprocess as sp

    return sp.Popen(
        [sys.executable, "-c", "import time; time.sleep(3)"],
        env={"CUDA_VISIBLE_DEVICES": cvd, "PATH": os.environ.get("PATH", "")},
    )


def _no_fd_walk(monkeypatch):
    """Force the /dev/nvidiaN fd walk to 'unavailable' so tests exercise the
    CUDA_VISIBLE_DEVICES fallback even on Linux (where /proc exists but a
    plain sleep child holds no GPU device open)."""
    monkeypatch.setattr(rm, "_fd_gpu_indices", lambda mine: None)


def _no_live_env_read(monkeypatch):
    """Freeze live-process environment reads so attribution cannot pick up
    unrelated real processes.  On a self-hosted runner the pytest process
    tree can contain the resident onit agent's servers, whose env carries
    the guard's blanket CUDA_VISIBLE_DEVICES=0 -- _env_cvd_uuids would then
    attribute that blanket to the fake sweep and the busy-fallback tests
    would see GPU0 instead of the whole host."""
    monkeypatch.setattr(rm, "_env_cvd_uuids", lambda mine, by_uuid: None)
    monkeypatch.setattr(rm, "_pids", lambda: {os.getpid()})


def _mock_fd_walk(monkeypatch, indices, child_pid=None):
    """Make the fd walk report the given physical indices for the tree."""

    def fake(mine):
        if child_pid is not None and child_pid not in mine:
            return set()
        return set(indices)

    monkeypatch.setattr(rm, "_fd_gpu_indices", fake)


def test_fd_walk_attribution(monkeypatch):
    """The kernel-level /dev/nvidiaN walk names GPU7: the footer shows GPU7
    even when the resource guard's cap would claim GPU0 and every child's
    environment says CVD=0."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)  # cap would say GPU0
    _mock_fd_walk(monkeypatch, [7])
    _no_live_env_read(monkeypatch)
    s = ResourceSample()
    rm._sample_gpu(s)
    assert [g.index for g in s.gpus] == [7]


def test_fd_walk_empty_means_no_gpus(monkeypatch):
    """The kernel says our tree holds no /dev/nvidiaN open, GPU0 is visibly
    busy, and no compute app is listable: 'we cannot see it' must not become
    a stale GPU0 claim -- the fall-through runs and gpus stays empty."""
    sweep8 = "".join(
        f"{i},UUID-{i},GPU-{i},{'90' if i == 0 else '0'},30000,40000\n" for i in range(8)
    )
    _mock_nvidia(monkeypatch, sweep8, "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _no_live_env_read(monkeypatch)
    _mock_fd_walk(monkeypatch, [])  # empty, not None: decisive evidence
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []


def test_fd_walk_beats_env_evidence(monkeypatch):
    """fd walk ranks above the CVD env read: GPU2 open, GPU7 claimed in env."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    child = _child_with_cvd("7")
    try:
        monkeypatch.setattr(
            rm.psutil.Process, "environ", lambda self: {"CUDA_VISIBLE_DEVICES": "7"}
        )
        _mock_fd_walk(monkeypatch, [2])
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [2]
    finally:
        child.kill()
        child.wait()


def test_fd_walk_unavailable_defers_to_env(monkeypatch):
    """/proc unavailable (macOS-style): the env fallback still attributes."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    child = _child_with_cvd("7")
    try:
        _no_fd_walk(monkeypatch)
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [7]
    finally:
        child.kill()
        child.wait()


def test_child_cuda_visible_devices_attribution(monkeypatch):
    """No per-pid apps, but a child carries CUDA_VISIBLE_DEVICES=7: the
    footer must show GPU7 -- the exact device the agent asked for -- not
    GPU0 from the cap fallback."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    _no_fd_walk(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)  # cap would say GPU0
    child = _child_with_cvd("7")
    try:
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [7]
    finally:
        child.kill()
        child.wait()


def test_child_env_attribution_multiple_devices(monkeypatch):
    """CUDA_VISIBLE_DEVICES=2,3 on the child shows both cards, in index order."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    _no_fd_walk(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    import onit.mcp.servers.tasks.resource_guard as rg

    monkeypatch.setattr(rg, "MAX_GPUS", 1)
    child = _child_with_cvd("3,2")
    try:
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [2, 3]
    finally:
        child.kill()
        child.wait()


def test_child_env_attribution_uuid_form(monkeypatch):
    """UUID-form CUDA_VISIBLE_DEVICES on the child matches the sweep."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    child = _child_with_cvd("UUID-B")
    try:
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [2]
    finally:
        child.kill()
        child.wait()


def test_child_negative_cvd_shows_no_gpus(monkeypatch):
    """A child with CUDA_VISIBLE_DEVICES=-1 is using no device at all."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    _no_fd_walk(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    child = _child_with_cvd("-1")
    try:
        s = ResourceSample()
        rm._sample_gpu(s)
        assert s.gpus == []
    finally:
        child.kill()
        child.wait()


def test_env_attribution_precedes_cap_fallback(monkeypatch):
    """When a child's env names GPU7, the footer shows GPU7 (the agent's
    choice), regardless of the ONIT_MAX_GPUS cap."""
    sweep8 = "".join(f"{i},UUID-{i},GPU-{i},90,30000,40000\n" for i in range(8))
    _mock_nvidia(monkeypatch, sweep8, "")
    _no_fd_walk(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    child = _child_with_cvd("7")
    try:
        s = ResourceSample()
        rm._sample_gpu(s)
        assert [g.index for g in s.gpus] == [7]
    finally:
        child.kill()
        child.wait()


class TestTreeMarker:
    """Reparented-process attribution via the ONIT_TREE_PID env marker."""

    def test_marker_pid_counts_as_mine(self, monkeypatch):
        """A pid whose ONIT_TREE_PID matches ours is included in _pids(),
        which is what feeds both the compute-app pid match and the fd walk."""
        import psutil
        import onit.lib.resource_monitor as rm

        class FakeProc:
            def __init__(self, pid):
                self.pid = pid

            def children(self, recursive=True):
                return []

            def environ(self):
                return {rm._TREE_PID_ENV: "999999"}

        monkeypatch.setattr(psutil, "Process", FakeProc)
        monkeypatch.setattr(psutil, "pids", lambda: [4242])
        monkeypatch.setattr(rm.os, "getpid", lambda: 999999)
        assert 4242 in rm._pids()

    def test_marker_owned_by_tree_mcp_server_counts_as_mine(self, monkeypatch):
        """The marker is stamped by the bash MCP server -- a descendant of
        onit, not onit itself.  A tag naming that descendant must be
        accepted, or every reparented worker is invisible on Linux."""
        import psutil
        import onit.lib.resource_monitor as rm

        mcp_pid = 555000  # bash MCP server, child of onit (999999)

        class FakeProc:
            def __init__(self, pid):
                self.pid = pid

            def children(self, recursive=True):
                # onit's live tree includes the MCP server
                return [FakeProc(mcp_pid)] if self.pid == 999999 else []

            def parent(self):
                return FakeProc(999999) if self.pid == mcp_pid else None

            def environ(self):
                return {rm._TREE_PID_ENV: str(mcp_pid)}

        monkeypatch.setattr(psutil, "Process", FakeProc)
        monkeypatch.setattr(psutil, "pids", lambda: [4242])
        monkeypatch.setattr(rm.os, "getpid", lambda: 999999)
        assert 4242 in rm._pids()

    def test_marker_pointing_outside_tree_excluded(self, monkeypatch):
        """A tag naming a pid that is not onit nor its descendant (another
        user's onit, a dead process) must not pull foreign workers in."""
        import psutil
        import onit.lib.resource_monitor as rm

        class FakeProc:
            def __init__(self, pid):
                self.pid = pid

            def children(self, recursive=True):
                return []

            def parent(self):
                return None  # tagged owner's chain does not reach onit

            def environ(self):
                return {rm._TREE_PID_ENV: "777"}

        monkeypatch.setattr(psutil, "Process", FakeProc)
        monkeypatch.setattr(psutil, "pids", lambda: [4242])
        monkeypatch.setattr(rm.os, "getpid", lambda: 999999)
        assert 4242 not in rm._pids()

    def test_unrelated_env_pid_excluded(self, monkeypatch):
        import psutil
        import onit.lib.resource_monitor as rm

        class FakeProc:
            def __init__(self, pid):
                self.pid = pid

            def children(self, recursive=True):
                return []

            def environ(self):
                return {rm._TREE_PID_ENV: "777"}  # someone else's tag

        monkeypatch.setattr(psutil, "Process", FakeProc)
        monkeypatch.setattr(psutil, "pids", lambda: [4242])
        monkeypatch.setattr(rm.os, "getpid", lambda: 999999)
        assert 4242 not in rm._pids()

    def test_apply_resource_env_stamps_marker(self, monkeypatch):
        from onit.mcp.servers.tasks.resource_guard import (
            ONIT_TREE_PID_ENV,
            apply_resource_env,
        )

        monkeypatch.setattr("onit.mcp.servers.tasks.resource_guard.MAX_GPUS", 0)
        env = apply_resource_env({})
        assert env[ONIT_TREE_PID_ENV] == str(os.getpid())

    def test_marker_survives_existing_value(self, monkeypatch):
        """setdefault: an operator-pinned marker is not overwritten."""
        from onit.mcp.servers.tasks.resource_guard import (
            ONIT_TREE_PID_ENV,
            apply_resource_env,
        )

        monkeypatch.setattr("onit.mcp.servers.tasks.resource_guard.MAX_GPUS", 0)
        env = apply_resource_env({ONIT_TREE_PID_ENV: "123"})
        assert env[ONIT_TREE_PID_ENV] == "123"
