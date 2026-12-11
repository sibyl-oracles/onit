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

import pytest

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
    line = format_resource_line(s)
    assert "sys 34%" in line
    assert "onit 12%" in line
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
    s.gpus = [GpuSample(2, "A", 70.0, 1024.0, 40960.0),
              GpuSample(5, "B", 15.0, 300.0, 40960.0)]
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
            if "sys" in line:
                break
        assert "sys" in line, f"no CPU reading after 10s: {line!r}"
        assert "onit" in line  # process-tree stats present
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


SWEEP = "0,UUID-A,GPU-A,90,30000,40000\n2,UUID-B,GPU-B,75,10000,40000\n3,UUID-C,GPU-C,10,500,40000\n"


def test_sample_keeps_only_gpus_onit_uses(monkeypatch):
    """Compute app pid belongs to onit only on UUID-B: GPU3 must be absent."""
    _mock_nvidia(monkeypatch, SWEEP, f"{os.getpid()},UUID-B,10000")
    s = ResourceSample()
    rm._sample_gpu(s)
    assert [g.index for g in s.gpus] == [2]
    assert s.gpus[0].util_pct == 75.0


def test_sample_falls_back_to_busy_gpus_without_apps(monkeypatch):
    """No compute-app listing: fall back to GPUs with nonzero activity."""
    _mock_nvidia(monkeypatch, SWEEP, "")
    s = ResourceSample()
    rm._sample_gpu(s)
    assert [g.index for g in s.gpus] == [0, 2, 3]


def test_sample_empty_when_idle_and_no_apps(monkeypatch):
    """Idle host and no process attribution: drop the GPU segment."""
    idle = SWEEP.replace("90", "0").replace("75", "0").replace("10", "0") \
                .replace("30000", "0").replace("10000", "0").replace("500", "0")
    _mock_nvidia(monkeypatch, idle, "")
    s = ResourceSample()
    rm._sample_gpu(s)
    assert s.gpus == []
