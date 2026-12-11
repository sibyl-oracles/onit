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

import time

import pytest

from onit.lib.resource_monitor import (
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
    s.gpu_index = 0
    s.gpu_name = "Test GPU"
    s.gpu_util_pct = 45.0
    s.gpu_mem_used_mb = 2048.0
    s.gpu_mem_total_mb = 8192.0
    line = format_resource_line(s)
    assert "GPU0 45%" in line
    assert "2.0/8.0 GB" in line


def test_format_partial_gpu_fields_do_not_crash():
    s = ResourceSample()
    s.gpu_util_pct = 10.0  # no memory readings
    assert "GPU 10%" in format_resource_line(s)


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
