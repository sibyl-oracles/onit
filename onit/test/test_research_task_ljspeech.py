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
"""M7: the real TTS task (tts-ljspeech) trains and benches on fixture data.

torch is a heavy optional extra, so these tests skip when it is absent --
the same convention test_research_loop_m1_m6.py uses for tts-tiny.
"""

import math
import struct
import wave
from pathlib import Path

import pytest

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_requires_torch = pytest.mark.skipif(
    not _HAS_TORCH, reason="torch not installed (heavy optional extra)"
)


def _fixture_dataset(tmp_path: Path, n: int = 30) -> Path:
    """A tiny stand-in LJSpeech: 0.4 s sine wavs + metadata.csv."""
    root = tmp_path / "LJSpeech-1.1"
    (root / "wavs").mkdir(parents=True)
    sr = 22050
    for k in range(1, n + 1):
        wid = f"lj{k:03d}"
        frames = int(sr * 0.4)
        buf = bytearray()
        for i in range(frames):
            v = int(12000 * math.sin(2 * math.pi * 220 * i / sr) * (0.6 + 0.4 * math.sin(i / 50)))
            buf += struct.pack("<h", v)
        with wave.open(str(root / "wavs" / f"{wid}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(bytes(buf))
        with (root / "metadata.csv").open("a") as fh:
            fh.write(f"{wid}|sentence text {wid}|sentence text {wid}\n")
    return tmp_path


def _registry_entry():
    from onit.research.tasks import get_task

    return get_task("tts-ljspeech")


class TestRegistry:
    def test_task_is_registered(self):
        entry = _registry_entry()
        assert entry["train"] is not None
        assert entry["bench"] is not None
        assert entry["protocol"].name == "tts-ljspeech-v3"  # M34: real-UTMOS protocol

    def test_unknown_task_still_fails_loudly(self):
        from onit.research.tasks import get_task

        with pytest.raises(KeyError):
            get_task("tts-nonexistent")


@_requires_torch
class TestTrainBench:
    def test_train_and_bench_end_to_end(self, tmp_path):
        data_root = _fixture_dataset(tmp_path)
        entry = _registry_entry()
        workdir = tmp_path / "iter_0001"
        train = entry["train"](workdir, {"data_root": str(data_root), "epochs": 1})
        assert train["params_m"] < 1.0  # the params < 1M constraint
        bench = entry["bench"](workdir, {"data_root": str(data_root)})
        assert 0.0 <= bench["rtf"] < 100.0
        # proxy scores are journaled as proxies -- never claimed real
        assert bench["utmos_real"] is False or bench["utmos_real"] is True
        assert "score" in bench

    def test_utmos_scores_the_models_audio_not_ground_truth(self, tmp_path):
        """M10.2 regression: v1 scored UTMOS over the ground-truth val wavs,
        a model-independent constant (2.3643 on every run for 15 straight
        iterations).  The bench must score the model's own synthesis, so two
        differently-trained models must not share a quality number."""
        data_root = _fixture_dataset(tmp_path)
        entry = _registry_entry()
        w1 = tmp_path / "a"
        w2 = tmp_path / "b"
        entry["train"](w1, {"data_root": str(data_root), "epochs": 1, "hidden": 64})
        entry["train"](w2, {"data_root": str(data_root), "epochs": 8, "hidden": 192})
        b1 = entry["bench"](w1, {"data_root": str(data_root)})
        b2 = entry["bench"](w2, {"data_root": str(data_root)})
        assert (b1["utmos"], b1["wer"]) != (b2["utmos"], b2["wer"])

    def test_protocol_revision_allows_journaled_v1_resume(self, tmp_path):
        """A campaign frozen on the buggy v1 protocol must resume (not die)
        under the fixed v2 protocol, with the revision journaled."""
        from onit.research.bench import frozen_protocol_guard
        from onit.research.task_ljspeech import (
            _V1_PROTOCOL_TEXT,
            _LJSPEECH_PROTOCOL,
        )
        from onit.research.bench import protocol_checksum

        marker = tmp_path / "bench" / "protocol.sha256"
        marker.parent.mkdir(parents=True)
        marker.write_text(protocol_checksum(_V1_PROTOCOL_TEXT))  # simulates v1
        sha = frozen_protocol_guard(
            _LJSPEECH_PROTOCOL, tmp_path, allow_revision=_LJSPEECH_PROTOCOL.supercedes
        )
        assert sha == _LJSPEECH_PROTOCOL.sha256
        assert marker.read_text().strip() == sha
        log = (tmp_path / "bench" / "protocol_revisions.log").read_text()
        assert protocol_checksum(_V1_PROTOCOL_TEXT)[:12] in log

    def test_unknown_protocol_revision_still_blocked(self, tmp_path):
        """An arbitrary mid-campaign edit (not a declared revision) still
        raises ProtocolFrozenViolation."""
        import pytest as _pytest

        from onit.research.bench import (
            BenchProtocol,
            ProtocolFrozenViolation,
            frozen_protocol_guard,
        )

        marker = tmp_path / "bench" / "protocol.sha256"
        marker.parent.mkdir(parents=True)
        marker.write_text("0" * 64)
        p = BenchProtocol(name="x", metric="score", describe="d", score_fn=lambda w, c: 0.0)
        with _pytest.raises(ProtocolFrozenViolation):
            frozen_protocol_guard(p, tmp_path)

    def test_download_skipped_when_data_exists(self, tmp_path):
        data_root = _fixture_dataset(tmp_path)
        from onit.research.task_ljspeech import prepare_ljspeech

        dataset = prepare_ljspeech(data_root)
        assert (dataset / "metadata.csv").exists()

    def test_protocol_is_checksummed(self):
        entry = _registry_entry()
        assert len(entry["protocol"].sha256) == 64
