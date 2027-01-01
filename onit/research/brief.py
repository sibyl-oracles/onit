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
"""Brief parser (M8): turn a prose research statement into a campaign spec.

``\\research mode on "train a TTS model with UTMOSv2 >= 4.3, params < 1M, RTF
< 1.0, WER less than 3%"`` must not merely echo the goal back -- mode-on now
writes the campaign.yaml it names and launches the loop.  This module is the
prose -> spec translator: it extracts the target metric, the goal and every
hard constraint it can recognize, and fails loudly listing what it could not
parse so the user can restate or supply a hand-written spec.

What it recognizes:
  metric goal:   ``UTMOSv2 >= 4.3``, ``MOS >= 4.3``, ``WER < 3%`` ...
  constraints:   ``params < 1M``, ``RTF < 1.0``, ``WER < 3%``,
                 ``WER less than 3%``, ``UTMOSv2 >= 4.3``
  task:          any mention of ``LJSpeech``/``TTS`` maps to ``tts-ljspeech``
                 (M7); a brief naming neither falls back to ``null``.
"""

from __future__ import annotations

import re
from typing import Any

from onit.research.spec import SpecError

# metric name -> the constraint key the controller checks (campaign.py).
# Aliases are lowercased; "UTMOSv2" and "UTMOS" both pin ``utmos``.
_METRIC_ALIASES = {
    "utmosv2": "utmos",
    "utmos": "utmos",
    "mos": "utmos",
    "params": "params",
    "parameters": "params",
    "params_m": "params",
    "rtf": "rtf",
    "wer": "wer",
}

_TASK_HINTS = (
    ("ljspeech", "tts-ljspeech"),
    ("tts", "tts-ljspeech"),
    ("speech synthesis", "tts-ljspeech"),
)

# "params < 1M", "params under 1M", "RTF < 1.0", "WER less than 3%",
# "UTMOSv2 >= 4.3".  The name alternatives are listed longest-first so
# ``utmosv2`` wins over ``utmos`` and ``utmos`` over the ``mos`` inside it.
_CONSTRAINT_RE = re.compile(
    r"(?P<name>utmosv2|utmos|params_m|parameters|params|rtf|wer|mos)\s*"
    r"(?P<op><=|>=|<|>|under|less\s+than|at\s+most|no\s+more\s+than|"
    r"at\s+least|above|over|below)\s*(?P<value>[\d.]+)\s*"
    r"(?P<unit>%|M|million)?",
    re.IGNORECASE,
)

_OP_WORDS = {
    "under": "<",
    "less than": "<",
    "below": "<",
    "at most": "<=",
    "no more than": "<=",
    "at least": ">=",
    "above": ">",
    "over": ">",
}


def parse_brief(brief: str, *, campaign_id: str | None = None) -> dict[str, Any]:
    """Prose -> a campaign-spec dict.  Raises SpecError naming the gap.

    The first recognized metric becomes the target; every other recognized
    metric becomes a hard constraint.
    """
    text = " ".join(str(brief).split())
    if not text:
        raise SpecError("brief: empty -- state the goal and its constraints")

    # collect every "metric op value [unit]" occurrence
    found: list[tuple[str, str, float, str | None]] = []
    for m in _CONSTRAINT_RE.finditer(text):
        raw_name = m.group("name").lower()
        name = _METRIC_ALIASES.get(raw_name)
        if name is None:
            continue
        op_word = " ".join(m.group("op").lower().split())
        op = (
            m.group("op")
            if m.group("op") in (">=", "<=", ">", "<")
            else _OP_WORDS.get(op_word, "<")
        )
        value = float(m.group("value"))
        unit = (m.group("unit") or "").lower() or None
        found.append((name, op, value, unit))
    if not found:
        raise SpecError(
            "brief: no parsable 'metric op value' -- e.g. 'UTMOSv2 >= 4.3, "
            "params < 1M, RTF < 1.0, WER less than 3%'"
        )

    # target metric: the first occurrence; the rest become constraints.
    target_name, target_op, target_value, target_unit = found[0]
    target = {
        "metric": target_name,
        "goal": _goal_text(target_op, target_value, target_unit),
    }
    constraints: dict[str, str] = {}
    for name, op, value, unit in found[1:]:
        constraints.setdefault(name, _goal_text(op, value, unit))
    # The target is also a hard constraint (the plan: the goal is pinned).
    constraints[target_name] = _goal_text(target_op, target_value, target_unit)

    task = "null"
    lowered = text.lower()
    for hint, task_name in _TASK_HINTS:
        if hint in lowered:
            task = task_name
            break

    return {
        "id": campaign_id or _slug(text),
        "task": task,
        "target": target,
        "constraints": constraints,
        "budget": {
            # M12: 30 iterations is the null fixture's budget; a real ML
            # task needs room to move the metric (and every brief-set
            # campaign that hit 30 with best=- was stopped by this).
            "max_iterations": 200,
            "wall_clock": "24h",
        },
        "stop": {
            "on_plateau": {"window": 5, "pivot": True},
            "on_regression": {"patience": 3},
        },
        "plan": {"push_to_git": True, **_repo_from_brief(text)},
    }


def parse_brief_phased(brief: str, *, campaign_id: str | None = None) -> dict[str, Any]:
    """parse_brief + the M23 phased rollout: plan-only by default.

    The user asked to enable the research-loop features one at a time,
    starting with research -> analysis -> plan -> push, and to stop there.
    The prose-to-spec translator honors that: a brief-set campaign now
    writes ``phases: [research, plan]`` -- the campaign researches,
    analyzes, writes and pushes the comprehensive plan, and stops with
    status "planned".  The iterate phase is enabled by editing the spec
    (``phases: [research, plan, iterate]``) or by code, not by a flag the
    model can flip.
    """
    spec = parse_brief(brief, campaign_id=campaign_id)
    spec["phases"] = ["research", "plan"]
    return spec


def _repo_from_brief(text: str) -> dict[str, Any]:
    """A ``repo`` key when the brief names a GitHub repository to create.

    Recognizes ``private repo named <owner>/<name>`` (and ``repo named``,
    ``repository named``) so M20 can wire the campaign root's PLAN.md to
    that remote instead of letting the plan die inside the campaign dir.
    """
    m = re.search(
        r"(?:private\s+)?(?:repo(?:sitory)?\s+named\s+)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
        text,
        re.IGNORECASE,
    )
    if not m:
        return {}
    return {"repo": m.group(1).strip().rstrip(".")}


def _goal_text(op: str, value: float, unit: str | None) -> str:
    """Spec-goal text ('>= 4.3', '< 3%', '< 1M') from a parsed constraint."""
    if unit == "%":
        return f"{op} {value:g}%"
    if unit in ("m", "million"):
        return f"{op} {value:g}M"
    return f"{op} {value:g}"


def _slug(text: str) -> str:
    """A safe campaign id from the brief's first words."""
    words = re.findall(r"[A-Za-z0-9]+", text.lower())[:4]
    slug = "-".join(words) or "campaign"
    return slug[:48]
