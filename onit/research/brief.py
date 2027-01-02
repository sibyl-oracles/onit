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
from typing import Any, Callable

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


def parse_brief_phased(
    brief: str,
    *,
    campaign_id: str | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """parse_brief + phased rollout.  Since M32 a brief-set campaign runs
    the full arc (research -> plan -> iterate); set ``phases`` by hand in
    the spec for plan-only.

    The user asked to enable the research-loop features one at a time.
    That rollout is complete: since M32 the brief-set campaign runs the
    full arc -- research, analyze, write and push the comprehensive plan,
    then keep PLAN.md updated with measured progress every iteration
    (the plan is the binding contract) -- and iterates until the target
    is met or a stop condition fires.

    M30: ``progress`` receives one event per launch step as it happens --
    the brief parse, the GitHub owner resolution (a network call that used
    to run silently inside ``parse_brief``), and the spec write.  The UI
    streams these so the launch is visible from the first second.
    """
    if progress is not None:
        try:
            progress({"event": "launch", "phase": "brief"})
        except Exception:  # noqa: BLE001 -- progress must not break the launch
            pass
    spec = parse_brief(brief, campaign_id=campaign_id)
    if progress is not None:
        try:
            progress({"event": "launch", "phase": "brief", "task": spec.get("task")})
        except Exception:  # noqa: BLE001
            pass
    plan_cfg = spec.get("plan") or {}
    repo = plan_cfg.get("repo")
    if progress is not None and repo:
        try:
            if "/" in repo:
                progress({"event": "launch", "phase": "repo_named", "repo": repo})
            else:
                # A bare name was already resolved inside parse_brief (the
                # silent network call); announce what it resolved to.
                progress(
                    {
                        "event": "launch",
                        "phase": "repo_resolved",
                        "repo": repo,
                        "error": plan_cfg.get("repo_error"),
                    }
                )
        except Exception:  # noqa: BLE001
            pass
    # M32: the brief-set campaign now runs the full arc.  PLAN.md is the
    # binding contract: written in the plan phase, then updated with the
    # current progress block every iteration and pushed, so the published
    # plan always reflects reality.  Set ``phases: [research, plan]`` by
    # hand for the plan-only behavior.
    spec["phases"] = ["research", "plan", "iterate"]
    return spec


def _repo_from_brief(text: str) -> dict[str, Any]:
    """A ``repo`` key when the brief names a GitHub repository to create.

    Recognizes ``private repo named <owner>/<name>`` (and ``repo named``,
    ``repository named``) so M20 can wire the campaign root's PLAN.md to
    that remote instead of letting the plan die inside the campaign dir.
    M28: a bare name is also accepted -- ``create a private github repo
    tts-loop`` -- because that is how people actually write briefs.  A bare
    name (no ``owner/``) is resolved against the authenticated GitHub user
    via ``GET /user``; when that probe fails (no token / offline), the bare
    name is rejected loudly here instead of publishing nowhere with
    ``push: skipped``.
    """
    m = re.search(
        r"(?:private\s+)?(?:repo(?:sitory)?\s+named\s+)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        return {"repo": m.group(1).strip().rstrip(".")}
    # M28: bare-repo phrasings -- "create a private github repo tts-loop",
    # "create private repo named tts-loop", "github repo <name>".  And the
    # terse form the tts-loop brief actually used, with no "repo" keyword
    # at all: "create private github tts-loop".
    m = re.search(
        r"(?:private\s+)?(?:github\s+)?repo(?:sitory)?\s+"
        r"(?:named\s+)?([A-Za-z0-9_.-]+)(?:\s|$)",
        text,
        re.IGNORECASE,
    )
    name = None
    if m and m.group(1).lower() not in _REPO_STOPWORDS:
        name = m.group(1)
    if name is None:
        m = re.search(
            r"(?:create|make|new)\s+(?:a\s+)?(?:private\s+)?github\s+"
            r"([A-Za-z0-9_.-]+)",
            text,
            re.IGNORECASE,
        )
        if m and m.group(1).lower() not in _REPO_STOPWORDS:
            name = m.group(1)
    if name is None:
        return {}
    return _resolve_repo_name(name.strip().rstrip("."))


def _resolve_repo_name(name: str) -> dict[str, Any]:
    """A bare repo name -> owner/name via the authenticated GitHub user.

    M28: ``ensure_repo_remote`` requires ``owner/name``; a bare name with no
    resolvable owner used to fall through to ``push: skipped`` -- the silent
    failure that lost the tts-loop plan.  Unresolvable is now loud
    (``repo_error`` travels into the spec and the campaign report).
    """
    if "/" in name:
        return {"repo": name}
    owner = _github_login()
    if not owner:
        return {
            "repo": name,
            "repo_error": (
                f"repo '{name}' is a bare name and no GitHub token is available"
                " to resolve the owner -- set GITHUB_TOKEN or run 'onit setup'"
            ),
        }
    return {"repo": f"{owner}/{name}"}


def _github_login() -> str:
    """The authenticated GitHub user's login, '' when unresolvable."""
    import os
    import urllib.request

    tok = os.environ.get("GITHUB_TOKEN")
    if not tok:
        try:
            from onit.setup import get_secret

            tok = get_secret("github_token") or ""
        except Exception:  # noqa: BLE001 - keyring absence is not fatal
            tok = ""
    if not tok:
        tok = _git_credential_token()
    if not tok:
        return ""
    try:
        req = urllib.request.Request(
            "https://api.github.com/user",
            headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            import json as _json

            return str(_json.loads(resp.read() or b"{}").get("login") or "")
    except Exception:  # noqa: BLE001 - offline is not fatal here
        return ""


def _git_credential_token() -> str:
    """M28: the token macOS git itself uses (``git credential fill``).

    The keychain copy can go stale (rotation, expiry) while git keeps
    authenticating through its credential store -- trusting the keychain
    alone then 401s every API call.  Asking git for the credential it
    actually uses closes that gap.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True,
            text=True,
            timeout=30,
        )
        for line in out.stdout.splitlines():
            if line.startswith("password="):
                return line[len("password=") :].strip()
    except Exception:  # noqa: BLE001 - helper absence is not fatal
        pass
    return ""


_REPO_STOPWORDS = frozenset(
    {"named", "called", "called", "on", "in", "github", "private", "public", "new", "a", "the"}
)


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
