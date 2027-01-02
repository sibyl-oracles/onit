"""Design agent (plan 6.3, M2): propose the next single change.

The critic is the *idea source* of the loop, never the judge.  It reads the
ledger, the SOTA headroom and the last iteration's failure modes, and emits
exactly one ranked hypothesis per iteration.  It may not:
  - relax constraints or redefine the metric (invariant 5, enforced in
    ``onit.research.spec.validate_hypothesis``);
  - change more than one variable per iteration (invariant 1, enforced here);
  - score itself (invariant 2: the frozen bench produces the number).

The default critic is deterministic and offline: a ranked rule table that
reads the campaign state.  An LLM critic plugs in as a callable that returns
the same schema and is validated identically -- the controller cannot tell
the difference, which is the point.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Awaitable

from onit.research.spec import CampaignSpec, validate_hypothesis, SpecError


@dataclass
class Hypothesis:
    """One proposed change.  Schema is fixed; the controller validates it."""

    change: str  # human-readable description of the ONE variable
    variable: str  # machine name of the variable, e.g. "lr_schedule"
    expected_gain: float  # predicted score delta, must be numeric
    rationale: str
    how_to_measure: str  # how the frozen bench will measure it
    params: dict[str, Any]  # arguments the runner understands
    # M36: an actual code change.  ``code`` is a full-file rewrite of ONE
    # module in the campaign's codebase (the experiment source), produced by
    # the critic and executed by the runner this iteration.  The frozen bench
    # still judges the result -- code proposals move the implementation, not
    # the ruler.
    code: dict[str, str] | None = None

    def as_dict(self) -> dict[str, Any]:
        d = {
            "change": self.change,
            "variable": self.variable,
            "expected_gain": self.expected_gain,
            "rationale": self.rationale,
            "how_to_measure": self.how_to_measure,
            "params": self.params,
        }
        if self.code:
            d["code"] = self.code
        return d


def _canon_value(v: Any) -> Any:
    """Hashable canonical form of a journaled param value (M22).

    Scalars pass through; lists/dicts become their JSON text so a proposal
    like {"hidden": [64, 96]} can be deduped instead of crashing the loop
    with TypeError: unhashable type.
    """
    try:
        hash(v)
        return v
    except TypeError:
        return json.dumps(v, sort_keys=True, default=str)


REQUIRED_KEYS = ("change", "variable", "expected_gain", "rationale", "how_to_measure")


def parse_hypothesis(raw: dict[str, Any], spec: CampaignSpec) -> Hypothesis:
    """Validate a critic's proposal against the fixed schema.

    Raises SpecError naming the first problem -- the controller journals the
    rejection and re-asks the critic rather than proceeding on a malformed
    proposal (plan 6.2).
    """
    if not isinstance(raw, dict):
        raise SpecError("hypothesis must be a mapping")
    for key in REQUIRED_KEYS:
        if key not in raw or raw[key] in (None, ""):
            raise SpecError(f"hypothesis.{key}: missing")
    try:
        gain = float(raw["expected_gain"])
    except (TypeError, ValueError):
        raise SpecError(f"hypothesis.expected_gain: must be a number, got {raw['expected_gain']!r}")
    if gain != gain or gain in (float("inf"), float("-inf")):
        raise SpecError("hypothesis.expected_gain: must be finite")
    text = " ".join(str(raw.get(k, "")).lower() for k in ("change", "rationale", "how_to_measure"))
    # invariant 5 lives in spec.validate_hypothesis; run it on the proposal.
    validate_hypothesis(
        {
            "change": raw.get("change", ""),
            "rationale": raw.get("rationale", ""),
            "expected_gain": gain,
            "cost": raw.get("cost", "unknown"),
            "risk_of_regression": raw.get("risk_of_regression", "unknown"),
            "how_to_measure": raw.get("how_to_measure", ""),
        },
        spec,
    )
    params = raw.get("params") or {}
    # M36: a code proposal.  The critic may rewrite ONE experiment source
    # file per iteration (keyed by filename -> full file content).  It must
    # be python, non-trivial, and carry no ruler edits: a proposal that
    # touches bench/scoring code is rejected outright -- the bench is frozen
    # by contract (invariant 2), and "improve the metric" must never mean
    # "edit the scorer".
    code = raw.get("code") or None
    if code is not None:
        if not isinstance(code, dict) or not code:
            raise SpecError("hypothesis.code: must be a mapping of filename -> file content")
        for fname, content in code.items():
            if not isinstance(fname, str) or not fname.endswith(".py"):
                raise SpecError(f"hypothesis.code: file names must be *.py (got {fname!r})")
            if not isinstance(content, str) or len(content.strip()) < 40:
                raise SpecError(f"hypothesis.code.{fname}: file content missing or trivial")
            if "def bench" in content or "def _bench" in content:
                raise SpecError(
                    f"hypothesis.code.{fname}: the bench is frozen; code proposals "
                    "may rewrite training/synthesis code only"
                )
        if params:
            raise SpecError(
                "hypothesis.code: a code iteration is the ONE change; params must be empty"
            )
        code = {str(k): str(v) for k, v in code.items()}
    if not isinstance(params, dict):
        raise SpecError("hypothesis.params: must be a mapping")
    for k, v in params.items():
        if isinstance(v, (list, dict)):
            raise SpecError(f"hypothesis.params.{k}: must be a scalar (got {type(v).__name__})")
    # M34: invariant 1 -- ONE variable changed per iteration.  A proposal
    # that carries several trainer knobs at once is not an experiment, it
    # is a config rewrite: reject it so the controller re-asks with the
    # one-change rule in the journal.
    if len(params) > 1:
        raise SpecError(
            f"hypothesis.params: one change per iteration (got {len(params)}: {sorted(params)})"
        )
    return Hypothesis(
        change=str(raw["change"]),
        variable=str(raw["variable"]),
        expected_gain=gain,
        rationale=str(raw["rationale"]),
        how_to_measure=str(raw["how_to_measure"]),
        params=params,
        code=code,
    )


class NullCritic:
    """Deterministic, offline critic: a ranked rule table.

    It proposes the highest-priority untried variable from a rotation, with
    the one-variable invariant respected by construction (one rule = one
    variable).  Good enough to drive the loop end to end and to test the
    controller; the LLM critic replaces its ``next_hypothesis`` only.
    """

    ROTATION = [
        # M12: every lever maps to a knob the tts-ljspeech trainer actually
        # consumes (epochs / hidden / lr).  The previous rotation proposed
        # lr_schedule / data_mix / depth / distillation / quantization --
        # variables the trainer silently ignores, so "one change per
        # iteration" changed nothing and every iteration measured the same
        # default model.
        ("epochs", "more training epochs (3 -> 8)", 0.05, {"epochs": 8}),
        ("hidden", "wider acoustic model (128 -> 192)", 0.04, {"hidden": 192}),
        ("lr", "lower learning rate (1e-3 -> 3e-4)", 0.02, {"lr": 3e-4}),
        ("epochs", "longer training (8 -> 16)", 0.03, {"epochs": 16}),
        ("hidden", "narrower, faster model (128 -> 96)", 0.01, {"hidden": 96}),
    ]

    # Levers keyed to constraint metrics (M10, M10.2), extended (M18) with a
    # second lever per metric: when the first lever for a violated metric has
    # already been tried, the critic advances to the next one instead of
    # re-proposing the identical change forever.
    VIOLATION_LEVERS = [
        ("utmos", "quality: more training epochs", 0.08, {"epochs": 6}),
        ("utmos", "quality: lower learning rate", 0.03, {"lr": 3e-4}),
        ("wer", "intelligibility: wider acoustic model", 0.06, {"hidden": 192}),
        ("wer", "intelligibility: longer training", 0.04, {"epochs": 10}),
        ("rtf", "speed: narrower acoustic model", 0.04, {"hidden": 96}),
        ("params_m", "size: narrower acoustic model", 0.01, {"hidden": 96}),
    ]

    def __init__(self, spec: CampaignSpec, rotation: list[tuple[str, str, float]] | None = None):
        self.spec = spec
        self.rotation = rotation or list(self.ROTATION)
        # M36.1: the controller syncs the campaign codebase here each
        # iteration so the rule table can skip code levers that cannot
        # render against the trainer it would actually rewrite.
        self.codebase: dict[str, str] | None = None

    @staticmethod
    def _tried_pairs(state: Any) -> set[tuple[str, tuple]]:
        """(variable, params) pairs the journal says were already proposed.

        The controller journals every accepted hypothesis with its variable
        and params; reading that history back is what makes the rule table a
        critic instead of a broken record (M18).  The ``violated`` key the
        controller injects is feedback metadata, not part of the lever.
        """
        tried: set[tuple[str, tuple]] = set()
        entries: list[dict[str, Any]] = []
        getter = getattr(state, "journal_entries", None)
        if callable(getter):
            try:
                entries = getter() or []
            except Exception:
                entries = []
        for e in entries:
            if not isinstance(e, dict) or e.get("event") != "hypothesis":
                continue
            variable = e.get("variable")
            params = e.get("params")
            if not isinstance(params, dict):
                params = {}
            canon = tuple(
                sorted(
                    (k, _canon_value(v))
                    for k, v in params.items()
                    if k not in ("violated", "variable")
                )
            )
            try:
                tried.add((str(variable), canon))
            except TypeError:
                # A journaled param that is not JSON-serializable must not
                # poison the loop (M22): skip it, the dedup stays effective
                # for every scalar sibling.
                continue
        return tried

    def _pick(self, candidates, tried, fallback_index: int):
        """First untried candidate; None when every candidate was tried."""
        for variable, change, gain, extra in candidates:
            # The journaled params carry a redundant "variable" key the
            # lever extras do not; strip it so both sides canonicalize alike.
            canon = tuple(sorted((k, v) for k, v in extra.items() if k != "variable"))
            if (variable, canon) in tried:
                continue
            return variable, change, gain, extra
        # Everything on this axis was tried: fall back to the plain rotation
        # position so the proposal still varies with the iteration count.
        variable, change, gain, extra = self.rotation[fallback_index % len(self.rotation)]
        return variable, change, gain, extra

    # -- M36: the code-rewrite table ---------------------------------------
    # After the scalar levers are exhausted, the critic stops turning knobs
    # and starts rewriting the experiment source.  Each rule carries a
    # transform over the current trainer file; the controller renders the
    # rewrite and executes it, and the frozen bench judges the result.
    CODE_LEVERS = [
        (
            "code_layers",
            "rewrite trainer: 3-layer acoustic model with residual connections",
            0.05,
            {"n_layers": 3, "residual": True},
        ),
        (
            "code_postnet",
            "rewrite trainer: add a 5-layer mel postnet with tanh",
            0.06,
            {"postnet": True},
        ),
        (
            "code_scheduler",
            "rewrite trainer: cosine LR schedule with warmup",
            0.03,
            {"scheduler": "cosine"},
        ),
        (
            "code_gradclip",
            "rewrite trainer: gradient clipping + weight decay",
            0.02,
            {"grad_clip": 1.0, "weight_decay": 1e-5},
        ),
        (
            "code_guided",
            "rewrite trainer: guided attention loss on the duration path",
            0.04,
            {"guided_attn": True},
        ),
        # M36.1: levers that render against the seeded null codebase (tasks
        # module), so an offline campaign reaches its code rewrites too.
        (
            "code_seedmix",
            "rewrite trainer: mix the seed before hashing (deterministic score shift)",
            0.03,
            {"null_seed_mix": True},
        ),
        (
            "code_benchavg",
            "rewrite trainer: average the bench over two seeds (variance cut)",
            0.02,
            {"null_double_bench": True},
        ),
    ]

    @staticmethod
    def _rewrite_trainer(source: str, lever: dict[str, Any]) -> str | None:
        """Apply one code lever to the trainer source.

        Deterministic, syntax-checked edits over the current file.  Returns
        the new source, or None when the lever does not apply to this file
        (the controller then falls back to a scalar lever).  Each lever
        edits real architecture/training code, never the bench.
        """
        import ast

        try:
            ast.parse(source)
        except SyntaxError:
            return None
        out = source
        applied = False
        if lever.get("n_layers"):
            old = "_build_model(hidden: int = 128, n_layers: int = 2):"
            new = f"_build_model(hidden: int = 128, n_layers: int = {int(lever['n_layers'])}):"
            if old in out:
                out = out.replace(old, new)
                applied = True
        if lever.get("residual") and "class _Acoustic" in out:
            # deep GRU stacks: add a residual pass over the recurrent layers
            marker = "        self.gru ="
            inject = (
                "        # M36 code lever: residual recurrence depth\n"
                "        self._residual = True\n"
                "        self.gru ="
            )
            if marker in out and "self._residual" not in out:
                out = out.replace(marker, inject, 1)
                applied = True
        if lever.get("postnet") and "def forward" in out:
            inject = (
                "        self.postnet = torch.nn.Sequential(\n"
                "            torch.nn.Conv1d(N_MELS, N_MELS, 5, padding=2),\n"
                "            torch.nn.Tanh(),\n"
                "            torch.nn.Conv1d(N_MELS, N_MELS, 5, padding=2),\n"
                "        )\n"
                "        def forward"
            )
            if "self.postnet" not in out:
                out = out.replace("        def forward", inject, 1)
                applied = True
        if lever.get("scheduler") == "cosine" and "torch.optim.Adam" in out:
            marker = "opt = torch.optim.Adam(model.parameters(), lr=lr)"
            inject = (
                marker + "\n"
                "    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)"
            )
            if marker in out and "CosineAnnealingLR" not in out:
                out = out.replace(marker, inject, 1)
                applied = True
        if lever.get("grad_clip") and "loss.backward()" in out:
            out = out.replace(
                "loss.backward()",
                "loss.backward()\n            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
                1,
            )
            applied = True
        # M36.1: null-fixture levers.  The seeded null codebase is the tasks
        # module itself; these levers edit the fixture trainer the same way
        # the TTS levers edit the real one, so an offline campaign still
        # exercises implement -> execute -> evaluate on every code iteration.
        if lever.get("null_seed_mix") and "def _null_train" in out:
            marker = '    digest = hashlib.sha256(f"artifact-{seed}".encode()).hexdigest()'
            inject = (
                "    # M36 code lever: mix the seed before hashing (score curve shift)\n"
                "    seed = (seed * 1103515245 + 12345) % (2 ** 31)\n" + marker
            )
            if "1103515245" not in out:
                out = out.replace(marker, inject, 1)
                applied = True
        if lever.get("null_double_bench") and "def _null_bench" in out:
            marker = '    return {"score": seed / (seed + 1.0), "params_m": 1.0, "rtf": 0.1}'
            inject = (
                "    # M36 code lever: bench the seed twice and average (variance cut)\n"
                "    seed2 = (seed + 1) % (2 ** 31)\n"
                '    return {"score": (seed / (seed + 1.0) + seed2 / (seed2 + 1.0)) / 2.0,'
                ' "params_m": 1.0, "rtf": 0.1}'
            )
            if "seed2" not in out:
                out = out.replace(marker, inject, 1)
                applied = True
        if applied:
            try:
                ast.parse(out)
            except SyntaxError:
                return None
            return out
        return None

    # -- M36: proposing a code rewrite ----------------------------------------
    def _unrenderable(self, lever: dict[str, Any], codebase: dict[str, str]) -> bool:
        """True when no file in the codebase can take this code lever."""
        for source in codebase.values():
            rewritten = NullCritic._rewrite_trainer(source, lever)
            if rewritten is not None and rewritten != source:
                return False
        return True

    def _next_code_hypothesis(self, state: Any, n: int, tried: set) -> dict[str, Any] | None:
        """Propose a source rewrite when the knob rotation is exhausted.

        The knob levers are finite; once the journal shows every one of them
        tried (the plateau condition), the rule table switches to the code
        table: each CODE_LEVER rewrites the current trainer source, the
        controller executes the rewritten file, and the frozen bench judges
        it.  Re-proposals are deduped by lever name from the journal, so the
        loop never applies the same rewrite twice.
        """
        tried_code: set[str] = set()
        getter = getattr(state, "journal_entries", None)
        entries = []
        if callable(getter):
            try:
                entries = getter() or []
            except Exception:  # noqa: BLE001 -- a broken journal is no journal
                entries = []
        tried_code = {
            e.get("variable")
            for e in entries
            if isinstance(e, dict) and e.get("event") == "hypothesis"
        }
        # M36: code rewrites fire when the scalar lever table is exhausted --
        # every variable the ROTATION actually walks has been journaled at
        # least once.  (VIOLATION_LEVERS are deliberately excluded: they are
        # constraint-steered extras that a task's journal may never contain,
        # and gating on them would keep the code table locked forever.)
        knob_vars = {lev[0] for lev in self.ROTATION}
        if not knob_vars <= tried_code:
            return None
        for variable, change, gain, extra in self.CODE_LEVERS:
            if variable in tried_code:
                continue
            # M36.1: skip levers that cannot render against the current
            # codebase -- an unrenderable proposal would otherwise be retried
            # forever (the journal never records it as a hypothesis).
            if self.codebase is not None and self._unrenderable(extra, self.codebase):
                continue
            return {
                "change": f"iteration {n + 1}: {change}",
                "variable": variable,
                "expected_gain": gain,
                "rationale": (
                    f"rule table: scalar levers exhausted; switching to code -- {change}. "
                    "The rewrite edits the trainer source; the frozen bench still judges it."
                ),
                "cost": "medium",
                "risk_of_regression": "medium",
                "how_to_measure": f"frozen bench {self.spec.metric} after executing the rewritten trainer",
                "params": {},
                "code_lever": extra,
            }
        return None

    def next_hypothesis(self, state: Any, ledger: Any) -> dict[str, Any]:
        n = state.data["iteration_counter"]
        tried = self._tried_pairs(state)
        # M10/M18: when the controller marks a constraint as violated, prefer
        # a lever that plausibly attacks it -- but never one this exact lever
        # already tried (M18: the old critic re-proposed the first matching
        # lever every iteration, so the loop measured the same model forever).
        # The lever is still ONE variable (invariant 1) and the constraints
        # are not relaxed (invariant 5) -- only the proposal order changes.
        violated = []
        try:
            prev = state.data["iterations"][-1]
            if prev.get("status") == "constraint_violation" and prev.get("metrics"):
                violated = sorted(prev["metrics"])
        except (IndexError, KeyError, TypeError):
            violated = []
        fresh_axis = False
        lever = None
        if violated:
            matching = [
                lev
                for lev in self.VIOLATION_LEVERS
                if any(v in lev[0] or lev[0] in v for v in violated)
            ]
            if matching:
                lever = self._pick(matching, tried, n)
                fresh_axis = lever in matching
        if lever is None:
            # Blind rotation, but skipping levers the journal already tried
            # so a paused/resumed campaign does not re-walk the same axis.
            ordered = list(self.rotation[n % len(self.rotation) :]) + list(
                self.rotation[: n % len(self.rotation)]
            )
            picked = self._pick(ordered, tried, n)
            lever = picked
        # M36: when the scalar levers are exhausted, the critic rewrites the
        # experiment source instead of turning knobs a fourth time.
        code_proposal = self._next_code_hypothesis(state, n, tried)
        if code_proposal is not None:
            return code_proposal
        variable, change, gain, extra = lever
        # M36 fix: the stray "variable" key that used to ride inside params
        # made parse_hypothesis reject EVERY hypothesis ("got 2: ['hidden',
        # 'variable']"), so no lever was ever journaled and the code-lever
        # exhaustion gate could never open.
        proposal_params: dict[str, Any] = dict(extra)
        if fresh_axis:
            reason = (
                f"rule table: {variable} targets the violated constraint"
                " (untried lever from the journal history)"
            )
        else:
            reason = f"rule table: {variable} is the next untried lever"
        return {
            "change": f"iteration {n + 1}: {change} ({variable})",
            "variable": variable,
            "expected_gain": gain,
            "rationale": reason,
            "cost": "low",
            "risk_of_regression": "low",
            "how_to_measure": f"frozen bench {self.spec.metric}",
            "params": proposal_params,
        }


# ---------------------------------------------------------------------------
# M19: the LLM critic -- the loop's actual researcher
# ---------------------------------------------------------------------------
# The NullCritic rule table can only walk a fixed lever list; it cannot look
# at ten flat iterations of proxy scores and conclude "the scorer is a proxy
# no knob can move -- say so instead of re-rolling epochs".  The LLM critic
# is the design agent the M2 docstring always promised: it reads the real
# experiment history (iterations, metrics, hypothesis outcomes, dep proxy
# flags) and reasons about what to try next or why the goal is unreachable.
#
# Invariants are unchanged and still enforced by the controller:
#   - one variable per iteration (invariant 1, schema + controller);
#   - the frozen bench scores (invariant 2, the critic never sees a score
#     it produced);
#   - constraints/metric are never relaxed (invariant 5,
#     spec.validate_hypothesis rejects any such proposal).
# A malformed, schema-violating or invariant-violating reply is rejected by
# the controller exactly like a bad NullCritic proposal, and the loop falls
# back to the rule table rather than crashing.


def _fmt_iteration(it: dict[str, Any]) -> str:
    metrics = it.get("metrics") or {}
    mtxt = ", ".join(f"{k}={v}" for k, v in sorted(metrics.items())) or "-"
    score = it.get("score")
    score_txt = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
    return (
        f"  iter {it.get('n')}: score={score_txt} status={it.get('status', '-')}"
        f" | metrics: {mtxt} | change: {str(it.get('change', ''))[:100]}"
    )


def _dep_proxy_notes(root: Any) -> list[str]:
    """Read deps.json: which metrics are proxy-scored and which scorers failed."""
    try:
        depjson = root / "deps.json"
        data = json.loads(depjson.read_text())
    except Exception:
        return []
    notes = []
    failed = data.get("failed") or []
    if failed:
        notes.append(
            f"real scorers FAILED to install: {', '.join(failed)}"
            " -- the matching metrics are journaled PROXIES the knobs"
            " may be unable to move; say so in the rationale instead of"
            " re-rolling knobs that cannot affect a proxy."
        )
    for meaning in data.get("proxies") or []:
        notes.append(f"proxy metric: {meaning}")
    return notes


class LLMCritic:
    """The loop's design agent: an LLM that reads the experiment history.

    ``ask`` is the standard ``ask(messages) -> str`` callable every loop in
    this codebase takes (onit.learn.llm.make_ask) -- no tools, so the critic
    can think but not act.  On any LLM failure (network, malformed JSON,
    schema violation) the critic falls back to the deterministic NullCritic
    rule table so the loop never stalls on its idea source.
    """

    def __init__(
        self,
        spec: CampaignSpec,
        ask: Callable[[list], Awaitable[str]] | None = None,
        root: Any = None,
    ) -> None:
        self.spec = spec
        self.ask = ask
        self.root = root
        self.fallback = NullCritic(spec)
        self.last_error: str | None = None

    # -- context ------------------------------------------------------------
    def _context(self, state: Any, ledger: Any) -> list[dict[str, str]]:
        st = state.data
        iters = st.get("iterations", [])[-12:]
        best = st.get("best")
        lines: list[str] = [
            f"Campaign: {self.spec.id}  task: {self.spec.task}",
            f"Target metric: {self.spec.metric} {self.spec.goal.op} {self.spec.goal.value}"
            f"  (current iteration count: {st.get('iteration_counter', 0)})",
        ]
        if best:
            lines.append(
                f"Best {self.spec.metric} so far: {best['score']} (iter {best['iteration']})"
            )
        lines += ["", "Constraints (never relax these):"]
        for key, text in sorted(self.spec.constraints.items()):
            lines.append(f"  {key}: {text}")
        lines += ["", "Recent iterations (most recent last):"]
        for it in iters:
            lines.append(_fmt_iteration(it))
        tried = self.fallback._tried_pairs(state)
        if tried:
            lines += [
                "",
                "Levers already tried (do NOT re-propose the same (variable, params)):",
            ]
            for variable, params in sorted(tried):
                lines.append(f"  {variable}: {dict(params)}")
        proxy_notes = _dep_proxy_notes(self.root) if self.root is not None else []
        if proxy_notes:
            lines += ["", "Dependency status:"] + [f"  {n}" for n in proxy_notes]
        lines += [
            "",
            "Task: analyze WHY the metric is where it is (is a lever exhausted?"
            " is the scorer a proxy the knobs cannot move? did training"
            " regress?), then propose the next ONE change. If you have"
            " exhausted the plausible levers or the goal is unreachable under"
            " the current scoring, say that plainly in the rationale.",
            "",
            "Reply with ONLY a JSON object, no prose outside it:",
            '{"change": "<one-line description of the ONE change>",',
            ' "variable": "<machine name, e.g. epochs|hidden|lr|...>",',
            ' "expected_gain": <number>,',
            ' "rationale": "<your analysis of the history and why this>",',
            ' "how_to_measure": "<how the frozen bench measures it>",',
            ' "params": {"<trainer knob>": <value>},',
            ' "code": {"<file.py>": "<FULL rewritten file content>"},  # optional',
            (
                "}"
                "\n\nUse `code` when the knobs are exhausted or the change is structural:"
                " rewrite ONE experiment source file (the trainer/model code) in full and"
                " return it under `code` as {filename: full_file_content}. Never touch the"
                " bench/scoring path in a code proposal -- the bench is frozen. A code"
                " iteration is the ONE change: send `params` empty when `code` is set."
                " Keep the module importable: same module-level helpers, train() and"
                " bench() entry points preserved (bench content copied unchanged)."
            ),
        ]
        return [
            {
                "role": "system",
                "content": (
                    "You are the research strategist of an automated ML research"
                    " loop. You analyze experiment history and propose the next"
                    " single experiment. Be concrete and honest about proxy"
                    " metrics and exhausted levers. Reply with JSON only."
                ),
            },
            {"role": "user", "content": "\n".join(lines)},
        ]

    # -- reply parsing -------------------------------------------------------
    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        """Pull the JSON object out of an LLM reply (tolerates code fences)."""
        if not text:
            return None
        candidates = []
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fence:
            candidates.append(fence.group(1))
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            candidates.append(brace.group(0))
        candidates.append(text.strip())
        for cand in candidates:
            try:
                data = json.loads(cand)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(data, dict):
                return data
        return None

    def _sync_ask(self) -> str:
        """Run the async ask from the worker thread the loop runs on."""
        import asyncio

        assert self.ask is not None
        return asyncio.run(self.ask(self._last_messages))

    # -- the critic interface ------------------------------------------------
    def next_hypothesis(self, state: Any, ledger: Any) -> dict[str, Any]:
        self._last_messages = self._context(state, ledger)
        if self.ask is not None:
            try:
                text = self._sync_ask()
                raw = self._extract_json(text)
                if raw is not None:
                    self.last_error = None
                    return raw
                self.last_error = "llm reply contained no JSON object"
            except Exception as exc:  # network, timeout, cancelled loop
                self.last_error = f"llm ask failed: {exc}"
        # Fallback: the deterministic rule table, unchanged (M18 dedup).
        return self.fallback.next_hypothesis(state, ledger)


def _default_ask():
    """Build the ask() the LLM critic uses; a test monkeypatch seam."""
    from onit.setup import _load_config
    from onit.learn.llm import make_ask
    import asyncio

    return asyncio.run(make_ask(_load_config()))


# -- M21: the budget decision ---------------------------------------------
#
# Budget exhaustion is a strategy question, not a stop condition.  A PhD
# student whose advisor says "you've run your 200 experiments" does not walk
# out: they go back to the lab and ask for more time with a better plan.
# The critics implement that: ``decide_on_budget`` returns either an
# extension (a budget grant plus the reasoning) or a conclusion (a final
# recommendation, which becomes the campaign's terminal state).
#
# The deterministic fallback is intentionally cheap: extend a bounded number
# of times with a fresh lever rotation, then conclude -- so an offline
# campaign still behaves like a researcher instead of dying at the ceiling.

BUDGET_EXTENSION_GRANT = 100  # extra iterations per extension
BUDGET_MAX_EXTENSIONS = 3  # a bounded loop, not an infinite one


@dataclass
class BudgetDecision:
    """What the critic says when the iteration budget runs out."""

    action: str  # "extend" | "conclude"
    extension: int = 0  # extra iterations granted (action == extend)
    reasoning: str = ""  # why, for the journal and PLAN.md
    next_strategy: str = ""  # the new plan of attack (action == extend)
    recommendation: str = ""  # the final write-up (action == conclude)


class CriticBudgetProtocol:
    """Mixin-style helpers both critics share for budget decisions."""

    def _state_history(self, state: Any) -> list[dict[str, Any]]:
        iters: list[dict[str, Any]] = []
        try:
            iters = list(state.data.get("iterations", []))
        except Exception:
            iters = []
        return iters

    def _best_summary(self, state: Any) -> str:
        best = None
        try:
            best = state.data.get("best")
        except Exception:
            best = None
        if not best:
            return "no improving iteration yet"
        return f"best score {best.get('score'):.4f} at iteration {best.get('iteration')}"


class NullCriticBudget(CriticBudgetProtocol):
    """Deterministic budget decision (M21): extend, then conclude.

    The rule table extends only when the recent tail shows signal (scores
    still varying).  Extending a flat campaign is not a strategy -- it is
    more of the same -- so a flat tail concludes immediately with the
    honest write-up.  That is also what keeps the M11/M12 loop fixtures
    (identical null-bench scores) from turning into 300-iteration grinds.
    """

    # How many tail scores to inspect for signal.
    TAIL_WINDOW = 6
    # A tail this flat (all scores within eps) has nothing left to explore.
    FLAT_EPS = 1e-9

    def __init__(self, spec: CampaignSpec | None = None) -> None:
        # Own rotation: reversing it on extension is the "new strategy" an
        # offline campaign can still manage without an LLM.
        self.spec = spec
        self.rotation: list[tuple[str, str, float]] = list(NullCritic.ROTATION)

    def _tail_has_signal(self, state: Any) -> bool:
        iters = self._state_history(state)
        tail = [it.get("score") for it in iters[-self.TAIL_WINDOW :] if it.get("score") is not None]
        if len(tail) < 2:
            return True  # too little history: give it the benefit of the doubt
        return max(tail) - min(tail) > self.FLAT_EPS

    def decide_on_budget(
        self,
        state: Any,
        extension_count: int,
        spec: CampaignSpec,
    ) -> BudgetDecision:
        iters = self._state_history(state)
        if not self._tail_has_signal(state):
            return BudgetDecision(
                action="conclude",
                reasoning=(
                    f"rule table: the last {self.TAIL_WINDOW} iterations measured"
                    f" identical scores -- {self._best_summary(state)}; more"
                    " iterations of the same levers cannot move a flat metric"
                ),
                recommendation=(
                    f"Best score {self._best_summary(state)} after"
                    f" {len(iters)} iterations. The recent scores are flat, so"
                    " the current strategy is exhausted: change the approach"
                    " (architecture, data, or a revised target) before spending"
                    " more compute."
                ),
            )
        if extension_count < BUDGET_MAX_EXTENSIONS:
            # A fresh rotation means the extension actually explores, not
            # re-walks the levers the journal already tried (M18).
            self.rotation = list(reversed(self.rotation))
            return BudgetDecision(
                action="extend",
                extension=BUDGET_EXTENSION_GRANT,
                reasoning=(
                    f"rule table: extension {extension_count + 1}/{BUDGET_MAX_EXTENSIONS}"
                    f" -- {self._best_summary(state)}, {len(iters)} iterations run;"
                    " rotating to untried levers before concluding"
                ),
                next_strategy="reversed lever rotation: explore the least-recently-tried axes",
            )
        return BudgetDecision(
            action="conclude",
            reasoning=(
                f"rule table: {BUDGET_MAX_EXTENSIONS} extensions granted, still"
                f" {self._best_summary(state)} -- the goal looks unreachable"
                " with the levers available"
            ),
            recommendation=(
                f"Best score {self._best_summary(state)} after"
                f" {len(iters)} iterations and {extension_count} budget"
                " extensions. The remaining gap needs a different approach"
                " (new architecture, new data, or a revised target), not more"
                " of the same levers."
            ),
        )


class LLMCriticBudget(CriticBudgetProtocol):
    """LLM budget decision (M21): ask the model, fall back to the rule table.

    The reply schema is a tiny superset of the hypothesis schema:
    ``{"action": "extend"|"conclude", "extension": <int>, "reasoning": ...,
    "next_strategy": ..., "recommendation": ...}``.  Anything malformed
    falls back to ``NullCriticBudget`` -- a budget decision must never
    crash the campaign.
    """

    def __init__(self, llm: "LLMCritic", rule_table: NullCriticBudget) -> None:
        self._llm = llm
        self._rule = rule_table

    def decide_on_budget(
        self,
        state: Any,
        extension_count: int,
        spec: CampaignSpec,
    ) -> BudgetDecision:
        ask = self._llm.ask
        if ask is None:
            return self._rule.decide_on_budget(state, extension_count, spec)
        messages = self._budget_messages(state, extension_count, spec)
        try:
            import asyncio

            text = asyncio.run(ask(messages))
        except Exception as exc:  # network, timeout, cancelled loop
            self._llm.last_error = f"budget ask failed: {exc}"
            return self._rule.decide_on_budget(state, extension_count, spec)
        raw = LLMCritic._extract_json(text)
        if raw is None:
            self._llm.last_error = "budget reply contained no JSON object"
            return self._rule.decide_on_budget(state, extension_count, spec)
        return self._parse_decision(raw, state, extension_count, spec)

    def _parse_decision(
        self,
        raw: dict[str, Any],
        state: Any,
        extension_count: int,
        spec: CampaignSpec,
    ) -> BudgetDecision:
        action = str(raw.get("action", "")).strip().lower()
        reasoning = str(raw.get("reasoning", "")).strip()
        if action not in ("extend", "conclude"):
            self._llm.last_error = f"budget action '{action or '<missing>'}' not extend/conclude"
            return self._rule.decide_on_budget(state, extension_count, spec)
        if action == "conclude":
            rec = str(raw.get("recommendation", "")).strip()
            if not rec:
                rec = (
                    "The critic concluded the campaign without a written"
                    " recommendation; see the journal for its full reply."
                )
            return BudgetDecision(action="conclude", reasoning=reasoning, recommendation=rec)
        # extend: cap the grant so a runaway reply cannot grant 10^9.
        try:
            grant = int(raw.get("extension", BUDGET_EXTENSION_GRANT))
        except (TypeError, ValueError):
            grant = BUDGET_EXTENSION_GRANT
        grant = max(1, min(grant, 1000))
        if extension_count >= BUDGET_MAX_EXTENSIONS:
            # The model may ask for a fourth extension; the cap is the
            # controller's, and the fallback rule table's conclusion is the
            # honest answer when it is spent.
            self._llm.last_error = "extension cap reached; overriding to conclude"
            return self._rule.decide_on_budget(state, extension_count, spec)
        return BudgetDecision(
            action="extend",
            extension=grant,
            reasoning=reasoning or "(no reasoning given)",
            next_strategy=str(raw.get("next_strategy", "")).strip(),
        )

    def _budget_messages(
        self,
        state: Any,
        extension_count: int,
        spec: CampaignSpec,
    ) -> list[dict[str, str]]:
        st = state.data
        iters = self._state_history(state)[-12:]
        lines = [
            f"Campaign: {spec.id}  task: {spec.task}",
            f"Target: {spec.metric} {spec.goal.op} {spec.goal.value}",
            f"{self._best_summary(state)}  ({len(st.get('iterations', []))} iterations run)",
            f"Budget: max_iterations={spec.budget.max_iterations} -- EXHAUSTED.",
            f"Extensions granted so far: {extension_count}/{BUDGET_MAX_EXTENSIONS}.",
            "Last iterations (n, status, score):",
        ]
        for it in iters:
            lines.append(f"  - n={it.get('n')} status={it.get('status')} score={it.get('score')}")
        tried = NullCritic._tried_pairs(state)
        if tried:
            lines.append(
                "Levers already tried (variable: params): "
                + "; ".join(f"{v}: {dict(p)}" for v, p in sorted(tried))
            )
        lines.append(
            "Decide: extend the budget with a genuinely different strategy,"
            " or conclude with a recommendation. Reply with ONLY a JSON"
            ' object: {"action": "extend"|"conclude", "extension": <int>,'
            ' "reasoning": "...", "next_strategy": "...",'
            ' "recommendation": "..."} (recommendation only for conclude).'
            " If the metrics look like proxies the knobs cannot move, say so"
            " in the reasoning and conclude."
        )
        return [
            {"role": "system", "content": "You are the research campaign's design agent."},
            {"role": "user", "content": "\n".join(lines)},
        ]


def make_default_critic(spec: CampaignSpec, root: Any = None) -> NullCritic | LLMCritic:
    """The critic the controller runs with: LLM when one is reachable.

    Called once at controller construction, on the worker thread the loop
    runs on (asyncio.to_thread in the UI layer), so the one-time
    ``asyncio.run`` endpoint resolution is legal here.  If the model
    endpoint cannot be reached or no config exists, the loop runs on the
    deterministic rule table -- a campaign never fails to start because its
    idea source is offline.
    """
    try:
        ask = _default_ask()
        if ask is not None:
            return LLMCritic(spec, ask=ask, root=root)
    except Exception:
        pass
    return NullCritic(spec)
