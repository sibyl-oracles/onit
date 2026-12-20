"""Metrics for serving turns.

TurnMetrics, the token footer, and the per-turn summaries.  Split out of
chat.py in task 2.3 step 2; chat.py re-exports everything it used to own.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import time



def _as_int(value) -> int:
    """Token counts as an int, whatever the provider actually returned.

    ``usage`` fields are absent on some providers, None on others, and a mock
    in tests; none of those should poison an accumulator.
    """
    return value if isinstance(value, int) else 0


def _as_float(value, default: float = 0.0) -> float:
    """A duration from config, which YAML may hand over as a string or None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_positive_or_disabled(value, default: int = 50) -> int:
    """A loop ceiling from config: a positive count, or -1 for "no ceiling".

    YAML hands back whatever was typed, so a ceiling can arrive as a string, a
    float, or None.  Anything that is not a usable count falls back to
    ``default`` rather than to the opt-out, because the failure this guards
    against is a typo quietly turning a bound into an unbounded loop.  Values
    below 1 are the explicit opt-out and normalize to -1.
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n >= 1 else -1

class TurnMetrics:
    """Timing and token accounting for one ``chat()`` run, turn by turn.

    Wall time for an answer is the sum over turns of prefill + decode + tool
    execution, but the only figure reported was the decode rate of the final
    stream — blind to how many turns ran, to a prompt that grows with every
    tool result, and to the tools themselves.  A run can double in length with
    that number unchanged, which is exactly the case this exists to diagnose.
    It is also what the UIs now show as tok/s: see ``decode_rate``.

    The caller owns the dict; it is filled in as the loop runs rather than at
    the end, because the loop returns from a dozen places and a summary built
    on the way out would be missing from most of them.
    """

    def __init__(self, sink: dict):
        self.sink = sink
        self.turns: list = []
        sink.clear()
        sink.update(
            turns=self.turns,
            turn_count=0,
            tool_calls=0,
            model_s=0.0,
            tool_s=0.0,
            prefill_s=0.0,
            decode_s=0.0,
            compaction_s=0.0,
            compactions=0,
            api_retries=0,
            prompt_tokens_max=0,
            prompt_tokens_total=0,
            completion_tokens=0,
        )
        self._api_start = 0.0
        self._ttft = None

    # -- model call --------------------------------------------------------
    def start_api(self) -> None:
        """Mark the start of an API call.  Called again on each retry, so a
        retried turn is timed from the attempt that actually answered."""
        self._api_start = time.monotonic()
        self._ttft = None

    def first_token(self) -> None:
        """First chunk carrying generated text: the prefill is over."""
        if self._ttft is None and self._api_start:
            self._ttft = time.monotonic() - self._api_start

    def end_api(
        self, prompt_tokens=0, completion_tokens=0, finish_reason=None, cached_tokens=None
    ) -> None:
        # The streaming paths close the turn early, so the UI's footer can read
        # a sink that already includes the stream it is reporting on.  The
        # shared call further down then arrives second, and recording the turn
        # twice would halve the rate it just printed.
        if not self._api_start:
            return
        elapsed = time.monotonic() - self._api_start
        prompt_tokens = _as_int(prompt_tokens)
        completion_tokens = _as_int(completion_tokens)
        cached_tokens = _as_int(cached_tokens) if cached_tokens is not None else None
        self.turns.append(
            {
                "n": len(self.turns) + 1,
                "ttft_s": round(self._ttft, 3) if self._ttft is not None else None,
                "model_s": round(elapsed, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "finish_reason": finish_reason,
                "tools": [],
                "tool_s": 0.0,
            }
        )
        s = self.sink
        s["turn_count"] = len(self.turns)
        s["model_s"] = round(s["model_s"] + elapsed, 3)
        s["completion_tokens"] += completion_tokens
        s["prompt_tokens_max"] = max(s["prompt_tokens_max"], prompt_tokens)
        # Every turn's prompt, summed, because a run's cost is the sum and not
        # the peak: a 40-turn loop re-prefills a prompt that grows with each
        # tool result, and the peak alone would understate it ~20x.  The
        # provider bills all of them.
        s["prompt_tokens_total"] += prompt_tokens
        if cached_tokens is not None:
            # Prefix-cache hit rate is the health signal of the whole
            # instruction-split design: a warm cache turns most of the
            # standing payload's prefill into a no-op.  Summed so the run's
            # hit rate is a token-weighted average, not a mean of turns.
            s["cached_tokens"] = s.get("cached_tokens", 0) + cached_tokens
            s["prompt_tokens_sum"] = s.get("prompt_tokens_sum", 0) + prompt_tokens
        if self._ttft is not None:
            # Only streamed turns can separate the two: without a first-token
            # timestamp there is no line between waiting and generating.
            s["prefill_s"] = round(s["prefill_s"] + self._ttft, 3)
            s["decode_s"] = round(s["decode_s"] + max(elapsed - self._ttft, 0.0), 3)
        self._api_start = 0.0

    # -- tools and compaction ----------------------------------------------
    def add_tools(self, names: list, seconds: float, runs: list | None = None) -> None:
        """Record the tools a turn ran.

        ``runs`` carries how each call went — ok, duration, result size — which
        is what makes a trajectory diagnosable after the fact.  It is optional
        because the aggregate is what the status line needs, and a caller that
        only has the names still gets correct timing and counts.
        """
        if self.turns:
            self.turns[-1]["tools"] = list(names)
            self.turns[-1]["tool_s"] = round(seconds, 3)
            if runs:
                self.turns[-1]["tool_runs"] = list(runs)
        self.sink["tool_calls"] += len(names)
        self.sink["tool_s"] = round(self.sink["tool_s"] + seconds, 3)

    def add_retry(self) -> None:
        """An API call that had to be made again.  A run that retried twice and
        answered is not the same run as one that answered first time, and the
        turn timings alone cannot tell them apart."""
        self.sink["api_retries"] += 1

    def add_compaction(self, seconds: float) -> None:
        """Compaction is an extra LLM call the user never asked for — counted
        separately so its cost isn't read as the model being slow."""
        self.sink["compactions"] += 1
        self.sink["compaction_s"] = round(self.sink["compaction_s"] + seconds, 3)

    def add_verification(self, seconds: float, issues: int = 0, revised: bool = False) -> None:
        """The fact-check that runs after the answer is written.

        It lands after the last token the user saw, so it is time they wait
        with a finished answer already on screen — a different kind of second
        from the ones before it, and worth telling apart when the total looks
        too high.
        """
        s = self.sink
        s["verify_s"] = round(s.get("verify_s", 0.0) + seconds, 3)
        s["verify_issues"] = s.get("verify_issues", 0) + issues
        s["verify_revisions"] = s.get("verify_revisions", 0) + (1 if revised else 0)


def decode_rate(m: dict) -> float:
    """Generation rate in tokens/sec across every turn of a run.

    Counts what the model actually produced -- reasoning, answer, and the
    tool-call arguments no UI ever displays -- as the provider's own usage
    reports it, over the time spent decoding it.  The alternative the UIs used
    to compute, answer tokens streamed to the screen divided by a clock that
    started at the first *thinking* token, understates a reasoning model by
    however much of its output it spent thinking.

    Zero when the run was not streamed: ``decode_s`` can only be separated from
    prefill on a stream, and a rate that silently included the prefill wait
    would be a different measurement wearing the same label.
    """
    if not m:
        return 0.0
    tokens = m.get("completion_tokens") or 0
    seconds = m.get("decode_s") or 0.0
    if tokens <= 0 or seconds <= 0:
        return 0.0
    return tokens / seconds


def provider_label(host: str) -> str:
    """Short human label for an endpoint, the way the status line names it.

    The host is what the config holds and what an error quotes, which makes it
    too long to sit in a one-line footer.  This collapses the endpoints people
    actually run to a word, and leaves anything unrecognized as its own
    hostname so an unfamiliar endpoint is still identifiable rather than
    mislabelled as something it is not.
    """
    h = (host or "").lower()
    if not h:
        return "?"
    if "api.ollama.com" in h or "ollama.com" in h or "ollama.ai" in h:
        return "ollama-cloud"
    if "api.anthropic.com" in h:
        return "claude"
    if "localhost" in h or "127.0.0.1" in h or "0.0.0.0" in h:
        # Ollama's port is its own answer: the OpenAI-compatible path sits
        # under /v1, so the path cannot decide this one, and the preset OnIt
        # writes is the /v1 form.  Any other local server is OpenAI-shaped
        # when served under /v1 (vLLM, SGLang, LM Studio).
        if ":11434" in h:
            return "ollama"
        return "openai-compat" if "/v1" in h else "ollama"
    if "openrouter" in h:
        return "openrouter"
    if "api.openai.com" in h:
        return "openai"
    if "vercel" in h:
        return "vercel"
    if "/v1" in h:
        return "openai-compat"
    # Whatever it is, minus the scheme and any path -- the host part is what
    # identifies an unfamiliar endpoint, and the scheme is not it.
    rest = h.split("://", 1)[-1]
    return rest.split("/")[0] or "?"


def format_token_footer(
    m: dict,
    *,
    session: str = "",
    model: str = "",
    provider: str = "",
    data_path: str = "",
    version: str = "",
    elapsed: float = 0.0,
    tok_s: float = 0.0,
) -> str:
    """One stats line for a finished run: session, model, endpoint, tokens, time.

    ``session thesis-ch3 · model qwen3-coder · provider ollama · 4,698,819 tok
    (4,665,239 in / 33,580 out, 1,234 cached) · 316.6s`` — the in/out split is
    the point of it.  A single total cannot distinguish a run that thought
    hard from one that re-read the same tool results forty times: the first is
    expensive in generation, the second in prefill, and only the split says
    which.  Cached rides inside the split when the provider reports it: the
    prompt total already counts cached tokens as read, so without the third
    number a cache-heavy run looks like it re-read everything.
    Everything is optional and drops out when unknown, so a caller with
    nothing but a sink still gets a useful line.

    ``session`` comes first because it is the one field that answers a
    question about *this* run rather than about the machine: a bare ``onit``
    continues the last session, and without this the line said which model
    answered without ever saying which conversation it was answering in.
    ``version`` sits after the directory: which build produced the run is part
    of what the run was, and it is the one field that is constant for a given
    install, so it anchors the line without crowding the per-run numbers.
    """
    prompt_tokens = _as_int((m or {}).get("prompt_tokens_total"))
    completion_tokens = _as_int((m or {}).get("completion_tokens"))
    total = prompt_tokens + completion_tokens
    parts = []
    if session:
        parts.append(f"session {session}")
    if model:
        parts.append(f"model {model}")
    if provider:
        parts.append(f"provider {provider}")
    if data_path:
        parts.append(f"dir {data_path}")
    if version:
        parts.append(f"v{version}")
    cached_tokens = _as_int((m or {}).get("cached_tokens"))
    if total > 0:
        split = f"{prompt_tokens:,} in / {completion_tokens:,} out"
        # Only when the provider reports it: a bare split must not read as
        # "none of it was cached".
        if cached_tokens and cached_tokens > 0:
            split += f", {cached_tokens:,} cached"
        parts.append(f"{total:,} tok ({split})")
    elif total == 0 and m and m.get("turn_count"):
        # A run that recorded turns but no usage: the provider does not report
        # it.  Saying so beats printing "0 tok", which reads as a free run.
        parts.append("tok not reported")
    if tok_s and tok_s > 0:
        parts.append(f"{tok_s:.1f} tok/s")
    if elapsed and elapsed > 0:
        parts.append(f"{elapsed:.1f}s")
    return " · ".join(parts)


def summarize_metrics(m: dict) -> str:
    """One-line rendering of a TurnMetrics sink, for logs and status lines."""
    if not m or not m.get("turn_count"):
        return "no turns recorded"
    parts = [
        f"{m['turn_count']} turn(s)",
        f"{m['tool_calls']} tool call(s)",
        f"model {m['model_s']:.1f}s (prefill {m['prefill_s']:.1f}s, decode {m['decode_s']:.1f}s)",
        f"tools {m['tool_s']:.1f}s",
    ]
    _pt, _ct = m.get("prompt_tokens_total", 0), m.get("completion_tokens", 0)
    if _pt or _ct:
        # The in/out split first, the peak after it: the split is what the run
        # cost, the peak is what the largest single turn had to carry.
        parts.append(f"{_pt + _ct:,} tok ({_pt:,} in / {_ct:,} out)")
    if m.get("prompt_tokens_max"):
        parts.append(f"peak prompt {m['prompt_tokens_max']:,} tok")
    if m.get("compactions"):
        parts.append(f"{m['compactions']} compaction(s) {m['compaction_s']:.1f}s")
    _pt_sum, _ct_sum = m.get("prompt_tokens_sum", 0), m.get("cached_tokens", 0)
    if _pt_sum > 0 and _ct_sum > 0:
        parts.append(f"cache {_ct_sum / _pt_sum:.0%} hit")
    if m.get("verify_s"):
        _verdict = (
            f"{m['verify_issues']} claim(s) corrected" if m.get("verify_revisions") else "clean"
        )
        parts.append(f"fact-check {m['verify_s']:.1f}s ({_verdict})")
    return " | ".join(parts)
