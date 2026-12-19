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

"""Retry policy for model API calls, extracted from ``serving/chat.py``.

The retry loop in ``chat.call_turn`` was the single least testable thing in
the serving layer: its decisions — when to strip a sampling parameter, when
to step a reasoning effort down, when a timeout buys one retry with decayed
tool results — lived as flags and branches across ~700 lines of an
orchestrator that also streams, dispatches tools and tracks context.

This module owns the *policy*; ``chat.py`` keeps the *mechanics*.  A
``RetryPolicy`` instance is created per run, mutated by the exception
handlers as the server's refusals arrive, and consulted when each retry's
request is built.  Everything it decides is a pure function of the error it
was shown and the state it carries, so every rule here is unit-testable
without a model, a host, or a loop.
"""

import logging

logger = logging.getLogger(__name__)

# A timeout is a prompt-size/server-load signal, not a transient blip: the
# identical prompt re-sent into the same loaded server stalls for the same
# budget again.  Retrying it MAX_API_RETRIES times converts one slow prefill
# into minutes of stalling before the turn fails anyway.  One retry, and the
# retry goes out *smaller* — older tool results decayed to their heads.
MAX_TIMEOUT_RETRIES = 1

# Exponential backoff between attempts, seconds.  Capped: attempt 4 of a
# hopeless request should not wait a minute to fail.
BACKOFF_BASE_S = 2
BACKOFF_CAP_S = 10

# The reasoning efforts the Responses path can step down through.  A model
# that refuses an effort is retried one step down, then never asked above
# what it takes; None means the parameter is omitted from here on.
_EFFORT_LADDER = {"high": "medium", "medium": "low", "low": None}


class RetryPolicy:
    """The per-run memory of what the server has already refused.

    One instance per ``call_turn`` run.  The flags here are *sticky by
    design*: once a server has said it does not take temperature, no later
    turn of this run should send temperature again — the same refusal would
    repeat every turn otherwise.
    """

    def __init__(self, turn_think: bool):
        # Reasoning-model sampling rejection: once OpenAI refuses
        # temperature/top_p, drop them for the rest of the run.
        self.strip_sampling = False
        # A model that takes no reasoning_effort at all (non-reasoning
        # model, or gpt-6 class which refuses "none" outright): stop
        # sending the parameter.
        self.strip_reasoning = False
        # Set when a reasoning model refuses function tools under its
        # default effort: the retry goes out with reasoning_effort "none",
        # the only value that keeps tools reachable on this endpoint.
        self.effort_400 = False
        # The Responses path's effort, run-scoped like the flags above.
        # Thinking on is a medium pass; off is still "low" — the turn is
        # choosing which tool to call next, and zero reasoning turns that
        # choice into a guess.
        self.responses_effort = "medium" if turn_think else "low"
        # Timeout budget, spent separately from MAX_API_RETRIES.
        self.timeout_retries = 0

    # -- decisions the request builder consults ---------------------------

    def send_reasoning_effort_none(
        self, *, is_openai_host: bool, has_tools: bool, is_reasoning_model: bool
    ) -> bool:
        """Whether this request should carry ``reasoning_effort: "none"``.

        A reasoning model that refused function tools under its default
        effort gets "none" — the only value that keeps the tool loop
        reachable.  A non-reasoning model takes "none" from the first call,
        which keeps a chatty default effort from spending the output budget
        on thinking nobody asked for.  A model that refuses the parameter
        itself (``strip_reasoning``) is never asked for it at all — with
        tools the request would just 400 the other way.
        """
        if not is_openai_host or self.strip_reasoning:
            return False
        return self.effort_400 or (not has_tools and not is_reasoning_model)

    def downgrade_responses_effort(self) -> None:
        """Step the Responses effort down one rung, and remember it.

        A model that refuses "medium" is asked for "low" once and then never
        above what it takes; refusing "low" means the parameter is omitted.
        """
        self.responses_effort = _EFFORT_LADDER.get(self.responses_effort)

    # -- decisions the exception handlers consult -------------------------

    def record_sampling_rejection(self) -> None:
        self.strip_sampling = True

    def record_reasoning_rejection(self) -> None:
        self.strip_reasoning = True

    def record_effort_400(self) -> None:
        self.effort_400 = True

    # -- timeout budget ----------------------------------------------------

    def timeout_retry_left(self) -> bool:
        """Whether a timeout still buys a retry.

        One retry, and the retry goes out smaller — the oldest tool results
        decayed to their heads, which is exactly what the aged-result decay
        does anyway.  A second timeout on the same, already-decayed prompt
        is a server that will not answer this turn.
        """
        return self.timeout_retries < MAX_TIMEOUT_RETRIES

    def spend_timeout_retry(self) -> None:
        self.timeout_retries += 1

    # -- pacing --------------------------------------------------------------

    @staticmethod
    def backoff_seconds(api_attempt: int) -> float:
        """Exponential backoff after attempt ``api_attempt`` (1-based)."""
        return min(BACKOFF_BASE_S**api_attempt, BACKOFF_CAP_S)
