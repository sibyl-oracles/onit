"""Context compaction and answer verification.

The compaction path (_compact_context) that summarizes a window that no
longer fits, the _FactChecker that verifies an answer against the world,
and the wiki-tool availability probe the checker keys on.  Split out of
chat.py in task 2.3 step 2; chat.py re-exports every moved name.
"""
import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional

from openai import OpenAIError

from ...contract.protocol import ChatUIProtocol
from .endpoint import (
    _NO_TEMPLATE_KWARGS,
    _NO_TEMPLATE_KWARGS_TTL,
    _is_openai_host,
    _is_parameter_rejection,
    _template_kwargs_unsupported,
)
from .messages import _adapt_messages_for_ollama
from .tools_exec import (
    MAX_TRANSCRIPT_CHARS,
    MAX_TRANSCRIPT_MENTIONS,
    MAX_TRANSCRIPT_MESSAGES,
    _READ_ONLY_TOOLS,
    _adapt_ollama_tool_calls,
    _handle_structured_tool_calls,
    _log_to_ui_or_verbose,
    _verify_content,
)
from .verify import (
    REVISION_MAX_TOKENS,
    THINKING_VERDICT_MAX_TOKENS,
    VERDICT_MAX_TOKENS,
    has_tool_evidence,
    needs_verification,
    verify_answer,
)

logger = logging.getLogger(__name__)

async def _compact_context(
    messages: list,
    client,
    model: str,
    max_tokens: int,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    is_ollama: bool = False,
    is_openai: bool = False,
    instruction: str = "",
    harness_note: str = "",
    max_transcript_chars: int = MAX_TRANSCRIPT_CHARS,
    max_transcript_messages: int = MAX_TRANSCRIPT_MESSAGES,
    max_transcript_mentions: int = MAX_TRANSCRIPT_MENTIONS,
    prior_summary: str = "",
    summarized_upto: int = 0,
) -> list:
    """Summarize the conversation and return a compacted messages list.

    Keeps the system message, generates a dense LLM summary of all other
    messages, and returns [system_msg, compacted_user_msg] — ending on the user
    turn so the model resumes the task rather than acknowledging the summary.
    When ``instruction`` is given it is restated verbatim in the compacted
    user message, so it survives the lossy summary.  ``harness_note`` is the
    model-facing announcement that this happened at all (see
    ``harness.COMPACTION_NOTICE``): it goes inside the compacted message rather
    than after it, because the resume line has to stay last — see below.

    Callers pass only the volatile half of the instruction — the session
    context and the task.  The standing rules (tool routing, citations,
    sandbox) live in the system message, which compaction preserves untouched,
    so restating them here would duplicate them in every compacted prompt.

    Incremental mode: ``prior_summary`` (the summary from the previous
    compaction) plus ``summarized_upto`` (how many of ``messages[1:]`` it
    already covers) make the summarizer see only the *new* messages, folded
    into the prior summary — one bounded call over the delta instead of a full
    re-read of a transcript that can reach 60k chars.  The transcript caps
    bound the delta the same way they bounded the whole thing before.

    Falls back to the original messages list if the summarization call fails.
    On success the caller receives the new summary back via ``state`` (see
    ``_compact`` in chat()); ``summarized_upto`` is returned inside the
    messages as metadata the caller strips, so the signature stays a list.
    """
    system_msg = (
        messages[0]
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system"
        else None
    )
    messages_to_summarize = messages[1:] if system_msg else messages[:]
    if not messages_to_summarize:
        return messages

    # Incremental mode: only the messages past summarized_upto are new.  A
    # stale or out-of-range marker falls back to full summarization — the
    # marker is an optimization, never a correctness condition.
    _new_start = 0
    if prior_summary and 0 < summarized_upto <= len(messages_to_summarize):
        _new_start = summarized_upto
    _new_messages = messages_to_summarize[_new_start:]

    # Build plain-text conversation transcript for the summarization prompt.
    # Messages may be plain dicts or OpenAI SDK objects (ChatCompletionMessage);
    # read fields via an accessor that handles both.
    def _field(m, key, default=None):
        if isinstance(m, dict):
            return m.get(key, default)
        return getattr(m, key, default)

    parts: list[str] = []
    # The transcript feeds an LLM call made while the context is already near
    # the compaction threshold, so it must not reproduce the problem it exists
    # to solve: unbounded, a 200-message run hands the summarizer ~100k chars
    # and the call can fail *because* the context is full.  Render the newest
    # window in full (bounded by message count and total chars); compress
    # everything older to one-line mentions, and drop mentions past a cap.
    _full_budget = max_transcript_chars
    _older: list[str] = []
    _omitted = 0
    for msg in reversed(_new_messages):
        role = _field(msg, "role", "?")
        content = _field(msg, "content") or ""
        if isinstance(content, list):
            content = " ".join(
                _field(p, "text", "") for p in content if isinstance(p, dict) or hasattr(p, "text")
            )
        content = str(content)
        name = _field(msg, "name", "")
        if role == "user":
            line = f"User: {content[:600]}"
        elif role == "assistant":
            tcs = _field(msg, "tool_calls")
            if tcs:
                tc_names = []
                for tc in tcs:
                    if isinstance(tc, dict):
                        tc_names.append(tc.get("function", {}).get("name", "?"))
                    else:
                        tc_names.append(getattr(getattr(tc, "function", None), "name", "?"))
                line = f"Assistant called tools: {', '.join(tc_names)}"
            elif content:
                line = f"Assistant: {content[:600]}"
            else:
                continue
        elif role == "tool":
            line = f"Tool({name}): {content[:400]}"
        else:
            continue
        if len(parts) < max_transcript_messages and len(line) <= _full_budget:
            parts.append(line)
            _full_budget -= len(line)
        elif len(_older) < max_transcript_mentions:
            _older.append(f"{role}: {content[:100]}")
        else:
            _omitted += 1
    parts.reverse()
    _older.reverse()
    if _older:
        _head = (
            f"[{_omitted + len(_older)} earlier messages condensed]"
            if _omitted
            else f"[{len(_older)} earlier messages condensed]"
        )
        parts = [_head] + _older + parts

    compaction_prompt = (
        (
            "Update the running summary below with everything important from the "
            "new messages. Keep every task, key tool result, decision, and open "
            "item from the existing summary; fold in what the new messages add; "
            "drop nothing that still matters. Be thorough but concise — this "
            "summary replaces the full history.\n\n"
            "## Existing summary\n" + prior_summary + "\n\n"
            "## New messages\n"
        )
        if prior_summary and _new_start > 0
        else "Summarize the following agent conversation. Include: the original task, "
        "key tool results and findings, decisions made, and what still needs to be "
        "done. Be thorough but concise — this summary replaces the full history.\n\n"
    )
    compaction_prompt += "\n".join(parts)
    try:
        if is_ollama:
            resp = await client.chat(
                model=model,
                messages=[{"role": "user", "content": compaction_prompt}],
                options={"num_predict": min(2048, max_tokens), "stop": []},
                stream=False,
            )
            summary = (resp.message.content or "").strip()
        else:
            # OpenAI takes the output budget as max_completion_tokens; the
            # reasoning models reject max_tokens outright.
            _budget_kw = (
                {"max_completion_tokens": min(2048, max_tokens)}
                if is_openai
                else {"max_tokens": min(2048, max_tokens)}
            )
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": compaction_prompt}],
                stream=False,
                **_budget_kw,
            )
            summary = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        logger.warning("Context compaction failed: %s", e)
        return messages

    _log_to_ui_or_verbose(
        f"Context compacted: {len(_new_messages)} new message(s)"
        + (
            f" merged into prior summary ({_new_start} already summarized)"
            if _new_start > 0
            else f" ({len(messages_to_summarize)} messages)"
        )
        + f" → {len(summary):,} char summary",
        chat_ui,
        verbose,
        level="info",
    )
    if chat_ui:
        chat_ui.show_context_compaction(len(messages_to_summarize), len(summary))

    new_messages: list = []
    if system_msg:
        new_messages.append(system_msg)
    # The closing line says explicitly not to acknowledge.  A compacted prompt
    # restates the session context — the working directory among it — and frames
    # it as rules still in effect, which is exactly the cue a weak model answers
    # with "Working directory confirmed: <uuid>" instead of resuming work.
    _resume = (
        "[Resume the task now. Do not acknowledge this message, do not "
        "restate the context or the summary — either call the next tool "
        "you need, or give the final answer if the task is already done.]"
    )
    # Compaction is an event the model can now do something about, so it is
    # told.  Placed before _resume and not as a message of its own: the resume
    # line is deliberately the last thing in the last message, and a notice
    # appended after it is a second thing to react to in the position reserved
    # for "get back to work".
    if harness_note:
        _resume = harness_note + "\n" + _resume
    if instruction:
        compacted_content = (
            "[CONTEXT COMPACTED]\n"
            "The original task instruction is restated below and all of its "
            "rules remain in effect, followed by a summary of prior work.\n\n"
            "## Original instruction\n"
            + instruction
            + "\n\n## Summary of prior work\n"
            + summary
            + "\n\n"
            + _resume
        )
    else:
        compacted_content = (
            "[CONTEXT COMPACTED]\nThe following is a summary of prior work:\n\n"
            + summary
            + "\n\n"
            + _resume
        )
    new_messages.append(
        {
            "role": "user",
            "content": compacted_content,
        }
    )
    # The compacted user message is deliberately last.  Appending a synthetic
    # assistant acknowledgment here would leave the model generating a second
    # consecutive assistant turn with nothing new to respond to — it answers
    # with filler ("Ready for the next message.") and no tool call, which the
    # loop then returns as the final answer, silently ending a long task.
    # The compaction marker rides on the last message under a reserved key:
    # the caller reads it to advance the incremental-summary cursor, and the
    # serializer strips it before anything reaches the API.
    new_messages[-1]["_compaction"] = {
        "summary": summary,
        "summarized_upto": len(messages_to_summarize),
    }
    return new_messages


# ── fact-checking the answer ─────────────────────────────────────────────────
#
# The whole verification apparatus, built once per run.  It used to live as
# seven nested closures inside chat(), which put 270 lines of checking logic
# between the run's setup and its loop and made the closure inputs — twenty
# names, all read-only — invisible.  As a class the inputs are the constructor
# signature and the methods are the same functions under the same names.


class _FactChecker:
    """Two-stage verification of a finished answer (see verify.py).

    The fast pass (``fact_check``) decides the answer the user keeps: one
    verdict call, no tools, no rewrite, a hard deadline.  The deep check
    (``deep_check``) runs behind the answer on whoever's clock the caller
    lent via ``background_verify``: read-only lookups and a real revision,
    cancelled the moment the user asks something else.

    Everything here is read-only relative to the run: the checker may look
    things up, and nothing else.  A checker able to write a file or run a
    command would be a second agent acting after the user was told the work
    was done.
    """

    def __init__(
        self,
        *,
        tools: list,
        tool_registry,
        harness,
        metrics,
        host: str,
        model: str,
        is_ollama: bool,
        num_ctx,
        client,
        ollama_client,
        timeout,
        data_path: str,
        session_id: str,
        chat_ui,
        verbose: bool,
        max_tokens: int,
        max_repeated_tool_calls: int,
        task_instruction: str,
        verify_answers: bool,
        verify_background: bool,
        background_verify,
        verify_max_tool_turns: int,
        verify_timeout_s: float,
        verify_trusted_domains: tuple,
    ):
        # Tools the check may use: the read-only ones, and only those.
        self.tools = [
            t
            for t in (tools or [])
            if isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and t["function"].get("name") in _READ_ONLY_TOOLS
        ]
        self.tool_registry = tool_registry
        self.metrics = metrics
        # The harness carries the run's wiki flag: a run whose memory
        # answered must be deep-checked even with no gathered evidence.
        self.harness = harness
        self.host = host
        self.model = model
        self.is_ollama = is_ollama
        self.num_ctx = num_ctx
        self.client = client
        self.ollama_client = ollama_client
        self.timeout = timeout
        self.data_path = data_path
        self.session_id = session_id
        self.chat_ui = chat_ui
        self.verbose = verbose
        self.max_tokens = max_tokens
        self.max_repeated_tool_calls = max_repeated_tool_calls
        self.task_instruction = task_instruction
        self.verify_answers = verify_answers
        self.verify_background = verify_background
        self.background_verify = background_verify
        self.verify_max_tool_turns = verify_max_tool_turns
        self.verify_timeout_s = verify_timeout_s
        self.verify_trusted_domains = verify_trusted_domains

    async def ask(
        self, msgs: list, tools: list | None = None, max_tokens: int = VERDICT_MAX_TOKENS
    ):
        """One non-streaming completion for the fact-check.

        Deliberate at temperature 0: the check is a judgment about text that
        already exists, and sampling it is how a clean answer acquires an
        imaginary error on the second run.

        And explicitly without thinking, which is the whole cost of the pass.
        A hybrid model reasons its way through a verdict by default — measured
        on Qwen3.6-27B at 18s and 1,277 tokens to report two wrong figures, and
        6.7s to report that a correct answer was correct.  The same two calls
        with thinking off returned the same verdicts in 1.2s and 0.1s.  Reading
        a claim off a source and comparing it to a sentence is recognition, not
        deliberation, and paying for a chain of thought to do it turns a check
        that runs behind a finished answer into a wait the user notices.
        """
        if self.is_ollama:
            _kw: dict = dict(
                model=self.model,
                messages=_adapt_messages_for_ollama(msgs),
                stream=False,
                think=False,
                options={
                    "temperature": 0.0,
                    "num_ctx": self.num_ctx,
                    "num_predict": max_tokens,
                    "stop": [],
                },
            )
            if tools:
                _kw["tools"] = tools
            resp = await self.ollama_client.chat(**_kw)
            _msg = resp.message
            _raw = getattr(_msg, "tool_calls", None)
            return (_verify_content(_msg), _adapt_ollama_tool_calls(_raw) if _raw else None)
        _kw = dict(model=self.model, messages=msgs, temperature=0.0, stream=False)
        if _is_openai_host(self.host):
            # The same OpenAI-only spelling for the output budget.  The
            # effort is deliberately NOT pinned here: models disagree on
            # what they accept (gpt-6 class rejects "none" outright), and
            # the checker is offered tools only when the caller has them —
            # a model that refuses tools under its default effort 400s the
            # same way the main loop does, and the caller's own retry with
            # reasoning_effort "none" covers it.
            _kw["max_completion_tokens"] = max_tokens
        else:
            _kw["max_tokens"] = max_tokens
        if tools:
            _kw["tools"] = tools
        # Asked of the chat template, which is where a hybrid model's thinking
        # is switched.  A template without the switch ignores an unknown
        # variable, but a server that validates them rejects the request — so
        # a rejection is retried plainly and remembered for a while.  Only a
        # rejection: any other failure is re-raised, because retrying it
        # without the switch would answer a transient error by permanently
        # buying two orders of magnitude more latency per check.
        _no_think = {"chat_template_kwargs": {"enable_thinking": False}}
        # OpenAI rejects the unknown body parameter outright — and its
        # models have no chat-template thinking switch to address — so the
        # attempt list collapses to the plain call.
        _attempts = ({},) if _is_openai_host(self.host) else (_no_think, {})
        for _attempt in _attempts:
            if _attempt and _template_kwargs_unsupported(self.host):
                continue
            try:
                resp = await self.client.chat.completions.create(**_kw, extra_body=_attempt)
                break
            except OpenAIError as e:
                if not _attempt or not _is_parameter_rejection(e):
                    raise
                logger.info(
                    "Host %s rejected chat_template_kwargs (%s); "
                    "running the fact-check without it.",
                    self.host,
                    e,
                )
                _NO_TEMPLATE_KWARGS[self.host] = time.monotonic() + _NO_TEMPLATE_KWARGS_TTL
        _msg = resp.choices[0].message
        return _verify_content(_msg), (_msg.tool_calls or None)

    async def run_tools(self, tool_calls: list, msgs: list) -> None:
        """Run the lookups the checker asked for, into its own message list.

        Its own list, not the run's: the check is a separate conversation
        about the answer, and folding its detour back into the history the
        answer was written from would rewrite the evidence under it.
        """
        _args = (lambda a: json.loads(a)) if self.is_ollama else (lambda a: a)
        _history = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": _args(tc.function.arguments),
                    },
                }
                for tc in tool_calls
            ],
        }
        _t0 = time.monotonic()
        _tool_log: list = []
        # A fresh call history, so a lookup the run already made during the
        # task is not refused here as a repeat — checking a claim against the
        # same source the answer used is the point, not a loop.
        bail = await _handle_structured_tool_calls(
            tool_calls,
            _history,
            self.tool_registry,
            self.timeout,
            self.data_path,
            self.chat_ui,
            self.verbose,
            msgs,
            [],
            self.max_repeated_tool_calls,
            session_id=self.session_id,
            tool_log=_tool_log,
        )
        self.metrics.add_tools(
            [tc.function.name for tc in tool_calls], time.monotonic() - _t0, runs=_tool_log
        )

    def verdict_budget(self) -> int:
        """Output room for one verdict.

        A verdict is a short JSON list and 512 tokens is that with room to
        spare — unless this host cannot switch thinking off, in which case the
        same verdict arrives behind a thousand tokens of reasoning and a small
        budget buys finish_reason=length instead of a shorter answer.
        """
        ceiling = (
            VERDICT_MAX_TOKENS
            if not _template_kwargs_unsupported(self.host)
            else THINKING_VERDICT_MAX_TOKENS
        )
        return min(self.max_tokens, ceiling)

    def log(self, message: str, level: str = "info") -> None:
        _log_to_ui_or_verbose(message, self.chat_ui, self.verbose, level=level)

    async def fact_check(self, answer: str, msgs: list) -> str:
        """The answer the user keeps, decided fast.

        Runs after the draft has finished streaming, so the user has already
        read it — and it is the last thing between them and a final answer,
        which is the whole reason it is bounded.  Everything expensive is left
        to ``deep_check`` behind it: no lookups here, no rewrite, and a hard
        deadline over the one call it does make.
        """
        if not self.verify_answers or not answer or not needs_verification(answer):
            return answer
        # A wiki hit must be checked even when the run gathered nothing:
        # the answer was served from memory, which is a claim with
        # provenance, never a verified answer.  The deep check behind it
        # is what turns "from memory" into "confirmed" or "corrected".
        wiki_hit = bool(getattr(self.harness, "wiki_hit", False))
        if not wiki_hit and not has_tool_evidence(msgs):
            return answer
        # The wiki consult (plan §5, phase 5): when memory answered, the
        # wiki's own facts ride into the check as evidence.  They are
        # labeled unverified, so they can never *clear* a claim -- but an
        # answer that contradicts the wiki is a finding, and the
        # contradiction is recorded for the next dream pass to reconcile.
        wiki_evidence = ""
        wiki_slug = ""
        if wiki_hit:
            try:
                from ...learn import memory as _memory

                _task = (self.task_instruction or "").strip()
                _ev = _memory.evidence_for(_task)
                wiki_evidence = _ev["text"]
                wiki_slug = _ev["slug"]
            except Exception as e:
                logger.debug("wiki evidence unavailable: %s", e)
        if self.chat_ui:
            self.chat_ui.verification_start()
        _t0 = time.monotonic()
        try:
            checked, note, issues = await asyncio.wait_for(
                verify_answer(
                    task=self.task_instruction,
                    answer=answer,
                    messages=msgs,
                    ask=self.ask,
                    # No tools and no rewrite: both cost more than the budget
                    # this stage has, and both are what the deep check is for.
                    run_tools=None,
                    tools=None,
                    max_tool_turns=0,
                    allow_revision=False,
                    verdict_max_tokens=self.verdict_budget(),
                    trusted_domains=self.verify_trusted_domains,
                    wiki_evidence=wiki_evidence,
                    log=self.log,
                ),
                timeout=(self.verify_timeout_s if self.verify_timeout_s > 0 else None),
            )
        except asyncio.TimeoutError:
            # The ceiling exists so that a slow endpoint costs the answer
            # nothing.  The draft stands, and the deep check behind it still
            # gets to look at the same claims without a clock on it.
            logger.info(
                "Fact-check exceeded its %.1fs budget; keeping the draft.", self.verify_timeout_s
            )
            self.log(
                "Fact-check ran long; the answer stands while the check "
                "continues in the background."
            )
            checked, note, issues = answer, "", []
        except Exception as e:
            logger.warning("Fact-check pass failed: %s", e)
            checked, note, issues = answer, "", []
        self.metrics.add_verification(time.monotonic() - _t0, len(issues), bool(note))
        # A finding that contradicts the wiki is recorded where the next
        # dream pass finds it.  The contradiction is *recorded*, never
        # applied: the checker found that the world disagrees with the
        # wiki, and deciding which one survives is the dreaming pass's
        # job, with the transcript in hand.  The page then fails its
        # contradiction gate, so the fast path stops serving it until
        # the pass resolves the dispute -- which is exactly the
        # "unless contradicted by changed circumstances" rule, enforced.
        if wiki_hit and wiki_slug and issues:
            try:
                from ...learn import memory as _memory

                _stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for issue in issues[:3]:
                    _memory.record_contradiction(
                        wiki_slug,
                        claim=str(issue.get("claim") or ""),
                        correction=str(issue.get("correction") or ""),
                        provenance=["fact-check %s" % _stamp],
                    )
                logger.info("Recorded %d wiki contradiction(s) on %s", len(issues[:3]), wiki_slug)
            except Exception as e:
                logger.debug("contradiction not recorded: %s", e)
        if self.chat_ui:
            self.chat_ui.verification_end(checked, note)
        self.schedule_deep_check(checked, msgs, already_found=bool(issues))
        return checked

    async def deep_check(self, answer: str, msgs: list) -> tuple[str, str]:
        """The check that runs after the user has their answer.

        Nothing here is on anyone's clock, so this is where the expensive parts
        live: read-only lookups for claims the run never gathered evidence for,
        and a real revision rather than a note.  It is cancelled outright when
        the user asks something else — a correction to an answer they have
        stopped caring about is not worth the tokens, let alone the
        interruption.

        Returns ``(answer, note)``; an empty note means nothing came of it and
        the caller has nothing to show.
        """
        _t0 = time.monotonic()
        try:
            checked, note, issues = await verify_answer(
                task=self.task_instruction,
                answer=answer,
                messages=msgs,
                ask=self.ask,
                run_tools=self.run_tools if self.tools else None,
                tools=self.tools,
                max_tool_turns=self.verify_max_tool_turns,
                verdict_max_tokens=self.verdict_budget(),
                # The rewrite is the answer again, not a fresh answer — cap it
                # at the verify module's own budget instead of the whole
                # response budget (which with the default max_tokens reserved
                # 128k tokens of context for a rewrite).
                revision_max_tokens=min(self.max_tokens, REVISION_MAX_TOKENS),
                allow_revision=True,
                trusted_domains=self.verify_trusted_domains,
                log=self.log,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("Background fact-check failed: %s", e)
            return answer, ""
        self.metrics.add_verification(time.monotonic() - _t0, len(issues), bool(note))
        if not note:
            return answer, ""
        logger.info(
            "Background fact-check corrected %d claim(s) after %.1fs",
            len(issues),
            time.monotonic() - _t0,
        )
        # Told here rather than by the caller, because this is where the UI
        # contract already lives — the same object that was told the check had
        # started is the one owed the outcome.  Persisting it to the session is
        # the caller's half; showing it is this one.
        if self.chat_ui:
            try:
                self.chat_ui.verification_correction(checked, note)
            except Exception as e:
                logger.warning("Could not deliver the correction: %s", e)
        return checked, note

    def schedule_deep_check(self, answer: str, msgs: list, already_found: bool) -> None:
        """Hand the deep check to whoever owns the session's background work.

        Handed over rather than started here: this function returns the
        answer, and a task started here would outlive it with nobody left to
        cancel it when the user types their next question.  The caller owns the
        session, so the caller owns the task — and a caller that has no way to
        show a late correction simply does not take it, which is why this is
        opt-in rather than opt-out.
        """
        if not (self.verify_answers and self.verify_background and self.background_verify):
            return
        if not answer or not needs_verification(answer):
            return
        if already_found:
            # The fast pass already found and flagged something.  Sending the
            # same answer round again would re-report what the user is already
            # looking at.
            return
        try:
            self.background_verify(self.deep_check(answer, list(msgs)))
        except Exception as e:  # a scheduler that refuses must not fail the turn
            logger.warning("Could not schedule the background fact-check: %s", e)


def _wiki_tool_available(config_data: dict | None) -> bool:
    """Whether this run's tool list should include ``wiki_search``.

    Three conditions: the autonomy level admits the wiki, the memory
    switch is on, and the run's *own* store has pages.  Every check
    resolves through ``config_data`` -- the 2026-11-18 gate run's
    treatment arm pinned its store under ``learn.memory.path`` and
    still went without the tool because this check read the operator's
    default store instead: an empty default hid three seeded pages, the
    tool was never offered, and the treatment ran on the injected index
    digest alone.  A store check that ignores the config is not a
    store check.
    """
    from ...learn import memory as _memory
    from ...learn.config import ADAPT, autonomy as _autonomy

    cfg = config_data or {}
    return bool(_autonomy(cfg) >= ADAPT and _memory.enabled(cfg) and _memory.list_pages(cfg))
