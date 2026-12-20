"""Analysis of what the model actually said.

Given a turn's raw output, decide what it was: a plan instead of an
answer, an acknowledgment, a nudge reply, meta commentary, content-free
text.  Also the streaming-result unifier, the continuation-stitching
overlap scan, and the in-turn verbatim-degeneration detector.  Split out
of chat.py in task 2.3 step 2; chat.py re-exports every moved name.
"""
import json
import os
import re
import types
from pathlib import Path

from .messages import _strip_think_blocks
from .tools_exec import _prose_alongside_tool_calls

def _unify_streaming_result(
    full_content: str,
    full_tool_calls: dict,
) -> tuple[str | None, list | None, dict]:
    """Convert accumulated streaming data into unified content/tool_calls/history variables."""
    if full_tool_calls:
        tool_call_objs = [
            types.SimpleNamespace(
                id=v["id"], function=types.SimpleNamespace(name=v["name"], arguments=v["arguments"])
            )
            for v in full_tool_calls.values()
        ]
        message_for_history = {
            "role": "assistant",
            "content": _prose_alongside_tool_calls(full_content) or None,
            "tool_calls": [
                {
                    "id": v["id"],
                    "type": "function",
                    "function": {"name": v["name"], "arguments": v["arguments"]},
                }
                for v in full_tool_calls.values()
            ],
        }
        return None, tool_call_objs, message_for_history
    return full_content, None, {"role": "assistant", "content": full_content}


# Evidence a reply is mid-task rather than announcing work: the reconstruction
# openers after a compaction ("Let me reconstruct where I was") are planning
# prefixes, but the body that follows them quotes probe output and arithmetic
# already done.  Any of these phrases in the lead window marks the reply as a
# state rebuild, and _is_planning_response declines to fire on it.
_RECONSTRUCTION_PHRASES = (
    "findings from the probe",
    "the probe showed",
    "the probe output",
    "full render tail",
    "pre tail",
    "i was mid-analysis",
    "i was analyzing",
    "i was working on",
    "i was in the middle of",
    "let me reconstruct",
    "where i stopped",
    "where i left off",
    "reconstruct what i know",
    "reconstruct exactly where",
    "reconstruct the state",
    "rebuild the state",
    "recap of the situation",
    "the situation:",
    "working directory:",
    "the task: continue",
    "next step (item",
    "blocked on the",
)

_PLANNING_PREFIXES = (
    "let me ",
    "let's ",
    "lets ",
    "i will ",
    "i'll ",
    "i'm going to ",
    "i am going to ",
    "i need to ",
    "i should ",
    "the user wants me to ",
)

# Connectives a model parks in front of the plan: "Now let me ...", "Next, I'll
# ...", "Alright, let's ...".  They carry nothing, but they used to defeat the
# match — the prefix list spelled out "now i'll" and "next i will" and missed
# "now let me", which is the single most common way a mid-task step opens.  A
# response that opened that way fell through to the final-answer return and
# ended the session on a sentence announcing work that never ran.  Strip the
# connectives instead of enumerating every prefix crossed with every lead-in.
_PLANNING_LEADINS = (
    "now",
    "next",
    "then",
    "first",
    "finally",
    "so",
    "ok",
    "okay",
    "alright",
    "good",
    "great",
    "perfect",
)

# A plan announcement is forward-looking from the outset.  Once this much prose
# has gone by, a "let me ..." sentence is a follow-up step appended to an answer
# that has already been given, and the answer is the part that matters.
_PLANNING_LEAD_MAX_CHARS = 200

# A reply ending on a colon is introducing work it never did — "Now let me update
# the smoke test:" with nothing after it.  This is the wording-independent half
# of the test: it catches openers no prefix list anticipated.  Bounded by length
# because a long answer that happens to close on a colon (a heading before a
# table the model then failed to emit) is still mostly answer, and discarding it
# costs more than the missed continuation.
_PLANNING_COLON_MAX_CHARS = 400


def _strip_planning_leadin(text: str) -> str:
    """Drop leading connectives so the planning phrase lands at position 0."""
    for _ in range(3):  # "Ok, so now let me ..." — a few stack, never many
        for w in _PLANNING_LEADINS:
            for sep in (", ", " "):
                if text.startswith(w + sep):
                    text = text[len(w) + len(sep) :].lstrip()
                    break
            else:
                continue
            break
        else:
            return text
    return text


def _is_planning_response(content: str) -> bool:
    """Return True if the response looks like a plan announcement rather than a final answer.

    Detects patterns like "Let me create X and then push it" where the model
    states its intent in future tense but stops before executing tool calls.
    Only returns True when tools are available (caller's responsibility).

    A trailing planning sentence does not make the whole response a plan.  Models
    routinely answer at length and then close with "Let me verify that link" ahead
    of one last tool call; treating that as a plan would discard the answer, so the
    planning phrase only counts while it is still near the start of the text.
    """
    if not content:
        return False
    # Strip thinking blocks
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    lower = text.lower()
    # A reconstruction opener is not a plan announcement.  After a context
    # compaction the harness itself asks the model to rebuild its state, and
    # every such reply opens with "Let me reconstruct ..." or "I need to
    # continue ..." -- planning prefixes, every one.  What separates the two
    # is what follows: a plan announces work and stops; a reconstruction
    # names work already done.  The pending-work phrases are that evidence,
    # and a reply holding any of them is mid-task by definition.
    if any(p in lower for p in _RECONSTRUCTION_PHRASES):
        return False

    # Every sentence or line start inside the lead window is a candidate opener,
    # each checked with its connectives stripped.  Matching on sentence starts
    # rather than on ". <prefix>" substrings is what lets "Good — X exists. Now
    # let me update the test." register: the plan is the second sentence and the
    # connective sits between the separator and the phrase.
    starts = [0]
    for sep in (". ", "\n"):
        idx = lower.find(sep)
        while idx != -1 and idx <= _PLANNING_LEAD_MAX_CHARS:
            starts.append(idx + len(sep))
            idx = lower.find(sep, idx + 1)
    for start in starts:
        head = _strip_planning_leadin(lower[start:].lstrip())
        if any(head.startswith(p) for p in _PLANNING_PREFIXES):
            return True

    if lower.endswith(":") and len(text) <= _PLANNING_COLON_MAX_CHARS:
        return True
    return False


# Filler a model emits when it treats a continuation prompt as an announcement to
# accept rather than work to resume.  Matched only against short replies, so an
# answer that happens to open with "Understood" still reaches the user intact.
_ACK_PHRASES = (
    "ready for the next message",
    "ready for your next",
    "awaiting further instructions",
    "awaiting your next",
    "context window management acknowledged",
    "acknowledged. ready",
    "understood. continuing",
    "understood, continuing",
    "continuing based on the context summary",
    # Mechanics reported as if they were the answer.  After a long tool run a
    # model sometimes signs off on the plumbing — "Done. Tool called
    # successfully." — which says the call returned, not what it found.  The
    # user asked about the task, never about the tool, so this is filler
    # however the run went.  Anchored on "tool" on purpose: a bare "Task
    # completed successfully" is a real answer for a task that was an action.
    "tool called successfully",
    "tool call succeeded",
    "tool call was successful",
    "tool call completed successfully",
    "tool executed successfully",
    "tool ran successfully",
    "called the tool successfully",
    "tools called successfully",
)
_ACK_MAX_CHARS = 200


def _is_acknowledgment_response(content: str) -> bool:
    """Return True if the response is content-free filler rather than an answer.

    A compaction or continuation prompt asks the model to resume work.  Weaker
    models sometimes reply "Understood. Ready for the next message." and stop,
    which the caller would otherwise hand back as the final answer — ending a
    long task on a non-answer.  Only short replies qualify: real work that opens
    with an acknowledgment goes on to say something.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _ACK_MAX_CHARS:
        return False
    lower = text.lower()
    return any(p in lower for p in _ACK_PHRASES)


# ── content-free replies, detected structurally ────────────────────────────
#
# _ACK_PHRASES and _META_PHRASES catch filler by recognising its exact wording,
# which means each new phrasing of the same failure needs its own entry — and
# the failure has unlimited phrasings.  "Working directory confirmed: <uuid>"
# matched nothing; neither did "Ready.", nor "Ready. What would you like me to
# do?", nor "The user asked me to call a tool" (the list had "you want me to
# call a tool", one pronoun away).
#
# The test below is about content rather than wording: strip everything the
# prompt itself supplied — the working directory, the date, the session uuid,
# stock status words, stock hand-backs, claims that the plumbing worked — and
# see whether anything is left.  A reply that says nothing the prompt did not
# already say is filler however it is phrased.
#
# Deliberately conservative: a single surviving content word is enough to keep
# a reply.  "Done — 3 files updated." keeps "3", "files", "updated" and lives;
# "Working directory confirmed: 9f1fd947-..." keeps nothing and does not.

# Session metadata the prompt states and a stuck model reads back.
_METADATA_PHRASES = (
    "working directory",
    "today's date",
    "todays date",
    "current date",
    "agent local filesystem",
    "local filesystem",
    "sandbox filesystem",
    "staging area for file transfers",
    "file operations policy",
    "context compacted",
    "original instruction",
    "summary of prior work",
    "reference only",
)

# Stock openers that report on the exchange instead of contributing to it.
#
# "done" is deliberately absent.  It reports the work rather than the exchange —
# the same distinction that keeps "Task completed successfully." an answer — and
# a run that finished may legitimately sign off with nothing more than "All
# done!".  Dropping a reply on the strength of that word alone would end such a
# run on silence, which is worse than the filler this catches.
_STATUS_WORDS = frozenset(
    (
        "ready",
        "ok",
        "okay",
        "understood",
        "acknowledged",
        "confirmed",
        "confirm",
        "noted",
        "sure",
        "certainly",
        "affirmative",
        "yes",
        "yep",
    )
)

# Stock closings that hand the turn back without saying anything.
_HANDBACK_PHRASES = (
    "what would you like me to do",
    "what would you like to do",
    "what would you like next",
    "what would you like me to",
    "how can i help",
    "how may i help",
    "anything else",
    "let me know",
    "please specify",
    "could you specify",
    "please provide",
    "awaiting",
    "standing by",
    "next instruction",
    "next message",
    "waiting for",
    "ready when you are",
)

# Claims that the plumbing worked.  Stripped rather than matched outright, so a
# reply that reports success *and* says what came of it keeps its content:
# "The command ran successfully and printed 42" loses the clause but keeps "42".
_MECHANICS_RE = re.compile(
    r"\b(?:the\s+|all\s+)?(?:tool(?:\s+call)?s?|command|script|code|call)\b"
    r"[^.;\n]{0,40}"
    r"\b(?:succeeded|successful|successfully|completed|complete|executed|"
    r"ran|run|finished|printed|returned|errors?)\b",
    re.I,
)
# The tail of a mechanics claim, which routinely falls outside the window above:
# "...was printed with no errors".  Its own pattern so the claim is stripped
# whole rather than leaving "errors" behind as if it were a finding.
_NO_ERRORS_RE = re.compile(
    r"\b(?:with\s+)?no\s+errors?\b|\bwithout\s+(?:any\s+)?errors?\b"
    r"|\berror[\s-]free\b",
    re.I,
)

# A session uuid and an absolute path are the two shapes of prompt metadata no
# static phrase list can hold: both are minted per session.
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}/?")

# Words carrying no information wherever they appear.
_FILLER_WORDS = frozenset(
    (
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "so",
        "then",
        "now",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "am",
        "i",
        "you",
        "it",
        "its",
        "my",
        "your",
        "me",
        "we",
        "us",
        "this",
        "that",
        "these",
        "those",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "as",
        "by",
        "have",
        "has",
        "had",
        "do",
        "did",
        "does",
        "will",
        "would",
        "should",
        "can",
        "could",
        "no",
        "not",
        "any",
        "all",
        "up",
        "out",
        "if",
        "there",
        "here",
        "what",
        "which",
        "who",
        "how",
        "user",
        "assistant",
        "task",
        "next",
        "further",
        "instructions",
        "instruction",
        "message",
        "please",
        "thanks",
        "thank",
    )
)

# Long enough for a short paragraph of filler, short enough that real work runs
# past it.  Matches _META_MAX_CHARS in spirit: length is what separates a filler
# reply from an answer that merely opens with filler.
_CONTENT_FREE_MAX_CHARS = 400


def _content_residue(text: str, data_path: str | None = None) -> list[str]:
    """Words left in ``text`` once everything the prompt supplied is removed."""
    lower = text.lower()
    # The session's own directory first: its basename is a uuid the model quotes
    # verbatim, and stripping the path before the generic patterns keeps a real
    # path in an answer ("the bug is in /etc/hosts") from being mistaken for it.
    if data_path:
        for token in (str(data_path).lower(), Path(str(data_path)).name.lower()):
            if token:
                lower = lower.replace(token, " ")
    lower = _UUID_RE.sub(" ", lower)
    lower = _ABS_PATH_RE.sub(" ", lower)
    lower = _MECHANICS_RE.sub(" ", lower)
    lower = _NO_ERRORS_RE.sub(" ", lower)
    for phrase in _METADATA_PHRASES + _HANDBACK_PHRASES:
        lower = lower.replace(phrase, " ")
    return [
        w
        for w in re.findall(r"[a-z0-9]+", lower)
        if w not in _FILLER_WORDS and w not in _STATUS_WORDS
    ]


def _is_content_free_response(content: str, data_path: str | None = None) -> bool:
    """Return True if the reply adds nothing the prompt did not already contain.

    The wording-independent counterpart to ``_is_acknowledgment_response`` and
    ``_is_meta_commentary_response``: those two name the filler they know, this
    one recognises filler by the absence of anything else.

    Meaningful only about a reply to a synthetic prompt — see
    ``_is_answering_a_nudge``.  "All done!" is filler as an answer to "resume the
    task" and a fair sign-off after a run that did the work, and nothing in the
    text tells the two apart; what tells them apart is the question.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _CONTENT_FREE_MAX_CHARS:
        return False
    return not _content_residue(text, data_path)


def _is_answering_a_nudge(messages: list) -> bool:
    """True if the most recent user turn is one the harness wrote, not the user.

    The continuation prompts and the compacted prompt all say the same thing —
    resume the task — so a content-free reply to one of them is a refusal to
    resume.  After a genuine user turn the same reply may be a real answer, so
    the structural test is scoped to this case.

    A tool result is skipped over, and so is the assistant tool-call message
    that asked for it: the last *user* turn before them is still the prompt
    that set the model going, so a reply that follows a tool call is still
    answering a harness turn when that prompt was one of these.  This is what
    lets the declined-nudge recovery fire after a tool call as well as before
    one — the model answered the nudge by calling a tool, the tool answered,
    and the model then said the task is unfinished anyway.
    """
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") in ("tool", "assistant"):
            continue
        if msg.get("role") != "user":
            break
        content = msg.get("content")
        if not isinstance(content, str):
            return False
        return (
            content
            in (
                _ACK_CONTINUATION_PROMPT,
                _FINAL_CONTINUATION_PROMPT,
                _REPEAT_RECOVERY_PROMPT,
                _NO_THINK_RETRY_PROMPT,
                _NO_THINK_ACT_PROMPT,
                _CONTINUATION_AFTER_NUDGE_PROMPT,
            )
            or content.startswith("[CONTEXT COMPACTED]")
            or "Use this exact JSON format:" in content
        )
    return False


# Shell tools make a poor example for a stuck model: `bash` is the one call it
# can satisfy without doing anything ("echo ok"), which passes the format check,
# resets the continuation counter, and advances the task not at all.  Lead with
# them only when the task itself reads like shell work.
_SHELL_TOOLS = ("bash", "shell", "run_command")
_FILE_TOOLS = ("write_file", "create_file", "read_file", "list_files")
_SHELL_TASK_HINTS = (
    "bash",
    "shell",
    "terminal",
    "command",
    "run ",
    "execute",
    "script",
    "install",
    "compile",
    "build",
    "git ",
    "npm",
    "pip ",
    "docker",
    "make ",
)


# A reply that discusses the instructions instead of following them.  Weaker
# models answer a continuation prompt by narrating it back — "I understand you
# want me to call a tool without any text" — which is neither a plan nor an
# acknowledgment, so without this it falls through every guard and is handed to
# the user as the final answer.
_META_PHRASES = (
    "i understand you want me to",
    "i understand that you want me to",
    "you want me to call a tool",
    "you may be testing",
    "testing my ability",
    "let me know what specific",
    "let me know what command",
    "i'll call it immediately",
    "i will call it immediately",
    "without any additional text",
    "without any extra text",
)
# Looser than _ACK_MAX_CHARS: this filler runs to a short paragraph, but real
# work still runs longer than one.
_META_MAX_CHARS = 700


def _is_meta_commentary_response(content: str) -> bool:
    """Return True if the reply is about the prompt rather than about the task.

    Only short replies qualify, on the same reasoning as
    ``_is_acknowledgment_response``: an answer that mentions the instructions in
    passing goes on to say something, and length is what separates the two.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _META_MAX_CHARS:
        return False
    lower = text.lower()
    return any(p in lower for p in _META_PHRASES)


def _build_tool_example(tool_registry, task: str = "") -> str:
    """Return a filled-in JSON tool-call example using the first available tool's schema.

    Prefers common action tools (write_file, create_file, bash) so the example
    contains real argument names rather than an empty ``{}``.  Shell tools lead
    only for shell-shaped tasks (see ``_SHELL_TASK_HINTS``); otherwise they trail
    the file tools but stay in the list, so a registry holding nothing else still
    produces a usable example.
    """
    lower_task = (task or "").lower()
    if any(hint in lower_task for hint in _SHELL_TASK_HINTS):
        preferred = _SHELL_TOOLS + _FILE_TOOLS
    else:
        preferred = _FILE_TOOLS + _SHELL_TOOLS
    tool_names = sorted(tool_registry.tools) if tool_registry else []
    # Pick preferred first, otherwise fall back to first alphabetically
    chosen = (
        next((t for t in preferred if t in tool_registry.tools), None) if tool_registry else None
    )
    if not chosen:
        chosen = tool_names[0] if tool_names else "bash"

    # Try to pull argument names from the schema
    sample_args: dict = {}
    try:
        items = tool_registry.get_tool_items()
        for item in items:
            fn = item.get("function", {}) if isinstance(item, dict) else {}
            if fn.get("name") == chosen:
                props = fn.get("parameters", {}).get("properties", {})
                for param_name, param_schema in list(props.items())[:2]:
                    ptype = param_schema.get("type", "string")
                    sample_args[param_name] = "<string>" if ptype == "string" else f"<{ptype}>"
                break
    except Exception:
        pass

    # Fall back to a sensible shape for well-known tools
    if not sample_args:
        _defaults = {
            "bash": {"command": "<shell command>"},
            "shell": {"command": "<shell command>"},
            "run_command": {"command": "<shell command>"},
            "write_file": {"path": "<file path>", "content": "<file content>"},
            "create_file": {"path": "<file path>", "content": "<file content>"},
            "read_file": {"path": "<file path>"},
        }
        sample_args = _defaults.get(chosen, {"input": "<value>"})

    return json.dumps({"name": chosen, "arguments": sample_args})


# Commands that report nothing about the world and change nothing in it.  A model
# cornered by tool_choice=required reaches for one of these to satisfy the
# requirement: the call succeeds, the task stands still.
_NOOP_COMMANDS = ("echo", "printf", "true", ":")
# Shell metacharacters that make a command consequential no matter how it starts:
# `echo x > f.py` writes a file, `echo $(git rev-parse HEAD)` reads a repo.
_CONSEQUENTIAL_SHELL_CHARS = (">", "|", "&", ";", "$(", "`", "<")


def _is_noop_tool_call(name: str, arguments: dict) -> bool:
    """Return True if this call cannot advance the task.

    Only shell tools qualify.  Every other tool does something observable by
    definition — a read returns content, a write lands a file — so there is no
    no-op shape to recognise.  A shell call is a no-op only when its whole
    command is one of ``_NOOP_COMMANDS`` used plainly: any redirect, pipe,
    substitution, or chaining means it is doing real work.
    """
    if name not in _SHELL_TOOLS:
        return False
    command = ""
    for key in ("command", "cmd", "script"):
        value = arguments.get(key)
        if isinstance(value, str):
            command = value.strip()
            break
    if not command:
        # A shell tool called with no command at all is the emptiest call there is.
        return True
    if any(c in command for c in _CONSEQUENTIAL_SHELL_CHARS):
        return False
    first = command.split(maxsplit=1)[0]
    return first in _NOOP_COMMANDS


# The task restated in the continuation prompt is trimmed to this much: enough to
# name the work again, short enough not to re-inflate a context the model is
# already struggling in.
_CONTINUATION_TASK_MAX_CHARS = 300


def _build_planning_continuation_prompt(
    tool_registry, continuation_count: int, task: str = ""
) -> str:
    """Build a direct continuation prompt for models stuck in planning mode.

    Includes a concrete JSON tool-call example (with real argument shapes) so the
    raw-tool-call parser can catch it even on models that don't honour
    tool_choice=required (e.g. Ollama).

    The task is restated alongside the example because that is what keeps the
    reply on the work.  A bare format command ("Do not write any text") leaves a
    weak model nothing to act on but the instruction itself, which it answers
    instead of working: "I understand you want me to call a tool without any
    text."  Naming the task gives the next call something to be about.
    """
    tool_names = sorted(tool_registry.tools)[:6] if tool_registry else []
    example = _build_tool_example(tool_registry, task)
    tools_list = ", ".join(tool_names)
    task_text = " ".join((task or "").split())
    if len(task_text) > _CONTINUATION_TASK_MAX_CHARS:
        task_text = task_text[:_CONTINUATION_TASK_MAX_CHARS].rstrip() + "..."
    task_line = f"Task: {task_text}\n" if task_text else ""
    if continuation_count > 1:
        lead = (
            "Your entire reply must be one JSON object: the tool call that "
            "takes the next step on this task, and nothing else."
        )
    else:
        lead = (
            "Take the next step on this task now by calling a tool. Reply with the tool call only."
        )
    return (
        f"{task_line}{lead}\nUse this exact JSON format:\n{example}\nAvailable tools: {tools_list}"
    )


# Prompt used to resume a final answer that was cut off mid-stream — by the
# output token limit, or by a host that dropped the tail (see _looks_incomplete).
# It does not name a cause: the model is being asked to finish a sentence, and
# telling it why the sentence stopped invites a reply about the interruption.
_FINAL_CONTINUATION_PROMPT = (
    "Your previous reply was cut off mid-sentence. Continue from exactly where "
    "it stopped. Do not repeat anything you already wrote, do not restate the "
    "question, and do not add any preamble — just continue the text seamlessly."
)

# Prompt used to push past a content-free acknowledgment.
_ACK_CONTINUATION_PROMPT = (
    "Do not acknowledge or restate the status. Resume the task now: either call "
    "the next tool you need, or give the final answer if the task is already done."
)

# Prompt used to break a verbatim repetition loop inside a single turn — the
# model re-emitting a short span ("Go. OK. Writing.") that feeds itself back as
# context.  It names the failure because the model cannot see it: from inside
# the loop, each copy looks like the next thing to say.
_REPETITION_CONTINUATION_PROMPT = (
    "You are repeating the same text over and over. Stop. Do not repeat any of "
    "the text above. Say something new, or if the task is finished, give the "
    "final answer once and stop."
)

# Prompt handed to a model whose identical tool call just tripped the
# repeated-call guard.  The guard's own bail names the failure; this prompt is
# what turns it into a recovery instead of a dead end: it arrives as a user
# turn the model must answer, and it asks for a *different* action rather than
# a restated one.  The task is restated because a model that has just been
# told off tends to answer the telling-off instead of the work.
_REPEAT_RECOVERY_PROMPT = (
    "Your last tool call just repeated an earlier call exactly — same tool, "
    "same arguments — and returned the same result, so the run was stopped to "
    "break the loop. The task is not done. Change strategy now:\n"
    "- Use what the earlier results already gave you instead of calling the "
    "same tool again (read a trimmed result back with result_read or "
    "result_grep if you need the part that was cut).\n"
    "- Or take a genuinely different step: different arguments, a different "
    "tool, a smaller subtask, or run_code to combine what you have.\n"
    "- Or, if the task cannot be finished from here, say plainly what is "
    "blocking it and give the user the best answer you have.\n"
    "Do not call the same tool with the same arguments again."
)

# Prompt for the one retry given to a turn that reasoned and never answered.
# Paired with thinking switched off for that turn — the prompt asks and the
# switch enforces, because a model that just spent a whole budget thinking will
# do it again if the template still lets it.
_NO_THINK_RETRY_PROMPT = (
    "You have already done the thinking for this task. Write the final answer "
    "now, directly and in full. Do not reason further, do not restate the "
    "question, and do not call any more tools."
)

# The tools-aware counterpart, used when the run has tools of its own.  The
# answer-only prompt above forbids tool calls, which is right for a plain
# question and a trap for a task mid-flight: a model whose thinking ended on
# "next I edit the file" is told to answer without the tool it just planned,
# argues with the instruction instead of complying, and the run ends on that
# argument as if it were the answer.  This prompt leaves both doors open, so
# the honest move — act, or answer if the work is already done — is always
# available.  With no tools in the payload the "call a tool" half is vacuous
# and the plain retry is used instead.
_NO_THINK_ACT_PROMPT = (
    "You have already done the thinking for this task. Act now: call the next "
    "tool you need to finish the task, or write the final answer in full if "
    "the work is complete. Do not reason further and do not restate the "
    "question."
)

# Prompt handed to a model that answered a harness nudge by arguing that the
# task is not finished instead of answering.  The nudge asked for an answer;
# the reply named the work still missing.  That is a continue request wearing
# an answer's clothes — handing it back ends the task on the model's own
# statement that it is unfinished, so the tools it says it needs are handed
# back with it.
_CONTINUATION_AFTER_NUDGE_PROMPT = (
    "You replied that the task is not finished. Continue it now: call the "
    "next tool you need and keep working. Give the final answer only when "
    "the task is done."
)

# What a reply says when the work behind it is not finished.  Matched only
# against replies to harness nudges — a narrow window — and budgeted, so a
# false positive costs one extra turn, not the answer.  The bare "haven't"
# is deliberately absent: it reads on third parties in honest answers ("the
# maintainers haven't merged it") as often as on the task.  The first-person
# forms below are what a declined nudge actually says.
_PENDING_WORK_PHRASES = (
    # The model says it cannot act under the constraint the nudge named.
    "can't call",
    "cannot call",
    "can't run",
    "cannot run",
    "can't apply",
    "cannot apply",
    "can't edit",
    "cannot edit",
    "no more tools",
    "not allowed to call",
    "tool calls are no longer",
    "cannot make the changes",
    "can't make the changes",
    # The model says its own work is not done.
    "i haven't",
    "i have not",
    "we haven't",
    "we have not",
    "hasn't been",
    "has not been",
    "not been made",
    "not done",
    "not yet",
    "isn't complete",
    "not complete",
    "incomplete",
    "still need",
    "left to do",
    "yet to",
    "before i can",
)


def _signals_pending_work(text: str) -> bool:
    """True when a reply says the task behind it is unfinished.

    The detector for a declined nudge: the model was told to answer now and
    answered by explaining what it has not done yet.  Deliberately narrow —
    it runs only on replies to harness-written prompts, where the cost of a
    false positive is one budgeted continuation and the cost of a miss is a
    task that ends on the model's own "this is incomplete".
    """
    if not text:
        return False
    body = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    if not body:
        return False
    lower = body.lower()
    return any(p in lower for p in _PENDING_WORK_PHRASES)


def _extract_final_response(content: str | None, full_reasoning: str, full_content: str) -> str:
    """Clean up the final text response, stripping think tags and applying fallbacks."""
    last_response = content or ""
    if "</think>" in last_response:
        last_response = _strip_think_blocks(last_response)
    elif "<think>" in last_response:
        # An opener with no closer.  Two readings: the model was still
        # thinking when the turn ended (everything from the opener on is
        # reasoning), or it was *quoting* a template and the host treated
        # the quoted opener as a real one -- glm-5.3-flash:cloud explaining
        # the Qwen3.5 chat template loses its tail this way, done_reason
        # "stop" and all.  Either way the text after the opener is not the
        # answer: cut there.  The cut is what makes the turn read as
        # incomplete downstream (_looks_incomplete) and earn a resume;
        # leaving the opener in the answer would end the run on a sentence
        # that stops mid-quote with no evidence anything went wrong.
        last_response = last_response.rsplit("<think>", 1)[0]
    # Fallback: if the content was empty but the thinking field had the answer,
    # surface the reasoning so the user gets a non-empty reply.
    if not last_response or not last_response.strip():
        if full_reasoning and full_reasoning.strip():
            last_response = full_reasoning.strip()
        elif full_content and "<think>" in full_content and "</think>" in full_content:
            # Model put entire answer inside inline <think> tags
            think_body = full_content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
            if think_body:
                last_response = think_body
    return last_response


def _is_reasoning_only(content: str | None, full_reasoning: str, full_content: str) -> bool:
    """True when a turn produced thinking and no answer at all.

    A thinking model that spends its whole output budget reasoning ends the
    turn with an empty ``content`` and a full reasoning field.  The fallback in
    _extract_final_response then hands that thinking back as the reply, which
    is right for a host that simply puts the answer in the other field — and
    wrong for a resume.  Thinking is not a partial answer: handed back as one,
    with a prompt asking the model to continue from where it stopped, it only
    makes the model think the same thoughts again, and every pass gets stitched
    on to the last until the user is reading the same paragraph four times.
    """
    answer = content or ""
    if "</think>" in answer:
        answer = _strip_think_blocks(answer)
    if answer.strip():
        return False  # the turn wrote real answer text; resume from that
    return bool(_extract_final_response(content, full_reasoning, full_content).strip())


# How much of a resumed turn to match against the answer so far when looking
# for the seam.  Long enough that a match is not a coincidence, short enough
# that the scan stays linear on an answer of any length.
_OVERLAP_PROBE = 120
# A resumed turn shorter than this is not treated as a repeat just because its
# text appears somewhere in the answer already: a resume that closes a bracket
# or finishes a word is a few characters long, and those few characters are
# bound to occur earlier in any long answer.
_MIN_REPEAT_CHARS = 40


def _overlap_len(prefix: str, partial: str) -> int:
    """How much of ``partial``'s opening the answer so far already ends with.

    The length of the longest suffix of ``prefix`` that ``partial`` repeats at
    its start — the seam to drop when stitching the two together.
    """
    probe = partial[:_OVERLAP_PROBE]
    if not probe:
        return 0
    # A seam longer than the probe: find where the probe sits in ``prefix`` and
    # check the rest from there.  Earliest match first — the earlier the seam
    # starts in ``prefix``, the more of ``prefix`` the resumed turn repeated.
    if len(partial) >= _OVERLAP_PROBE:
        idx = prefix.find(probe)
        while idx != -1:
            if partial.startswith(prefix[idx:]):
                return len(prefix) - idx
            idx = prefix.find(probe, idx + 1)
    # A seam shorter than the probe never matches the search above, since only
    # the head of the probe is in ``prefix`` at all.  Scan for it directly,
    # longest first, bounded by the probe so this stays cheap on long answers.
    for size in range(min(len(prefix), len(partial), _OVERLAP_PROBE), 0, -1):
        if prefix.endswith(partial[:size]):
            return size
    return 0


def _stitch_continuation(prefix: str, partial: str) -> str:
    """Join a resumed turn onto the answer so far, dropping what it repeats.

    ``_FINAL_CONTINUATION_PROMPT`` asks the model not to repeat itself, and a
    model that obeys can be concatenated as it stands.  One that does not —
    routinely a thinking model, which re-derives an answer rather than picking
    it up mid-sentence — hands back the same text again, and a run that
    concatenates blindly shows the user three copies of one paragraph.

    Returning ``prefix`` unchanged is also the signal that the resume achieved
    nothing, which is why the caller compares lengths rather than resuming on
    faith.
    """
    if not prefix:
        return partial
    if not partial.strip():
        return prefix
    # The seam comes first: a turn that repeats the last paragraph and then
    # carries on is the good case, and trimming the seam keeps what it added.
    trimmed = partial[_overlap_len(prefix, partial) :]
    if not trimmed.strip():
        return prefix  # the turn was the seam and nothing else
    if len(partial.strip()) >= _MIN_REPEAT_CHARS and partial.strip() in prefix:
        # Repeated text that is not at the seam: a turn that went back and
        # re-wrote a paragraph from the middle of the answer.
        return prefix
    return prefix + trimmed


# ── verbatim degeneration inside one turn ────────────────────────────────────
#
# The failure this catches is not the loop above: it is a single turn that
# re-emits the same short span until the output budget runs out — "Go. OK.
# Writing. Let me output." over and over.  Nothing in the loop keys on it,
# because every other guard counts turns or tool calls and this is neither.
#
# The span is contiguous and sits at the tail, which is what makes it cheap to
# find: only the end of the reply has to be scanned, and the period is bounded
# by the window.  A period is a candidate when it repeats enough times to be
# degenerate rather than emphatic — "very very very" is a period of 5 and is
# left alone, while a repeated sentence is not.
_MIN_REPEAT_UNIT = 4  # shortest period that can be a loop, in chars
_MIN_REPEAT_COPIES = 3  # copies of a long period that make it degenerate
_LONG_REPEAT_UNIT = 16  # a period this long needs only _MIN_REPEAT_COPIES
_SHORT_REPEAT_COPIES = 6  # a short period needs this many to be degenerate
_REPEAT_WINDOW = 600  # only this much of the tail is scanned


def _collapse_ws(text: str) -> str:
    """Whitespace-normalized view, for comparing spans that differ only in it."""
    return " ".join(text.split())


def _copies_required(period: int) -> int:
    """How many contiguous copies of ``period`` make a loop, not emphasis."""
    return _MIN_REPEAT_COPIES if period >= _LONG_REPEAT_UNIT else _SHORT_REPEAT_COPIES


def _repetition_span(text: str) -> tuple:
    """The repeated tail of ``text``, as ``(period, copies, start)``.

    ``(0, 0, 0)`` when there is no loop.  Whitespace is collapsed first, so a
    loop that varies its spacing still reads as one span.

    The period is found by periodicity, not by tiling from the end: ``p`` is a
    period of a suffix when ``tail[i] == tail[i - p]`` for every ``i`` past the
    start of that suffix.  Tiling from the end would fail on the very case this
    exists for — a loop cut off mid-copy by the output budget, whose last
    "unit" is a truncated fragment that matches nothing.  Periodicity does not
    care: a truncated final copy is still periodic.

    ``start`` is where the periodic suffix begins in the collapsed text, so the
    caller can keep everything before the loop and the first copy of it.
    """
    collapsed = _collapse_ws(text)
    if len(collapsed) < _MIN_REPEAT_UNIT * _MIN_REPEAT_COPIES:
        return (0, 0, 0)
    tail = collapsed[-_REPEAT_WINDOW:]
    n = len(tail)
    best = (0, 0, 0)
    # A period longer than half the tail cannot repeat even twice, so the
    # search stops there.  It must not stop at n // copies: the last copy is
    # usually the truncated one, and capping here is what would hide the loop.
    for period in range(_MIN_REPEAT_UNIT, n // 2 + 1):
        # The earliest a periodic suffix can start: one past the last position
        # where the period fails to hold.
        start = 0
        for i in range(period, n):
            if tail[i] != tail[i - period]:
                start = i - period + 1
        # A truncated final copy still counts when it is at least half a unit:
        # a loop cut off by the output budget is the case this exists for, and
        # its last copy is the one the budget cut.  A one-character tail is not
        # a copy of anything.
        span = n - start
        copies = span // period
        if span % period >= period // 2:
            copies += 1
        if copies >= _copies_required(period) and period * copies > best[0] * best[1]:
            best = (period, copies, start)
    return best
