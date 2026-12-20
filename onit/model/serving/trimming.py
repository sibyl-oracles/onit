"""Sentence-level loop detection and dropped-answer recovery.

The failure mode here is a turn that re-emits the same sentence until the
output budget runs out, and the mirror failure where a streamed answer is
dropped between the loop's last probe and the return.  Detection, the
trimming that rescues the prose, and the completeness heuristics.  Split
out of chat.py in task 2.3 step 2; chat.py re-exports every moved name.
"""

import re

from .response_analysis import _collapse_ws, _repetition_span

# ── sentence-level loop detection ───────────────────────────────────────────
#
# The periodicity scan above has a structural blind spot: a loop whose unit is
# long relative to the text can never reach the copies its period class
# requires.  A 118-character unit repeated twice is 236 characters, the scan
# caps the period at half the text (117), so the true period is never tried —
# and even if it were, a long period needs three copies and only two exist.
# deepseek-v4.1-flash:cloud produced exactly this: an eleven-sentence
# planning chant ("Go. (Producing.) Let me write. …") repeated twice, budget
# cut mid-second-copy, and every guard let it through to the user.
#
# This detector works at sentence granularity instead.  It asks whether the
# tail of the reply — a run of sentences — appears verbatim earlier in the
# reply, which a two-copy loop satisfies no matter how long the unit is.  A
# single repeated sentence (rhetorical emphasis) stays below the window floor,
# and a repeated block shorter than _SENT_LOOP_MIN_CHARS is too small to be a
# degenerate loop rather than a deliberate echo.
_SENT_LOOP_MIN_SENTENCES = 3  # shortest window that can be a loop, in sentences
_SENT_LOOP_MIN_CHARS = 40  # a window shorter than this is an echo, not a loop


def _split_sentences(text: str) -> list:
    """The reply split into sentences, whitespace-collapsed.

    Splits after ``.``/``!``/``?`` at a space or the end of text.  A sentence
    is whatever stands between two enders, so "(Producing.) Let me write." is
    one sentence when the period sits inside the parenthesis — close enough
    for loop detection, which compares whole runs, not grammar.
    """
    collapsed = _collapse_ws(text)
    parts = re.split(r"(?<=[.!?])\s+", collapsed)
    return [p for p in parts if p.strip()]


def _sentence_loop_span(text: str) -> tuple:
    """The longest repeated tail of ``text``, at sentence granularity.

    ``(sentences, copies, first)`` — the window size in sentences, how many
    times the window repeats, and the index the first copy starts at.
    ``(0, 0, 0)`` when there is no loop.  Scanned largest-window-first so the
    eleven-sentence block is reported rather than the two-sentence chant
    running inside it: the trim that consumes the result keeps the most
    original text this way.

    The tail window must reappear ending before the tail copy starts, so the
    two copies do not overlap; overlapping matches are how a single repeated
    sentence ("very very very") masquerades as a loop.  The second copy may sit
    one sentence off the aligned position — a loop whose last sentence bleeds
    into the start of the next copy shifts the phase — so the extension also
    accepts a reoccurrence at ``first + window ± 1`` and counts the off-by-one
    copy.  What it must not accept is a second occurrence far from the tail:
    two appearances of a window anywhere in the text is ordinary structure
    (a plan restated in the summary), not a loop.
    """
    sents = _split_sentences(text)
    n = len(sents)
    if n < 2 * _SENT_LOOP_MIN_SENTENCES:
        return (0, 0, 0)
    for window in range(n // 2, _SENT_LOOP_MIN_SENTENCES - 1, -1):
        tail = sents[-window:]
        first = -1
        for i in range(0, n - window + 1):
            if sents[i : i + window] == tail:
                first = i
                break
        if first == -1 or first + window > n - window:
            continue
        copies = 1
        pos = first + window
        while pos + window <= n and sents[pos : pos + window] == tail:
            copies += 1
            pos += window
        if copies == 1:
            # Phase-shifted reoccurrence: the loop unit ends with a sentence
            # that opens the next copy, so copy two starts one sentence early.
            for shift in (-1, 1):
                p = first + window + shift
                if p >= 0 and p + window <= n and sents[p : p + window] == tail:
                    copies = 2
                    break
        if sum(len(s) for s in tail) >= _SENT_LOOP_MIN_CHARS:
            return (window, copies, first)
    return (0, 0, 0)


def _trim_sentence_loop(text: str) -> str:
    """``text`` cut back to the first copy of its sentence-level loop.

    Everything before the second copy starts is kept.  The cut lands on a
    sentence boundary by construction, so the kept text ends on a complete
    sentence.  ``text`` returned unchanged when there is no loop.
    """
    window, copies, first = _sentence_loop_span(text)
    if not window or copies < 2:
        return text
    sents = _split_sentences(text)
    return " ".join(sents[: first + window]).strip() or text


def _trim_repetition(text: str) -> str:
    """``text`` cut back to the first copy of its repeated tail.

    Everything before the loop is kept, plus one copy of it.  The index comes
    from the whitespace-collapsed view, so it is mapped back onto the original
    by walking it — the user's spacing survives in what is kept.  A word
    boundary is preferred, so the answer does not end mid-word.
    """
    period, copies, start = _repetition_span(text)
    if not period or copies < 2:
        return text
    keep_collapsed = start + period
    # Walk the original, counting collapsed characters, to find the cut.
    seen = 0
    cut = len(text)
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                seen += 1
            prev_space = True
        else:
            seen += 1
            prev_space = False
        if seen >= keep_collapsed:
            cut = i + 1
            break
    trimmed = text[:cut].rstrip()
    # Snap back to a word boundary when one is close by, so the kept text does
    # not end on half a word.
    if trimmed and not text[cut : cut + 1].isspace() and cut < len(text):
        space = trimmed.rfind(" ")
        if space > len(trimmed) - 40:
            trimmed = trimmed[:space]
    return trimmed or text


# Delimiters that come in pairs.  An answer holding one of these open on its
# last line stopped in the middle of writing it.
_UNCLOSED_PAIRS = (("(", ")"), ("[", "]"))
# A fenced code block's opening or closing line, in either markdown spelling.
_FENCE_RE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})", re.MULTILINE)
# An answer cut off inside a fenced block, with the closing fence dropped
# together with the tail, is still recoverable — but only when there is
# enough of it to be worth resuming.  Below this the reply is short enough
# to hand back as-is.
_FENCE_MIN_CHARS = 200


# Chars per token when turning delivered text back into a token count.  Low on
# purpose: it overestimates what arrived, so _output_unaccounted() only fires
# when the shortfall is far too large to be an estimation error.
_CHARS_PER_TOKEN = 3
# A shortfall below this is noise — special tokens, a template suffix, a few
# multi-byte glyphs.
_MIN_UNACCOUNTED_TOKENS = 512


def _output_unaccounted(completion_tokens: int, *delivered: str) -> bool:
    """True when usage reports far more output than actually arrived.

    A host whose reasoning parser loses track mid-answer closes the stream with
    ``finish_reason="stop"`` and a token count the text cannot explain: the
    tail was generated and billed, then dropped on the way out.  Nothing in the
    response says so — the arithmetic is the only evidence there is.

    Reasoning counts as delivered.  A thinking model legitimately spends most
    of a turn on text that never reaches the answer, and charging it as missing
    would call every such turn truncated.  What this catches is the turn where
    neither the answer nor the thinking accounts for the tokens billed.
    """
    try:
        billed = int(completion_tokens)
    except (TypeError, ValueError):
        return False  # a host that reports no usage reports no evidence
    if billed <= 0:
        return False
    arrived = sum(len(t or "") for t in delivered) // _CHARS_PER_TOKEN
    return billed - arrived >= _MIN_UNACCOUNTED_TOKENS and billed > arrived * 2


def _looks_incomplete(text: str) -> bool:
    """True when a finished-looking response actually stops mid-thought.

    ``finish_reason="length"`` is the honest report of a truncated answer and
    is handled on its own.  This is for the dishonest case: a server-side
    reasoning parser that swallows the rest of the answer and still closes the
    stream with ``"stop"``.  vLLM does exactly that when the model opens a
    ``<think>`` block partway through an answer and generation ends before the
    closing tag — the usage figures report thousands of tokens the text does
    not contain, and nothing in the response says anything went wrong.

    So the text itself is the only evidence, and only an unclosed pair counts
    as evidence.  Ending without a full stop does not: answers legitimately
    end on a bare URL, a table row, or a path.  An unclosed code fence, bold
    marker, backtick or bracket is a different thing — the model was mid-token
    when it was cut off, and no finished answer looks like that.
    """
    body = (text or "").rstrip()
    if not body:
        return False
    # An odd fence count is an answer cut off inside a code block: the model
    # was mid-block when the budget ran out, and the closing fence went with
    # the tail.  A finished answer never ends inside a block it opened, so
    # with enough text behind it this is a resume, not a reply.  The length
    # floor keeps a short reply that happens to end on a lone fence line from
    # looping — there is little enough of it that handing it back costs less
    # than a resume turn.
    if len(_FENCE_RE.findall(body)) % 2:
        return len(body) >= _FENCE_MIN_CHARS
    line = body.rsplit("\n", 1)[-1].strip()
    # A closing fence is the most common way for a good answer to end, and its
    # three backticks read as an unclosed span to the checks below.
    if not line or _FENCE_RE.match(line):
        return False
    if line.count("**") % 2 or line.count("`") % 2:
        return True
    return any(line.count(opener) > line.count(closer) for opener, closer in _UNCLOSED_PAIRS)


# Prose only counts as the dropped answer if there is enough of it to be one.
_ANSWER_MIN_CHARS = 200
# A post-tool reply is an acknowledgment rather than an answer when the prose
# before it is at least this many times longer.
_ACK_RATIO = 3

# Closings that point at the answer instead of being it. However long these
# run, they are a reference to prose the caller is about to drop, so they can
# never stand in for it.
_ACK_REFERENCE_RE = re.compile(
    r"\b(?:provided|described|detailed|outlined|listed|covered|answered|shown"
    r"|summarized|summarised)\s+(?:in\s+full\s+)?above\b"
    r"|\bas\s+(?:described|detailed|outlined|noted|stated)\s+above\b"
    r"|\bsee\s+(?:the\s+)?(?:answer|response|details|list|breakdown)\s+above\b",
    re.IGNORECASE,
)


def _recover_dropped_answer(final: str, prose: str) -> str:
    """Restore answer text the model wrote before its last tool call.

    Models routinely write out the whole answer, call one more tool (save the
    file, verify a link), then close with "Done." — leaving the caller holding
    only the acknowledgment while the answer scrolls away.  When the earlier
    prose is substantial and the closing line is not, return both.

    "Not substantial" is judged against the prose, not against a fixed length:
    a closing that summarizes what it replaces ("the full answer was provided
    above, covering ...") runs to a few hundred characters and would clear any
    absolute cap while still being an acknowledgment.  Such a closing names the
    answer as being elsewhere, so _ACK_REFERENCE_RE recovers the prose whatever
    the lengths work out to.
    """
    prose = (prose or "").strip()
    if len(prose) < _ANSWER_MIN_CHARS:
        return final
    closing = (final or "").strip()
    if not closing:
        return prose
    if not _ACK_REFERENCE_RE.search(closing) and len(closing) * _ACK_RATIO > len(prose):
        return final
    return f"{prose}\n\n{closing}"
