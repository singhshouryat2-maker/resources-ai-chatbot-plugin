"""
Fits a prompt into the context window of the model.

A prompt that is longer than the window is refused as a whole, so the user gets
no answer. If that would happen, the least important parts are left out.
"""
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Tuple

from api.tools.log_parser import extract_relevant_log_lines, is_pasted_build_log

UPLOADED_FILES_LABEL = "[User Uploaded Files]"
GRAPH_LABEL = "[Source: plugin_relation_graph]"
CUT_MARK = "\n... [shortened] ...\n"
# Only these files are read as logs. A long script can have "[ERROR]" in it too,
# but its other lines matter.
LOG_FILE_PATTERN = re.compile(r'<uploaded_file name="[^"]*\.(?:log|txt)">', re.IGNORECASE)
# How much of the room that is left a part may take. The search results come
# last and get the rest.
USER_INPUT_SHARE = 0.75
HISTORY_SHARE = 0.33


@dataclass(frozen=True)
class PromptLimit:
    """The most tokens a prompt may have, and how the model counts them."""
    max_tokens: int
    count_tokens: Callable[[str], int]

    def shorten(self, text: str, room: int) -> str:
        """Leave out the middle of a text that has more tokens than there is room."""
        shortened, keep = text, len(text) // 2
        while keep and (size := self.count_tokens(shortened)) > room:
            keep = keep * max(room, 0) // size
            shortened = text[:keep] + CUT_MARK + text[len(text) - keep:]

        return shortened if keep else ""

    def shorten_log(self, log: str, room: int) -> str:
        """
        Reduce a long build log to its error lines, and shorten these if needed.
        The first and the last line stay too, as they can be the user's question
        or the tags around an uploaded file.
        """
        lines = log.strip().splitlines()
        if self.count_tokens(log) <= room or len(lines) < 3:
            return self.shorten(log, room)

        errors = extract_relevant_log_lines(
            "\n".join(lines[1:-1]), context_before=0, context_after=0)
        return self.shorten("\n".join((lines[0], errors, lines[-1])), room)


def fit_parts(
    limit: PromptLimit,
    room: int,
    question: str,
    history: List[str],
    context: str
) -> Tuple[str, List[str], str]:
    """
    Shorten the parts of a prompt until they fit into the room together.

    Args:
        limit (PromptLimit): Counts the tokens.
        room (int): Tokens available for all parts.
        question (str): The user's message, which can be a pasted log.
        history (List[str]): Earlier messages, the oldest first.
        context (str): Search results, then the content of uploaded files.

    Returns:
        Tuple[str, List[str], str]: The question, history and context to use.
    """
    shorten = limit.shorten_log if is_pasted_build_log(question) else limit.shorten
    question = shorten(question, int(room * USER_INPUT_SHARE))
    room -= limit.count_tokens(question)

    results, _, files = context.partition(UPLOADED_FILES_LABEL)
    if files:
        files = _shorten_files(files, int(room * USER_INPUT_SHARE), limit)
        room -= limit.count_tokens(files)

    history = _keep_newest(history, int(room * HISTORY_SHARE), limit)
    room -= sum(limit.count_tokens(message) for message in history)

    return question, history, _keep_best_results(results, room, limit) + files


def _shorten_files(files: str, room: int, limit: PromptLimit) -> str:
    """Give each uploaded file the same share. What one doesn't need goes to the next."""
    header = f"\n\n{UPLOADED_FILES_LABEL}\n"
    room -= limit.count_tokens(header)
    waiting = re.split(r"\n\n(?=<uploaded_)", files.strip())
    shortened = []
    while waiting:
        file, share = waiting[0], room // len(waiting)
        is_log = LOG_FILE_PATTERN.match(file) and is_pasted_build_log(file)
        shortened.append((limit.shorten_log if is_log else limit.shorten)(file, share))
        room -= limit.count_tokens(shortened[-1])
        del waiting[0]

    return header + "\n\n".join(shortened) if any(shortened) else ""


def _keep_newest(history: List[str], room: int, limit: PromptLimit) -> List[str]:
    """Drop the oldest messages. The last one always stays, shortened if needed."""
    if not history:
        return []

    kept = [limit.shorten(history[-1], room)]
    room -= limit.count_tokens(kept[0])
    for message in reversed(history[:-1]):
        room -= limit.count_tokens(message)
        if room < 0:
            break
        kept.insert(0, message)

    return kept


def _keep_best_results(results: str, room: int, limit: PromptLimit) -> str:
    """
    Keep the best search results of every source, in their original order. Each
    source lists its best result first. Facts from the plugin graph come before
    all others, because the prompt tells the model to answer from them.
    """
    sections = re.split(r"\n\n(?=\[Source: )", results.strip())
    seen: Counter = Counter()
    ranked = []
    for position, section in enumerate(sections):
        label = section.partition("\n")[0]
        ranked.append((-1 if label == GRAPH_LABEL else seen[label], position))
        seen[label] += 1

    kept = []
    for _, position in sorted(ranked):
        size = limit.count_tokens(sections[position] + "\n\n")
        if size <= room:
            kept.append(position)
            room -= size

    return "\n\n".join(sections[position] for position in sorted(kept))
