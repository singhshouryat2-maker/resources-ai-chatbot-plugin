"""Unit tests for fitting a prompt into the context window of the model."""

import pytest
from langchain.memory import ConversationBufferMemory

from api.prompts.prompt_builder import build_prompt
from api.prompts.prompt_limit import PromptLimit

# pylint: disable=no-member

QUESTION = "How do I archive artifacts?"
LOG = "\n".join(
    [f"[INFO] Downloading artifact number {number}" for number in range(300)]
    + ["[ERROR] CheckoutTest.appliesVoucherOnce:42 expected 90 but was 100"]
    + [f"[INFO] Uploading report number {number}" for number in range(300)]
    + ["Finished: FAILURE"])


def count_words(text):
    """Stand-in for the tokenizer of a model: every word is one token."""
    return len(text.split())


def limit_for(room):
    """Limit of a model that has room for this many words next to the instructions."""
    return PromptLimit(count_words(build_prompt("", "", None)) + room, count_words)


def chat(*messages):
    """Memory of a chat in which the user and the assistant take turns."""
    memory = ConversationBufferMemory(return_messages=True)
    for number, message in enumerate(messages):
        if number % 2:
            memory.chat_memory.add_ai_message(message)
        else:
            memory.chat_memory.add_user_message(message)
    return memory


def results(**sources):
    """Search results, `source=3` gives three of them, the best one first."""
    return "\n\n".join(
        f"[Source: {source}]\n{source}-{rank} " + "word " * 10
        for source, count in sources.items() for rank in range(1, count + 1))


def uploaded(*files):
    """Context with uploaded files, each one given as (name, content)."""
    return "\n\n[User Uploaded Files]\n" + "\n\n".join(
        f'<uploaded_file name="{name}">\n{content}\n</uploaded_file>' for name, content in files)


def build(question, context, memory, room):
    """Build a prompt and check that it isn't longer than the limit."""
    limit = limit_for(room)
    prompt = build_prompt(question, context, memory, limit=limit)
    assert count_words(prompt) <= limit.max_tokens
    return prompt


def test_prompt_that_fits_is_not_changed():
    """Nothing is left out as long as there is room for everything."""
    context = results(docs=3, plugins=2) + uploaded(("build.log", LOG))
    memory = chat("Hi", "Hello! How can I help?")

    assert build(QUESTION, context, memory, 5000) == build_prompt(QUESTION, context, memory)


def test_long_chat_keeps_the_newest_messages():
    """The oldest messages are left out, the others stay in order."""
    memory = chat(*(f"message-{number} " + "word " * 10 for number in range(40)))

    prompt = build(QUESTION, "", memory, 200)

    kept = [number for number in range(40) if f"message-{number} " in prompt]
    assert 1 < len(kept) < 40
    assert kept == list(range(kept[0], 40))
    assert prompt.index("message-38 ") < prompt.index("message-39 ") < prompt.index(QUESTION)


def test_last_message_stays_even_if_it_is_long():
    """A follow-up question makes no sense without the answer it is about."""
    prompt = build(QUESTION, "", chat("Old question", "Start " + "word " * 500 + "end."), 100)

    assert "Jenkins Assistant: Start word" in prompt
    assert "end." in prompt
    assert "[shortened]" in prompt


def test_best_results_of_every_source_stay():
    """The results with the lowest rank are left out first, the order stays."""
    prompt = build(QUESTION, results(plugins=5, docs=6, discourse=5), None, 100)

    kept = [word for word in prompt.split() if word.startswith(("plugins-", "docs-", "discourse-"))]
    assert kept == ["plugins-1", "plugins-2", "plugins-3", "docs-1", "docs-2",
                    "discourse-1", "discourse-2"]


def test_facts_from_the_plugin_graph_stay():
    """The prompt tells the model to answer from these facts, so they come first."""
    context = results(plugins=5, docs=6, plugin_relation_graph=1)

    prompt = build("What does git depend on?", context, None, 70)

    assert "plugin_relation_graph-1" in prompt
    assert "docs-1 " not in prompt


@pytest.mark.parametrize("name", ["jenkins-build.log", "output.txt"])
def test_uploaded_log_keeps_its_errors(name):
    """The error lines of a long log stay, wherever they are."""
    prompt = build("Why did it fail?", uploaded((name, LOG)), None, 100)

    assert f'<uploaded_file name="{name}">' in prompt
    assert "[ERROR] CheckoutTest.appliesVoucherOnce:42 expected 90 but was 100" in prompt
    assert "Finished: FAILURE" in prompt
    assert "[INFO]" not in prompt


def test_long_script_is_not_read_as_a_log():
    """A script can print "[ERROR]". Its other lines must not get lost."""
    commands = ["#!/bin/bash", "set -e", "npm ci", 'echo "[ERROR] failed"']
    script = "\n".join(commands * 50 + ["deploy"])

    prompt = build("Explain this script", uploaded(("deploy.sh", script)), None, 100)

    assert "#!/bin/bash\nset -e\nnpm ci" in prompt
    assert "deploy\n</uploaded_file>" in prompt


@pytest.mark.parametrize("names, at_least", [
    (("notes.md", "data.csv"), 50),
    (("data.csv", "notes.md"), 20),
])
def test_long_file_leaves_room_for_the_others(names, at_least):
    """Room that a short file doesn't need goes to the next one."""
    contents = {"notes.md": "short note", "data.csv": "value " * 1000}
    context = uploaded(*((name, contents[name]) for name in names))

    prompt = build("Compare them", context, None, 100)

    assert '<uploaded_file name="notes.md">\nshort note\n</uploaded_file>' in prompt
    assert prompt.count("value") > at_least


def test_pasted_log_keeps_the_question_and_the_errors():
    """The question can be above or below the log."""
    prompt = build(f"Why does this fail?\n{LOG}\nPlease help.", results(docs=3), None, 100)

    assert "Why does this fail?" in prompt
    assert "[ERROR] CheckoutTest.appliesVoucherOnce:42 expected 90 but was 100" in prompt
    assert "Please help." in prompt
    assert "docs-1" in prompt


def test_everything_together():
    """The question and the uploads leave room for the chat and the search results."""
    files = uploaded(("build.log", LOG), ("Jenkinsfile", "stage " * 500))
    context = results(plugins=5, docs=6) + files
    memory = chat(*(f"message-{number} " + "word " * 10 for number in range(40)))

    prompt = build("Why did it fail? " * 100, context, memory, 600)

    for part in ("Why did it fail?", "[ERROR] CheckoutTest", "stage", "message-39", "plugins-1"):
        assert part in prompt


@pytest.mark.parametrize("room", [0, 1, 5])
def test_no_room_at_all(room):
    """A tiny window gives a short prompt and no error."""
    context = results(docs=2) + uploaded(("build.log", LOG))

    build(QUESTION * 50, context, chat("Hi", "Hello! " * 50), room)
