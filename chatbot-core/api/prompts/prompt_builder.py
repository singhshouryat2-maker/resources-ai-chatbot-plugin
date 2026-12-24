"""
Constructs the prompt used for querying the LLM, including system-level instructions,
chat history, context retrieved from the knowledge base, and the user's question.
"""
from typing import List, Optional
from langchain.memory import ConversationBufferMemory
from api.prompts.prompt_limit import GRAPH_LABEL, PromptLimit, fit_parts
from api.prompts.prompts import (
    GRAPH_QUERY_INSTRUCTION,
    LOG_ANALYSIS_INSTRUCTION,
    SYSTEM_INSTRUCTION,
)
from utils import LoggerFactory

logger = LoggerFactory.instance().get_logger("api")

def build_prompt(
    user_query: str,
    context: str,
    memory: ConversationBufferMemory,
    log_context: Optional[str] = None,
    limit: Optional[PromptLimit] = None
) -> str:
    """
    Build the full prompt by combining system instructions, chat history, context,
    user question, and optional log data. If the prompt is longer than the limit,
    its parts are shortened.

    Args:
        user_query (str): The raw question from the user.
        context (str): The relevant retrieved chunks to ground the answer.
        memory (ConversationBufferMemory): LangChain memory holding prior chat turns.
        log_context (Optional[str]): Sanitized build log excerpt.
        limit (Optional[PromptLimit]): The most tokens the model can read.

    Returns:
        str: A structured prompt for the language model.
    """
    history = [
        f"{'User' if msg.type == 'human' else 'Jenkins Assistant'}: {msg.content or ''}"
        for msg in memory.chat_memory.messages or []
    ] if memory else []

    # If log context exists, we append it as a specific section
    if log_context:
        system_prompt = LOG_ANALYSIS_INSTRUCTION
        log_section = f"""
            User-Provided Log Data:
            {log_context}
            """
    else:
        # Otherwise, use the standard Friendly Assistant prompt
        system_prompt = SYSTEM_INSTRUCTION
        log_section = ""

    if not log_context and GRAPH_LABEL in context:
        system_prompt += GRAPH_QUERY_INSTRUCTION

    def render(question: str, history: List[str], context: str) -> str:
        chat = "\n".join(history)
        return f"""{system_prompt}
            Chat History:
            {chat}

            Context (Documentation & Knowledge Base):
            {context}
            {log_section}
            User Question:
            {question}

            Answer:
            """

    parts = (user_query.strip(), history, context)
    prompt = render(*parts)
    if limit is None or (size := limit.count_tokens(prompt)) <= limit.max_tokens:
        return prompt

    room = limit.max_tokens - limit.count_tokens(render("", [], ""))
    prompt = render(*fit_parts(limit, room, *parts))
    logger.info("Shortened a prompt of %d tokens to %d, because the model has room for %d",
                size, limit.count_tokens(prompt), limit.max_tokens)
    return prompt
