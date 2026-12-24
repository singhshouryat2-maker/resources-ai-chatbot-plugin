"""
LLM Provider Interface

Defines an abstract class for all callable LLMs.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Optional

from api.prompts.prompt_limit import PromptLimit

# pylint: disable=too-few-public-methods
class LLMProvider(ABC):
    """
    Abstract class for LLM providers. 
    A local model or an external API extend/implement it.
    """

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int) -> str:
        """
        Generate a response given a prompt.
        """

    @abstractmethod
    async def generate_stream(
        self, prompt: str, max_tokens: int
    ) -> AsyncGenerator[str, None]:
        """
        Generate a response incrementally given a prompt.
        """

    def get_prompt_limit(self, answer_tokens: int) -> Optional[PromptLimit]:
        """
        Return the limit for a prompt that leaves room for the answer, or None
        if prompts don't have to be shortened, as for hosted models.
        """
