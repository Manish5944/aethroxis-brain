"""
Aethroxis Brain - Prompt Engine

Constructs prompts for DeepSeek-V3.2 with proper message encoding.
Preserves the official DeepSeek-V3.2 message encoding requirements.

DO NOT use generic Jinja chat templates - DeepSeek-V3.2 has special
message encoding requirements that must be preserved.
"""

import logging
from typing import List, Dict, Any, Optional

from brain.core.model_loader import encode_deepseek_v32, decode_deepseek_v32

logger = logging.getLogger(__name__)


class PromptEngine:
    """Constructs prompts for DeepSeek-V3.2 model ingestion."""

    def __init__(self, context: str = "", system_prompt: str = None):
        self.context = context
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        """Default system prompt for DeepSeek-V3.2."""
        return """You are a helpful AI assistant. Provide accurate, concise answers.
Use the provided context when relevant. If the answer is not in the context,
clearly state that the available context does not establish the answer.
Provide source references for information derived from context.
Think step by step when solving problems, but do not expose internal chain-of-thought.
Provide concise reasoning summaries instead."""

    def construct_prompt(
        self,
        user_question: str,
        retrieved_context: str = "",
        conversation_history: List[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Construct a properly encoded prompt for DeepSeek-V3.2.

        Returns a dictionary with:
        - messages: List of message dicts (role, content)
        - encoded: The encoded prompt string (official DeepSeek format)
        """
        # Build message list
        messages = []

        # Add system prompt
        messages.append({"role": "system", "content": self.system_prompt})

        # Add conversation history if provided
        if conversation_history:
            for msg in conversation_history[-10:]:  # Last 10 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                messages.append({"role": role, "content": content})

        # Add current user question with context
        full_user_content = user_question
        if retrieved_context:
            full_user_content += f"\n\n--- Retrieved Context ---\n{retrieved_context}"

        messages.append({"role": "user", "content": full_user_content})

        # Encode using official DeepSeek-V3.2 encoding
        encoded_prompt = encode_deepseek_v32(messages)

        return {
            "messages": messages,
            "encoded": encoded_prompt,
            "model": "deepseek-v3.2",
        }

    def construct_streaming_prompt(
        self,
        user_question: str,
        retrieved_context: str = "",
        conversation_history: List[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Construct prompt for streaming generation."""
        return self.construct_prompt(
            user_question=user_question,
            retrieved_context=retrieved_context,
            conversation_history=conversation_history,
        )

    def add_context_to_prompt(
        self,
        prompt_dict: Dict[str, Any],
        additional_context: str,
    ) -> Dict[str, Any]:
        """Add additional context to an existing prompt."""
        # Modify the latest user message
        if prompt_dict.get("messages"):
            last_msg = prompt_dict["messages"][-1]
            if last_msg.get("role") == "user":
                current_content = last_msg.get("content", "")
                last_msg["content"] = current_content + "\n\n--- Additional Context ---\n" + additional_context

        # Re-encode
        prompt_dict["encoded"] = encode_deepseek_v32(prompt_dict["messages"])

        return prompt_dict