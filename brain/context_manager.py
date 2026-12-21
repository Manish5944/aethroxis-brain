"""
Aethroxis Brain - Context Manager

Manages conversation context, conversation history, and context preservation.
Supports multi-turn conversations with context-aware responses.

Handles:
- Conversation history tracking
- Context window management
- Summarized memory for long conversations
- Multi-turn conversation state
"""

import logging
from typing import List, Dict, Any, Optional, Deque
from collections import deque

logger = logging.getLogger(__name__)


class ConversationContext:
    """Manages conversation context and history."""

    def __init__(self, max_history: int = 50, max_context_tokens: int = 8000):
        self.max_history = max_history
        self.max_context_tokens = max_context_tokens
        self.history: Deque[Dict[str, str]] = deque(maxlen=max_history)
        self.token_count = 0

    def add_message(self, role: str, content: str) -> None:
        """Add a message to conversation history."""
        self.history.append({"role": role, "content": content})
        self.token_count += len(content.split())  # Rough token estimate

    def get_recent_history(self, n: int = 10) -> List[Dict[str, str]]:
        """Get the last n messages from conversation history."""
        return list(self.history)[-n:]

    def get_full_history(self) -> List[Dict[str, str]]:
        """Get complete conversation history."""
        return list(self.history)

    def clear(self) -> None:
        """Clear conversation history."""
        self.history.clear()
        self.token_count = 0

    def get_context_string(self, max_tokens: int = None) -> str:
        """Get conversation context as a string, truncated to token limit."""
        max_tokens = max_tokens or self.max_context_tokens
        context_parts = []
        current_tokens = 0

        # Iterate in reverse (most recent first)
        for msg in reversed(list(self.history)):
            msg_tokens = len(msg.get("content", "").split())
            if current_tokens + msg_tokens > max_tokens:
                break
            context_parts.insert(0, f"{msg['role']}: {msg['content']}")
            current_tokens += msg_tokens

        return "\n".join(context_parts)

    def get_summary(self) -> str:
        """Get a summarized version of long conversations."""
        if len(self.history) <= 10:
            return self.get_context_string()

        # Keep the first and last N messages, summarize the middle
        summary = ""

        # First few messages
        first_part = self.get_context_string(max_tokens=self.max_context_tokens // 3)
        summary += first_part + "\n\n..."

        # Last few messages
        last_part = self.get_context_string(max_tokens=self.max_context_tokens // 3)
        summary += "\n\n" + last_part

        return summary


class ContextManager:
    """High-level context management for the AI Brain."""

    def __init__(self, conversation_context: ConversationContext = None):
        self.conversation_context = conversation_context or ConversationContext()
        self.domain_context: Dict[str, str] = {}  # Currently active domain context
        self.retrieved_context: str = ""

    def set_retrieved_context(self, context: str) -> None:
        """Set the retrieved context for the current query."""
        self.retrieved_context = context

    def get_active_context(self) -> str:
        """Get the active context combining conversation history and retrieved context."""
        conv_context = self.conversation_context.get_context_string()
        return f"{conv_context}\n\n--- Retrieved Knowledge ---\n{self.retrieved_context}"

    def clear_query_context(self) -> None:
        """Clear the retrieved context after a query."""
        self.retrieved_context = ""