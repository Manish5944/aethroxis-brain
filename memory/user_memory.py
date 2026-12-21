"""
Aethroxis Brain - User Memory

User-approved preferences and settings.
"""

import logging
import json
import os
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

_SECRET_KEY_WORDS = ("password", "passwd", "secret", "token", "api_key", "apikey",
                     "private_key", "access_key", "credit_card", "cvv")
_SECRET_VALUE_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_\-]{10,}|"
    r"AKIA[0-9A-Z]{12,}|xox[baprs]-[A-Za-z0-9\-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
_RANDOMISH_RE = re.compile(r"^[A-Za-z0-9_\-+/=]{32,}$")
# Credential assignments inside free text, e.g. "use password=hunter2" or
# "token: abc123" in a project decision description.
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|private[_-]?key|"
    r"access[_-]?key|client[_-]?secret|auth[_-]?token)\b\s*[:=]\s*\S{3,}"
)


def looks_like_secret(key: str, value: Any) -> bool:
    """True when a preference key/value looks like a credential or key material."""
    k = (key or "").lower()
    if any(word in k for word in _SECRET_KEY_WORDS):
        return True
    if isinstance(value, str):
        if _SECRET_VALUE_RE.search(value):
            return True
        if _SECRET_ASSIGNMENT_RE.search(value):
            return True
        compact = value.strip()
        if _RANDOMISH_RE.match(compact):
            classes = sum([
                any(c.islower() for c in compact),
                any(c.isupper() for c in compact),
                any(c.isdigit() for c in compact),
            ])
            if classes >= 2:
                return True
    return False


class UserMemory:
    """
    Managing user-approved preferences and settings.
    
    Stores:
    - User preferences (language, theme, etc.)
    - User-specific settings
    - Approved shortcuts and configurations
    - Personalization data (non-sensitive only)
    """
    
    def __init__(self, storage_path: str = None):
        if storage_path:
            self.storage_path = Path(storage_path)
        else:
            # User directory, outside of project
            app_data = os.getenv("APPDATA", "./")
            self.storage_path = Path(app_data) / "aethroxis_user.json"
        
        self.preferences: Dict[str, Any] = {}
        self.loaded_at = None
        self._load()
    
    def _load(self) -> None:
        """Load user memory from disk."""
        try:
            if self.storage_path.exists():
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    self.preferences = json.load(f)
                self.loaded_at = __import__("time").time()
                logger.info(f"Loaded user memory from {self.storage_path}")
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Could not load user memory: {e}")
            self.preferences = {}
    
    def save(self) -> None:
        """Save user memory to disk."""
        try:
            # Ensure parent directory exists
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(self.preferences, f, indent=2)
            
            self.loaded_at = __import__("time").time()
            logger.info(f"Saved user memory to {self.storage_path}")
        except IOError as e:
            logger.error(f"Could not save user memory: {e}")
    
    def set_preference(self, key: str, value: Any, save: bool = True) -> None:
        """Set a user preference. Refuses to store secret-looking values."""
        if looks_like_secret(key, value):
            raise ValueError(
                "refusing to store a secret-looking value in user memory; "
                "keep credentials in environment variables / a secrets manager"
            )
        self.preferences[key] = value
        if save:
            self.save()

    def delete_all(self) -> None:
        """User-controlled deletion of all stored preferences."""
        self.preferences = {}
        if self.storage_path.exists():
            try:
                self.storage_path.unlink()
            except OSError as exc:
                logger.warning("could not delete user memory file: %s", exc)
    
    def get_preference(self, key: str, default: Any = None) -> Any:
        """Get a user preference."""
        return self.preferences.get(key, default)
    
    def get_all_preferences(self) -> Dict[str, Any]:
        """Get all user preferences."""
        return dict(self.preferences)
    
    def remove_preference(self, key: str) -> bool:
        """Remove a user preference. Returns True if key existed."""
        if key in self.preferences:
            del self.preferences[key]
            self.save()
            return True
        return False
    
    def has_preference(self, key: str) -> bool:
        """Check if a preference exists."""
        return key in self.preferences
    
    def get_user_profile_summary(self) -> str:
        """Get a summary of user profile for context."""
        summary_parts = []
        
        # Language preference
        lang = self.preferences.get("language", "en")
        summary_parts.append(f"Language preference: {lang}")
        
        # Theme
        theme = self.preferences.get("theme", "default")
        summary_parts.append(f"Theme: {theme}")
        
        # Key custom settings
        for key in ["preferred_model", "auto_retrieve", "response_format"]:
            if key in self.preferences:
                summary_parts.append(f"{key}: {self.preferences[key]}")
        
        return " | ".join(summary_parts) if summary_parts else "No user preferences set."