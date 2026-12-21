# Sample Coding Guide (replace with your own documents)

This is a small sample document so the coding domain is not empty out of the box.
Delete it or add your own files to `knowledge_domains/coding/documents/`.

## Preventing SQL injection

Never build SQL statements by string concatenation. Use parameterized queries
(placeholders) so user input is always treated as data, not as SQL code.

```python
# safe
cur.execute("SELECT * FROM users WHERE email = ?", (email,))
```

## Python style

Keep functions small and focused. Add docstrings to public functions.
Validate all external input at the boundary of the system.
