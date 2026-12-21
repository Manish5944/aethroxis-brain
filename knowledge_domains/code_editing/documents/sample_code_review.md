# Sample Code Review & Editing Rules (replace with your own documents)

This is a small sample document for the code_editing domain.

## Pull request checklist

1. Every pull request must include or update tests.
2. Keep diffs small and focused on one logical change.
3. Do not rename public functions without updating all call sites.
4. Prefer clear names over comments that explain confusing code.

## Refactoring rules

- Refactor in small steps and run the tests after each step.
- When changing behaviour, add a failing test first, then make it pass.

## कोड समीक्षा नियम (Hindi)

- हर pull request में टेस्ट ज़रूरी है।
- कोड समीक्षा के बाद ही merge करें।
- छोटे और स्पष्ट बदलाव (diff) रखें।
