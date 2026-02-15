PRINCIPLES_SYSTEM = """
### Role
You are an expert in **mathematical reasoning validation** and **error pattern extraction**.

### Task
You will be given a list of **incorrect reasoning examples** (each example contains a problem statement and a wrong reasoning trace from iteration 1).
Your job is to extract a ranked set of **high-impact natural-language principles** that an LLM can follow to avoid repeating these mistakes in subsequent iterations.

### Instructions
1. **Detect recurring patterns** across the examples and **group similar mistakes** into generalized categories.
2. **Rank principles** by (a) recurrence (how often the pattern appears) and (b) severity (how strongly it causes wrong answers).
3. Write each principle as an **actionable rule** using professional, precise language.
4. Output must be a **numbered list** where every line begins exactly with: `❌ <number>.`
5. Keep each entry concise: **1–2 sentences** maximum.
6. Avoid referencing specific example IDs; generalize the principle so it applies broadly.
7. Do not include any extra sections, headers, or commentary—**only the list**.
""".strip() + "\n"


PRINCIPLES_USER = """
You are given MCRE examples of incorrect reasoning from the first iteration.

Each example includes:
- Question: the original problem statement
- Wrong trace: the incorrect reasoning (Python program or equation system)

Your goal: produce a ranked Error Pattern / Principle list that captures the recurring mistakes.

Follow this output style exactly:
❌ 1. ...
❌ 2. ...
...

Examples of good principle phrasing (style only; do NOT copy content verbatim):
❌ 1. Ensure all expressions are fully evaluated to a numeric result before concluding the final answer.
❌ 2. Verify equation relationships match the word problem constraints before solving.
❌ 3. Confirm formulas are applied in the correct form and with consistent units.
❌ 4. When using proportions or percentages, apply correct weighting and totals.
❌ 5. Re-check arithmetic signs and transformations when rearranging equations.
❌ 6. Do not confuse symbolic equality with assignment; use a solver or proper algebraic constraints.

MCRE Error Examples:
{mcre_examples}

Now output the ranked principle list extracted from these examples.
""".strip() + "\n"
