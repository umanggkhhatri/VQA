"""
Answer normalization and text processing utilities for AMGoT-VQA.

Ports and extends the normalization and soft matching methods from the reference
notebook and implements standard VQA / MATH answer processing.
"""

from __future__ import annotations

import re
import string
from typing import List, Optional


_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hell": "he'll",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "id": "i'd",
    "ill": "i'll",
    "im": "i'm",
    "ive": "i've",
    "isnt": "isn't",
    "itd": "it'd",
    "itll": "it'll",
    "its": "it's",
    "shant": "shan't",
    "shed": "she'd",
    "shell": "she'll",
    "shes": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "thatd": "that'd",
    "thats": "that's",
    "thered": "there'd",
    "theres": "there's",
    "theyd": "they'd",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "wasnt": "wasn't",
    "wed": "we'd",
    "wedve": "we'd've",
    "well": "we'll",
    "were": "we're",
    "weve": "we've",
    "werent": "weren't",
    "whatd": "what'd",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyd": "why'd",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "yall": "y'all",
    "youd": "you'd",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}

_MANUAL_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_ARTICLES = {"a", "an", "the"}


def normalize_answer(s: str) -> str:
    """
    Standard VQA answer normalization.
    Performs lowercasing, punctuation stripping, article removal,
    and digit normalization following official VQA evaluation standards.
    """
    if s is None:
        return ""
    text = str(s).strip().lower()

    # Replace newlines and tabs with spaces
    text = text.replace("\n", " ").replace("\t", " ")

    # Expand digits from word form if standalone
    words = text.split()
    new_words = []
    for w in words:
        clean_w = w.strip(string.punctuation)
        if clean_w in _NUMBER_WORDS:
            new_words.append(_NUMBER_WORDS[clean_w])
        elif clean_w in _ARTICLES:
            continue
        else:
            new_words.append(w)
    text = " ".join(new_words)

    # Normalize punctuation: replace hyphens with spaces, remove other punctuation
    text = text.replace("-", " ")
    for p in string.punctuation:
        if p not in {".", "/"}:
            text = text.replace(p, "")
        else:
            # If not surrounded by digits, remove period
            text = re.sub(r"(?<!\d)\.(?!\d)", "", text)

    # Remove extra spaces
    text = " ".join(text.split()).strip()
    return text


def soft_match(pred: str, gt: str) -> bool:
    """
    Ported and extended from reference notebook Cell 15.
    Checks exact match, containment, or normalized equivalence.
    """
    p = normalize_answer(pred)
    g = normalize_answer(gt)
    if not p or not g:
        return False
    if p == g:
        return True
    if g in p or p in g:
        return True
    return False


def normalize_choice(pred: str, choices: Optional[List[str]] = None) -> str:
    """
    Normalizes a multiple-choice response to choice text or index.
    Recognizes patterns such as 'A', '(A)', 'Choice A: ...', 'option 1', etc.
    """
    if pred is None:
        return ""
    raw = str(pred).strip()

    # Look for explicit choice markers: "choice B", "option (B)", "the answer is (C)", "(B)", "^B$"
    letter_or_digit = ""
    # 1. Parenthesized marker like "(C)" or "(c)" anywhere
    m_paren = re.search(r"\(([A-Za-z0-9])\)", raw)
    if m_paren:
        letter_or_digit = m_paren.group(1).upper()
    else:
        # 2. Choice/option/answer prefix
        m_pref = re.search(
            r"(?:choice|option|answer\s+is)\s*[:\-]?\s*\(?([A-Za-z0-9])\)?",
            raw,
            re.IGNORECASE,
        )
        if m_pref:
            letter_or_digit = m_pref.group(1).upper()
        else:
            # 3. Standalone letter or digit
            m_stand = re.search(r"^\(?([A-Za-z0-9])\)?[\.:\s]*$", raw)
            if m_stand:
                letter_or_digit = m_stand.group(1).upper()

    if choices:
        # First check if raw string matches any choice directly or normalized
        norm_raw = normalize_answer(raw)
        for choice in choices:
            if normalize_answer(choice) == norm_raw:
                return choice

        if letter_or_digit:
            if len(letter_or_digit) == 1 and "A" <= letter_or_digit <= "Z":
                idx = ord(letter_or_digit) - ord("A")
                if 0 <= idx < len(choices):
                    return choices[idx]
            elif letter_or_digit.isdigit():
                idx = int(letter_or_digit)
                if 0 <= idx < len(choices):
                    return choices[idx]
                if 1 <= idx <= len(choices):
                    return choices[idx - 1]

        # Soft match against choices
        for choice in choices:
            if soft_match(raw, choice):
                return choice

    # If no choices provided but an explicit choice letter was found, return the letter
    if letter_or_digit and len(letter_or_digit) == 1 and "A" <= letter_or_digit <= "Z":
        return letter_or_digit

    return normalize_answer(raw)


def _extract_boxed_content(text: str) -> str:
    """Extracts content inside \\boxed{...} with support for nested braces."""
    idx = text.find("\\boxed{")
    if idx == -1:
        return text

    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1

    if depth == 0:
        boxed_inner = text[start : i - 1]
        return boxed_inner.strip()
    return text


def normalize_math(s: str) -> str:
    """
    Normalizes mathematical solutions and expressions (strips LaTeX wrappers,
    equations markers, and spaces).
    """
    if s is None:
        return ""
    text = str(s).strip()

    # Strip dollar signs
    text = text.replace("$", "").strip()

    # Extract \\boxed{...} handling nested braces
    text = _extract_boxed_content(text)

    # Strip \\text{...}
    text = re.sub(r"\\text\{([^}]+)\}", r"\1", text)

    # Standardize common LaTeX math constructs
    text = text.replace("\\left(", "(").replace("\\right)", ")")
    text = text.replace("\\left[", "[").replace("\\right]", "]")
    text = text.replace("\\times", "*").replace("\\cdot", "*")
    text = text.replace("\\div", "/")

    # Normalize fractions: \\frac{a}{b} -> (a)/(b)
    # Handle repeated nested fractions
    while "\\frac" in text:
        frac_match = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", text)
        if not frac_match:
            break
        text = text[:frac_match.start()] + f"({frac_match.group(1)})/({frac_match.group(2)})" + text[frac_match.end():]

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_math_answer(response: str) -> str:
    """
    Extracts the final mathematical answer from a free-form LLM response.

    Strategy (in priority order):
      1. Extract from \\boxed{...} if present (standard MATH benchmark format).
      2. Look for explicit "the answer is <X>" or "= <X>" patterns near the end.
      3. Fallback: extract the last number (integer, decimal, or fraction) in the
         response, since MATH answers are numeric and LLMs state the final answer last.
      4. If nothing found, return the last non-empty line stripped and normalized.
    """
    if not response or not response.strip():
        return "unknown"

    text = response.strip()

    # 1. \\boxed{...}
    boxed = _extract_boxed_content(text)
    if boxed != text:
        # _extract_boxed_content returns the original text when no \boxed found
        return normalize_math(boxed)

    # 2. "the answer is ..." or "answer: ..." patterns (case-insensitive, near end)
    answer_pattern = re.search(
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*[\\$]*(.+?)[\.$\s]*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if answer_pattern:
        candidate = answer_pattern.group(1).strip().strip(".$\\ ")
        # Check if the candidate contains a boxed expression
        inner_boxed = _extract_boxed_content(candidate)
        if inner_boxed != candidate:
            return normalize_math(inner_boxed)
        # Clean and return if it looks like a value (not another sentence)
        if len(candidate) < 60:
            return normalize_math(candidate)

    # 3. Last number in the response (integer, decimal, negative, or fraction)
    # Match patterns like: 42, 3.14, -7, 2/3, 1/2, 9*pi
    num_matches = re.findall(
        r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?",
        text,
    )
    if num_matches:
        return normalize_math(num_matches[-1].strip())

    # 4. Last non-empty line as fallback
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return normalize_math(lines[-1])

    return "unknown"

