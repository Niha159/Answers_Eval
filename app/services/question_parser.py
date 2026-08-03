from __future__ import annotations

import re

# Exam sub-questions: 1a, 1b, 2a ... 10b (number + letter required).
QUESTION_HEADER_PATTERN = re.compile(
    r"""
    (?im)
    ^
    \s*
    (?P<header>
        (?:\[\s*)?
        (?:(?:q(?:uestion)?|ques|qn)\s*[-.:]?\s*)?
        0?(?:[1-9]|1[0-9])
        (?:
            \s*[\(\.\-]?\s*[a-zA-Z]\s*[\)\.]?
            | [a-zA-Z]
        )
        (?:\s*[\]\)])?
    )
    (?=\s|[-.:)\]]|$)
    """,
    re.VERBOSE,
)

INLINE_Q_MARKER_PATTERN = re.compile(
    r"\[\s*(?:Q\s*)?0?([1-9]|1[0-9])\s*([a-zA-Z])\s*\]",
    re.IGNORECASE,
)

MARKS_PATTERN = re.compile(
    r"""
    (?ix)
    (?:
        maximum \s+ marks? \s* [:=-]? \s* ([0-9]+(?:\.[0-9]+)?)
        | max \s+ marks? \s* [:=-]? \s* ([0-9]+(?:\.[0-9]+)?)
        | marks? \s* [:=-] \s* ([0-9]+(?:\.[0-9]+)?)
        | \(\s* ([0-9]+(?:\.[0-9]+)?) \s* (?:marks?|m)\s*\)
        | \[\s* ([0-9]+(?:\.[0-9]+)?) \s* (?:marks?|m)\s*\]
        | \b ([0-9]+(?:\.[0-9]+)?) \s* (?:marks?|m)\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

ANSWER_MARKER_PATTERN = re.compile(
    r"(?i)\b(?:model\s+answer|answer\s+key|suggested\s+answer|model\s+key|answer|ans)\b\s*[:\-]?\s*"
)

NAME_PATTERN = re.compile(r"(?i)(?:student\s+name|name)[:\s]+([^\n\r\t]+)")
USN_PATTERN = re.compile(r"(?i)(?:usn|roll\s*(?:no|number)?|reg\s*(?:no|number)?|id)[:\s]+([a-zA-Z0-9_-]+)")
SUBJECT_PATTERN = re.compile(r"(?i)(?:subject|course|paper)[:\s]+([^\n\r\t]+)")

ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
VALID_QNUM_RE = re.compile(r"^[1-9][0-9]?[a-z]$")


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_ocr_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"\s+", " ", line)
    return line.strip(" \t-:|")


def is_roman_numeral(s: str) -> bool:
    if not s:
        return False
    return bool(
        re.fullmatch(
            r"M*(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})",
            s,
            re.IGNORECASE,
        )
    )


def roman_to_int(value: str) -> int | None:
    if not is_roman_numeral(value):
        return None
    total = 0
    prev = 0
    for ch in reversed(value.lower()):
        current = ROMAN_VALUES[ch]
        if current < prev:
            total -= current
        else:
            total += current
            prev = current
    return total


def int_to_roman(value: int) -> str:
    numerals = [
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ]
    result = []
    remaining = value
    for arabic, roman in numerals:
        while remaining >= arabic:
            result.append(roman)
            remaining -= arabic
    return "".join(result)


def normalize_q_num(raw: str | None) -> str | None:
    """Canonical form: 1a, 2b, 10a (no leading zeros; letter required)."""
    if not raw:
        return None

    cleaned = _clean_ocr_line(raw)
    cleaned = re.sub(r"^[\[\(]+|[\]\)]+$", "", cleaned).strip()
    cleaned = re.sub(r"(?i)^(?:q(?:uestion)?|ques|qn|answer|ans)\s*[-.:]?\s*", "", cleaned)
    cleaned = cleaned.strip()

    patterns = [
        r"^0?([1-9]|1[0-9])\s*[\(\.\-]?\s*([a-zA-Z])\s*[\)\.]?$",
        r"^0?([1-9]|1[0-9])([a-zA-Z])$",
    ]

    for pattern in patterns:
        match = re.match(pattern, cleaned.replace(" ", ""), re.IGNORECASE)
        if not match:
            match = re.match(pattern, cleaned, re.IGNORECASE)
        if match:
            num = int(match.group(1))
            letter = match.group(2).lower()
            if 1 <= num <= 20 and len(letter) == 1 and letter.isalpha():
                return f"{num}{letter}"

    return None


def extract_q_num(header: str) -> str | None:
    return normalize_q_num(header)


def question_number_aliases(q_num: str | None) -> set[str]:
    canonical = normalize_q_num(q_num)
    if not canonical:
        return set()

    aliases = {canonical}
    match = re.fullmatch(r"^(\d+)([a-z])$", canonical)
    if not match:
        return aliases

    number = int(match.group(1))
    suffix = match.group(2)
    aliases.update(
        {
            f"{number}{suffix}",
            f"0{number}{suffix}" if number < 10 else f"{number}{suffix}",
            f"q{number}{suffix}",
            f"question{number}{suffix}",
            f"{number}({suffix})",
            f"{number}.{suffix}",
            f"{number} {suffix}",
            f"[q{number}{suffix}]",
        }
    )
    if 0 < number <= 3999:
        aliases.add(f"{int_to_roman(number)}{suffix}")

    return {alias.lower().replace(" ", "") for alias in aliases if alias}


def extract_max_marks(text: str) -> float | None:
    match = MARKS_PATTERN.search(text)
    if not match:
        return None

    value = next((group for group in match.groups() if group), None)
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def clean_marks_text(text: str) -> str:
    cleaned = MARKS_PATTERN.sub("", text)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\[\s*\]", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]*\n+", "\n\n", cleaned)
    return cleaned.strip(" \n\t:-")


def parse_metadata(text: str, default_name: str = "", default_usn: str = "", default_subject: str = "") -> dict[str, str]:
    header_section = text[:800]

    name_match = NAME_PATTERN.search(header_section)
    usn_match = USN_PATTERN.search(header_section)
    subject_match = SUBJECT_PATTERN.search(header_section)

    name = name_match.group(1).strip() if name_match else default_name
    usn = usn_match.group(1).strip() if usn_match else default_usn
    subject = subject_match.group(1).strip() if subject_match else default_subject

    if name:
        for keyword in ["usn", "subject", "roll", "reg", "class", "date"]:
            if keyword in name.lower():
                name = re.split(r"(?i)\b(?:usn|subject|roll|reg|class|date)\b", name)[0].strip()
                break
        name = name.strip(",.- ")

    return {
        "student_name": name or "Unknown Student",
        "usn": usn or "Unknown USN",
        "subject": subject or "Unknown Subject",
    }


def _collect_question_blocks(text: str) -> list[dict]:
    normalized_text = _normalize_whitespace(text)
    matches = list(QUESTION_HEADER_PATTERN.finditer(normalized_text))
    blocks: list[dict] = []

    for index, match in enumerate(matches):
        raw_header = _clean_ocr_line(match.group("header"))
        q_num = extract_q_num(raw_header)
        if not q_num:
            continue

        block_start = match.end()
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized_text)
        block_text = normalized_text[block_start:block_end].strip()
        block_text = re.sub(r"^[\s:;.,\-]+", "", block_text).strip()

        if not block_text:
            continue

        blocks.append(
            {
                "q_num": q_num,
                "aliases": question_number_aliases(q_num),
                "raw_header": raw_header,
                "content": block_text,
                "start": match.start(),
                "end": block_end,
            }
        )

    return blocks


def _collect_inline_marker_blocks(text: str) -> list[dict]:
    normalized_text = _normalize_whitespace(text)
    matches = list(INLINE_Q_MARKER_PATTERN.finditer(normalized_text))
    blocks: list[dict] = []

    for index, match in enumerate(matches):
        q_num = normalize_q_num(f"{match.group(1)}{match.group(2)}")
        if not q_num:
            continue

        block_start = match.end()
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized_text)
        block_text = normalized_text[block_start:block_end].strip()
        block_text = re.sub(r"^[\s:;.,\-]+", "", block_text).strip()
        if not block_text:
            continue

        blocks.append(
            {
                "q_num": q_num,
                "aliases": question_number_aliases(q_num),
                "raw_header": match.group(0),
                "content": block_text,
                "start": match.start(),
                "end": block_end,
            }
        )

    return blocks


def _split_model_block(q_num: str, content: str) -> tuple[str, str]:
    cleaned = clean_marks_text(content)
    if not cleaned:
        return f"Question {q_num}", ""

    marker_match = ANSWER_MARKER_PATTERN.search(cleaned)
    if marker_match:
        question_text = cleaned[: marker_match.start()].strip()
        model_answer = cleaned[marker_match.end() :].strip()
        return question_text or f"Question {q_num}", model_answer

    if "?" in cleaned:
        question_text, model_answer = cleaned.split("?", 1)
        return (question_text.strip() + "?").strip(), model_answer.strip()

    lines = [_clean_ocr_line(line) for line in cleaned.splitlines() if _clean_ocr_line(line)]
    if not lines:
        return f"Question {q_num}", ""

    if len(lines) == 1:
        return f"Question {q_num}", lines[0]

    first_line = lines[0]
    remaining_lines = lines[1:]
    joined_remaining = "\n".join(remaining_lines).strip()

    if joined_remaining and len(first_line) <= 140:
        lower_first = first_line.lower()
        if (
            "?" in first_line
            or lower_first.startswith(
                (
                    "what", "why", "how", "when", "where", "which", "define",
                    "explain", "describe", "write", "list", "state", "mention",
                    "differentiate", "compare", "discuss",
                )
            )
        ):
            return first_line.strip(), joined_remaining

    question_lines: list[str] = []
    answer_start_idx = 0
    for idx, line in enumerate(lines):
        question_lines.append(line)
        answer_start_idx = idx + 1
        if line.endswith("?"):
            break
        if idx >= 1 and len(" ".join(question_lines)) >= 40:
            break

    question_text = " ".join(question_lines).strip() or f"Question {q_num}"
    model_answer = "\n".join(lines[answer_start_idx:]).strip()
    if not model_answer:
        model_answer = "\n".join(lines).strip()
    return question_text, model_answer


def _merge_question_blocks(*sources: list[dict]) -> list[dict]:
    merged: list[dict] = []
    seen: set[str] = set()
    for blocks in sources:
        for block in blocks:
            q_num = block["q_num"]
            if q_num in seen:
                continue
            seen.add(q_num)
            merged.append(block)
    merged.sort(key=lambda block: block["start"])
    return merged


def _split_subquestion_blocks(blocks: list[dict]) -> list[dict]:
    """
    Recursively checks question blocks (e.g. 1a, 2a, 3a...) for embedded subquestions (e.g. b, c...)
    and splits them into separate blocks (1a & 1b, 2a & 2b, etc.)
    """
    result: list[dict] = []
    for block in blocks:
        q_num = block["q_num"]
        match = re.fullmatch(r"^(\d+)([a-z])$", q_num, re.IGNORECASE)
        if not match:
            result.append(block)
            continue

        num = int(match.group(1))
        sub = match.group(2).lower()
        next_sub = chr(ord(sub) + 1)  # 'a' -> 'b', 'b' -> 'c'

        content = block["content"]
        pattern = re.compile(
            rf"""
            (?ix)
            (?:
                \n\s* (?:(?:q(?:uestion)?|ques|qn)?\s*{num}\s*[\(\.]?\s*{next_sub}\s*[\)\.]? | \({next_sub}\) | {next_sub}[\)\.] | \b{next_sub}\b )
                | \s+ (?:(?:q(?:uestion)?|ques|qn)?\s*{num}\s*[\(\.]?\s*{next_sub}\s*[\)\.]? | \({next_sub}\) | {next_sub}[\)\.] )
                | \s+ \b{next_sub}\b \s+ (?=[A-Z][a-z]+)
            )
            \s* [:.-]? \s*
            """,
            re.VERBOSE,
        )

        sub_match = pattern.search(content)
        if sub_match:
            first_part = content[: sub_match.start()].strip()
            second_part = content[sub_match.end() :].strip()
            
            if first_part and second_part:
                first_block = dict(block)
                first_block["content"] = first_part
                result.append(first_block)

                new_q_num = f"{num}{next_sub}"
                new_block = {
                    "q_num": new_q_num,
                    "aliases": question_number_aliases(new_q_num),
                    "raw_header": f"{num}{next_sub}",
                    "content": second_part,
                    "start": block["start"] + sub_match.start(),
                    "end": block["end"],
                }
                result.extend(_split_subquestion_blocks([new_block]))
                continue

        result.append(block)

    return result


def _extract_keywords(text: str) -> list[str]:
    from app.services.text_utils import STOPWORDS
    words = re.findall(r"\b[A-Za-z0-9_\-]{3,}\b", text)
    seen = set()
    keywords = []
    for w in words:
        wl = w.lower()
        if wl not in STOPWORDS and wl not in seen and not wl.isdigit():
            seen.add(wl)
            keywords.append(w)
    return keywords[:10]


def _extract_expected_concepts(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    concepts = []
    for line in lines:
        cleaned = re.sub(r"^[\*\-\•\d+\.]+\s*", "", line).strip()
        if len(cleaned) > 10:
            concepts.append(cleaned)
    if not concepts and text.strip():
        # Fallback to sentence splitting
        sentences = [s.strip() for s in re.split(r"[.!?]\s+", text) if len(s.strip()) > 10]
        concepts = sentences[:5]
    return concepts[:5]


def _determine_difficulty(question_text: str, model_answer: str, max_marks: float | None) -> str:
    m = max_marks or 5.0
    word_count = len(model_answer.split())
    if m >= 10.0 or word_count > 150:
        return "Hard"
    if m >= 5.0 or word_count > 60:
        return "Medium"
    return "Easy"


def _determine_question_type(question_text: str) -> str:
    q_lower = question_text.lower()
    if any(k in q_lower for k in ["calculate", "solve", "compute", "evaluate", "formula", "numerical"]):
        return "Numerical"
    if any(k in q_lower for k in ["differentiate", "compare", "analyze", "why", "contrast"]):
        return "Analytical"
    if any(k in q_lower for k in ["explain", "describe", "discuss", "elaborate", "write short notes"]):
        return "Descriptive"
    return "Conceptual"


def _determine_learning_outcomes(question_text: str, model_answer: str) -> str:
    q_text = question_text.strip()
    if q_text:
        return f"Demonstrate mastery in answering: {q_text[:80]}"
    return "Demonstrate conceptual and technical understanding of the topic."


def parse_model_questions(text: str) -> list[dict]:
    blocks = _merge_question_blocks(
        _collect_question_blocks(text),
        _collect_inline_marker_blocks(text),
    )
    blocks = _split_subquestion_blocks(blocks)
    if not blocks:
        return []

    questions: list[dict] = []
    seen_q_nums: set[str] = set()
    for block in blocks:
        q_num = block["q_num"]
        if q_num in seen_q_nums:
            continue

        max_marks = extract_max_marks(f"{block['raw_header']} {block['content']}")
        question_text, model_answer = _split_model_block(q_num, block["content"])

        if not model_answer.strip():
            continue

        seen_q_nums.add(q_num)
        
        # Sub-question letter extraction if available
        sub_m = re.search(r"([a-zA-Z])$", q_num)
        sub_q = sub_m.group(1).lower() if sub_m else ""
        
        keywords = _extract_keywords(model_answer)
        expected_concepts = _extract_expected_concepts(model_answer)
        difficulty = _determine_difficulty(question_text, model_answer, max_marks)
        q_type = _determine_question_type(question_text)
        learning_outcome = _determine_learning_outcomes(question_text, model_answer)

        questions.append(
            {
                "q_num": q_num,
                "sub_q": sub_q,
                "question_text": question_text.strip() or f"Question {q_num}",
                "model_answer": model_answer.strip(),
                "max_marks": max_marks,
                "keywords": keywords,
                "expected_concepts": expected_concepts,
                "difficulty": difficulty,
                "question_type": q_type,
                "learning_outcomes": learning_outcome,
            }
        )

    questions.sort(
        key=lambda q: (
            int(m.group(1)),
            m.group(2),
        )
        if (m := re.fullmatch(r"^(\d+)([a-z])$", q["q_num"]))
        else (999, q["q_num"])
    )
    return questions


def parse_student_answers(text: str, valid_q_nums: set[str] | None = None) -> dict[str, str]:
    blocks = _merge_question_blocks(
        _collect_question_blocks(text),
        _collect_inline_marker_blocks(text),
    )
    blocks = _split_subquestion_blocks(blocks)
    if not blocks:
        return {}

    valid_alias_map: dict[str, str] = {}
    if valid_q_nums is not None:
        for model_q_num in valid_q_nums:
            canonical = normalize_q_num(model_q_num) or model_q_num
            for alias in question_number_aliases(canonical):
                valid_alias_map[alias.lower().replace(" ", "")] = canonical

    answers: dict[str, str] = {}
    for block in blocks:
        canonical_q_num = block["q_num"]
        if valid_alias_map:
            matched_model_q_num = next(
                (
                    valid_alias_map[alias.lower().replace(" ", "")]
                    for alias in block["aliases"]
                    if alias.lower().replace(" ", "") in valid_alias_map
                ),
                None,
            )
            if not matched_model_q_num:
                continue
            canonical_q_num = matched_model_q_num

        answer_text = block["content"].strip()
        answer_text = re.sub(r"(?i)^\s*(?:answer|ans)\s*[:\-]?\s*", "", answer_text).strip()
        answer_text = re.sub(r"\n{3,}", "\n\n", answer_text)

        if not answer_text:
            continue

        if canonical_q_num not in answers:
            answers[canonical_q_num] = answer_text

    return answers
