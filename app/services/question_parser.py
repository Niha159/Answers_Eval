from __future__ import annotations

import re

# Match question headers flexibly at line starts. Supports:
# 1., 1), 1(a), Q1, Q.1, Question 1, [Q1], (Q1), I., II), etc.
QUESTION_HEADER_PATTERN = re.compile(
    r"""
    (?im)
    ^
    \s*
    (
        (?:\[\s*|\(\s*)?
        (?:
            (?:q(?:uestion)?|ques|qn|qns|que)\s*[-.:]?\s*
        )?
        (?:
            \d{1,3}(?:\s*[\.\-]?\s*[a-zA-Z])?
            (?:\s*\([a-zA-Z0-9]+\))?
            |
            [ivxlcdm]{1,12}(?:\s*\([a-zA-Z0-9]+\))?
            |
            [a-zA-Z](?:\s*\([a-zA-Z0-9]+\))?
        )
        (?:\s*[\]\)])?
        (?:
            \s*[-.):]
            |\s+
        )
    )
    """,
    re.IGNORECASE | re.MULTILINE | re.VERBOSE,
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

NAME_PATTERN = re.compile(r'(?i)(?:student\s+name|name)[:\s]+([^\n\r\t]+)')
USN_PATTERN = re.compile(r'(?i)(?:usn|roll\s*(?:no|number)?|reg\s*(?:no|number)?|id)[:\s]+([a-zA-Z0-9_-]+)')
SUBJECT_PATTERN = re.compile(r'(?i)(?:subject|course|paper)[:\s]+([^\n\r\t]+)')

ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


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


def extract_q_num(header: str) -> str | None:
    raw = _clean_ocr_line(header)
    if not raw:
        return None

    raw = re.sub(r"^[\[\(]+|[\]\)]+$", "", raw).strip()
    raw = re.sub(r"(?i)^(?:q(?:uestion)?|ques|qn|qns|que|answer|ans)\s*[-.:]?\s*", "", raw)
    raw = raw.strip()
    raw = re.sub(r"[\]\[]", "", raw)
    raw = raw.replace(" ", "")
    raw = raw.replace(".", "")
    raw = re.sub(r"(?<=\d)[\)\]]+$", "", raw)
    raw = re.sub(r"[()]+", "", raw)
    raw = raw.strip("-: ")
    raw = raw.lower()

    match = re.match(r"^([a-z0-9]+)$", raw)
    if match:
        return match.group(1)
    return None


def question_number_aliases(q_num: str | None) -> set[str]:
    if not q_num:
        return set()

    q_num = q_num.lower().strip()
    aliases = {q_num}
    condensed = re.sub(r"[^a-z0-9]", "", q_num)
    if condensed:
        aliases.add(condensed)

    numeric_prefix = re.match(r"^(\d+)([a-z]+)?$", condensed)
    roman_prefix = re.match(r"^([ivxlcdm]+)([a-z]+)?$", condensed)

    if numeric_prefix:
        number = int(numeric_prefix.group(1))
        suffix = numeric_prefix.group(2) or ""
        aliases.add(f"{number}{suffix}")
        if 0 < number <= 3999:
            aliases.add(f"{int_to_roman(number)}{suffix}")
    elif roman_prefix:
        roman = roman_prefix.group(1)
        suffix = roman_prefix.group(2) or ""
        number = roman_to_int(roman)
        aliases.add(f"{roman}{suffix}")
        if number is not None:
            aliases.add(f"{number}{suffix}")

    return {alias for alias in aliases if alias}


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
                name = re.split(r'(?i)\b(?:usn|subject|roll|reg|class|date)\b', name)[0].strip()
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
        raw_header = _clean_ocr_line(match.group(1))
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


def _split_model_block(q_num: str, content: str) -> tuple[str, str]:
    cleaned = clean_marks_text(content)
    if not cleaned:
        return f"Question {q_num}", ""

    marker_match = ANSWER_MARKER_PATTERN.search(cleaned)
    if marker_match:
        question_text = cleaned[:marker_match.start()].strip()
        model_answer = cleaned[marker_match.end():].strip()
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

    # Common printed-key format:
    # 1) Explain XYZ
    # XYZ is ...
    if joined_remaining and len(first_line) <= 140:
        lower_first = first_line.lower()
        if (
            "?" in first_line
            or lower_first.startswith(("what", "why", "how", "when", "where", "which", "define", "explain", "describe", "write", "list", "state", "mention", "differentiate", "compare"))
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


def parse_model_questions(text: str) -> list[dict]:
    blocks = _collect_question_blocks(text)
    if not blocks:
        return []

    questions: list[dict] = []
    seen_aliases: set[str] = set()
    for block in blocks:
        aliases = block["aliases"]
        if aliases & seen_aliases:
            continue

        q_num = block["q_num"]
        max_marks = extract_max_marks(f"{block['raw_header']} {block['content']}")
        question_text, model_answer = _split_model_block(q_num, block["content"])

        if not model_answer.strip():
            continue

        seen_aliases.update(aliases)
        questions.append(
            {
                "q_num": q_num,
                "question_text": question_text.strip() or f"Question {q_num}",
                "model_answer": model_answer.strip(),
                "max_marks": max_marks,
            }
        )

    return questions


def parse_student_answers(text: str, valid_q_nums: set[str] | None = None) -> dict[str, str]:
    blocks = _collect_question_blocks(text)
    if not blocks:
        return {}

    valid_alias_map: dict[str, str] = {}
    if valid_q_nums is not None:
        for model_q_num in valid_q_nums:
            for alias in question_number_aliases(model_q_num):
                valid_alias_map[alias] = model_q_num

    answers: dict[str, str] = {}
    for block in blocks:
        canonical_q_num = block["q_num"]
        if valid_alias_map:
            matched_model_q_num = next(
                (valid_alias_map[alias] for alias in block["aliases"] if alias in valid_alias_map),
                None,
            )
            if not matched_model_q_num:
                continue
            canonical_q_num = matched_model_q_num

        answer_text = block["content"].strip()
        answer_text = re.sub(r'(?i)^\s*(?:answer|ans)\s*[:\-]?\s*', "", answer_text).strip()
        answer_text = re.sub(r"\n{3,}", "\n\n", answer_text)

        if not answer_text:
            continue

        if canonical_q_num not in answers:
            answers[canonical_q_num] = answer_text

    return answers
