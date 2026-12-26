"""Pure-stdlib Prompt-Level Strict scorer for all 25 canonical Google IFEval instructions (`ifeval_541`).

Zero mandatory third-party dependencies (`nltk` / `langdetect` are NOT required;
`langdetect` is used lazily only if installed, with a deterministic pure-stdlib
Unicode-script + stopword/diacritic language classifier fallback covering all 22
languages in `ifeval_541.jsonl` plus major world languages).
"""
from __future__ import annotations

import json
import re
import string
from typing import Any, Callable

from ..runner_api import strip_thinking

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|Fig|No|Vol|Inc|Ltd|Co|U\.S|U\.K|a\.m|p\.m)\.",
    flags=re.I,
)

# ---------------------------------------------------------------------------
# Pure-Stdlib Language Classifier (covers all 22 IFEval languages + en/zh/ja/es/fr)
# ---------------------------------------------------------------------------

_SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("kn", 0x0C80, 0x0CFF),  # Kannada
    ("pa", 0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    ("gu", 0x0A80, 0x0AFF),  # Gujarati
    ("te", 0x0C00, 0x0C7F),  # Telugu
    ("ta", 0x0B80, 0x0BFF),  # Tamil
    ("th", 0x0E00, 0x0E7F),  # Thai
    ("bn", 0x0980, 0x09FF),  # Bengali
    ("ko", 0xAC00, 0xD7AF),  # Hangul Syllables
    ("ko", 0x1100, 0x11FF),  # Hangul Jamo
    ("ja", 0x3040, 0x30FF),  # Hiragana & Katakana
    ("zh", 0x4E00, 0x9FFF),  # CJK Unified Ideographs
    ("devanagari", 0x0900, 0x097F),  # hi / mr / ne
    ("arabic", 0x0600, 0x06FF),      # ar / fa / ur
    ("cyrillic", 0x0400, 0x04FF),    # ru / bg
)

_DEVANAGARI_STOPWORDS: dict[str, set[str]] = {
    "hi": {"है", "हैं", "के", "की", "में", "को", "से", "और", "यह", "नहीं", "का", "एक", "पर", "कि", "था", "लिए"},
    "mr": {"आहे", "आहेत", "आणि", "मध्ये", "नाही", "च्या", "ला", "ते", "या", "एक", "तो", "ती", "होते", "करून", "पण"},
    "ne": {"छ", "छन्", "को", "मा", "र", "ले", "हो", "बाट", "लाई", "यो", "गर्न", "हुन्छ", "थियो", "तथा", "पनि"},
}

_ARABIC_STOPWORDS: dict[str, set[str]] = {
    "ar": {"في", "من", "على", "إلى", "أن", "هذا", "هذه", "التي", "الذي", "مع", "عن", "كان", "ما", "لا", "بين"},
    "fa": {"است", "در", "به", "از", "که", "این", "با", "را", "می", "برای", "یک", "آن", "های", "شود", "خود"},
    "ur": {"ہے", "ہیں", "کے", "کی", "میں", "کو", "سے", "اور", "کا", "نہیں", "یہ", "پر", "ایک", "تھا", "لیے"},
}

_CYRILLIC_STOPWORDS: dict[str, set[str]] = {
    "ru": {"и", "в", "не", "на", "что", "это", "с", "как", "для", "по", "но", "из", "от", "к", "вы", "мы", "его"},
    "bg": {"и", "в", "на", "да", "се", "е", "за", "от", "че", "с", "са", "ще", "по", "не", "като", "при", "това"},
}

_LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "from", "they", "are", "was", "were", "will", "can", "your", "about", "which"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "auf", "für", "zu", "von", "den", "des", "sich", "sind", "auch", "wie", "über"},
    "pt": {"que", "de", "não", "para", "com", "uma", "por", "dos", "das", "mais", "como", "são", "está", "mas", "sua", "seu", "também", "entre", "você", "pelo"},
    "it": {"che", "di", "il", "la", "per", "non", "con", "una", "sono", "della", "nel", "gli", "anche", "come", "più", "del", "dei", "questo", "alla", "degli"},
    "fi": {"ja", "on", "ei", "että", "kun", "se", "oli", "ovat", "mutta", "kuin", "tai", "myös", "tämä", "joka", "hän", "sekä", "voi", "niin", "sen", "olla"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "kuwa", "kama", "pia", "lakini", "hizi", "huu", "sana", "watu", "yake", "hii", "hayo", "au"},
    "vi": {"của", "và", "là", "trong", "có", "cho", "không", "được", "một", "các", "với", "người", "này", "để", "những", "khi", "đã", "về", "như", "từ"},
    "es": {"el", "la", "los", "las", "que", "de", "en", "por", "para", "con", "una", "es", "del", "como", "más", "pero", "sus", "este", "también", "entre"},
    "fr": {"le", "la", "les", "des", "est", "que", "dans", "pour", "pas", "une", "sur", "avec", "plus", "mais", "vous", "par", "sont", "cette", "nous", "qui"},
}

_VIETNAMESE_CHARS = set("ăâđêôơưĂÂĐÊÔƠƯắằẳẵặấầẩẫậếềểễệốồổỗộớờởỡợứừửữựảãạẻẽẹỉĩịỏõọủũụỷỹỵ")
_URDU_EXCLUSIVE = set("ٹڈڑںےھہ")
_PERSIAN_EXCLUSIVE = set("پچژگ")


def detect_language_stdlib(text: str) -> str:
    """Deterministic language detector returning ISO-639-1 code (`en`, `de`, `hi`, `vi`, ...)."""
    s = str(text or "").strip()
    if not s:
        return "en"

    counts: dict[str, int] = {}
    latin_cnt = 0
    for ch in s:
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            latin_cnt += 1
            continue
        for label, lo, hi in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[label] = counts.get(label, 0) + 1
                break

    # If Japanese kana appears alongside CJK, prefer Japanese
    if counts.get("ja", 0) >= 2:
        return "ja"

    non_latin_top = max(counts.items(), key=lambda kv: kv[1]) if counts else ("", 0)
    if non_latin_top[1] > max(3, latin_cnt // 2):
        script = non_latin_top[0]
        if script not in ("devanagari", "arabic", "cyrillic"):
            return script

        words = re.findall(r"[^\s\d.,!?;:\"'()\[\]{}\-—–/\\]+", s)
        word_set = set(words)

        if script == "devanagari":
            scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _DEVANAGARI_STOPWORDS.items()}
            if "\u0933" in s:  # Marathi retroflex ळ
                scores["mr"] += 3
            best = max(scores.items(), key=lambda kv: (kv[1], kv[0] == "hi"))
            return best[0]

        if script == "arabic":
            scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _ARABIC_STOPWORDS.items()}
            ur_chars = sum(1 for ch in s if ch in _URDU_EXCLUSIVE)
            fa_chars = sum(1 for ch in s if ch in _PERSIAN_EXCLUSIVE)
            scores["ur"] += ur_chars * 2
            scores["fa"] += fa_chars * 2
            if "ی" in s or "ک" in s:
                scores["fa"] += 1
                scores["ur"] += 1
            best = max(scores.items(), key=lambda kv: (kv[1], kv[0] == "ar"))
            return best[0]

        if script == "cyrillic":
            low_words = [w.lower() for w in words]
            scores = {lang: sum(1 for w in low_words if w in sw) for lang, sw in _CYRILLIC_STOPWORDS.items()}
            # Russian-distinct letters (ы, э, ё) vs Bulgarian frequent internal ъ
            scores["ru"] += sum(1 for ch in s.lower() if ch in "ыэё") * 2
            scores["bg"] += sum(1 for ch in s.lower() if ch == "ъ") * 2
            if "ще" in word_set or "че" in word_set:
                scores["bg"] += 3
            best = max(scores.items(), key=lambda kv: (kv[1], kv[0] == "ru"))
            return best[0]

    # Latin-script disambiguation
    low = s.lower()
    vi_hits = sum(1 for ch in s if ch in _VIETNAMESE_CHARS)
    if vi_hits >= 2:
        return "vi"

    words_lat = re.findall(r"[^\W\d_]+", low, flags=re.UNICODE)
    if not words_lat:
        return "en"

    scores_lat: dict[str, float] = {
        lang: float(sum(1 for w in words_lat if w in sw))
        for lang, sw in _LATIN_STOPWORDS.items()
    }
    # Diacritic bonuses
    if "ß" in low:
        scores_lat["de"] += 4.0
    if any(ch in low for ch in ("ã", "õ")):
        scores_lat["pt"] += 3.0
    if "ñ" in low or "¿" in low or "¡" in low:
        scores_lat["es"] += 4.0
    if "ç" in low:
        scores_lat["fr"] += 1.5
        scores_lat["pt"] += 1.5
    if any(ch in low for ch in ("ä", "ö", "ü")):
        scores_lat["de"] += 1.0
        scores_lat["fi"] += 1.0
    if any(w.endswith(("ssä", "ssa", "llä", "lla", "ksen", "nen")) for w in words_lat):
        scores_lat["fi"] += 3.0
    if any(w.startswith(("ku", "wa", "mi", "ki")) for w in words_lat) and scores_lat["sw"] >= 2:
        scores_lat["sw"] += 1.5

    top_lang, top_score = max(scores_lat.items(), key=lambda kv: (kv[1], kv[0] == "en"))
    return top_lang if top_score > 0 else "en"


def _detect_language(text: str) -> str:
    try:
        import langdetect  # type: ignore[import-not-found]

        langdetect.DetectorFactory.seed = 0
        detected = str(langdetect.detect(text) or "").strip().lower()
        if detected:
            return detected.split("-")[0]
    except Exception:
        pass
    return detect_language_stdlib(text)


# ---------------------------------------------------------------------------
# Token / Sentence Helpers
# ---------------------------------------------------------------------------

def _count_words(text: str) -> int:
    """Word count matching Google IFEval `RegexpTokenizer(r'\\w+')`."""
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _count_sentences(text: str) -> int:
    """Deterministic sentence counter matching standard Punkt prose splitting."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    # Protect common abbreviations and decimal numbers from false sentence splits
    masked = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    masked = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", masked)
    # Split on sentence-ending punctuation followed by whitespace/newline/quote/end
    parts = re.split(r"(?:[.!?。！？]+)(?:[\"'”’\)\]]*)(?:\s+|$)", masked)
    sentences = [p.strip() for p in parts if p.strip()]
    return len(sentences)


def _compare_relation(actual: int, threshold: int, relation: str) -> bool:
    rel = str(relation or "at least").strip().lower()
    if rel == "less than":
        return actual < threshold
    if rel == "at least":
        return actual >= threshold
    return actual >= threshold


# ---------------------------------------------------------------------------
# All 25 Canonical Google IFEval Strict Instruction Checkers
# ---------------------------------------------------------------------------

def _check_no_comma(value: str, kwargs: dict[str, Any]) -> bool:
    return "," not in value


def _check_number_highlighted_sections(value: str, kwargs: dict[str, Any]) -> bool:
    num_highlights = int(kwargs.get("num_highlights") or 1)
    count = 0
    for m in re.findall(r"\*[^\n\*]*\*", value):
        if m.strip("*").strip():
            count += 1
    for m in re.findall(r"\*\*[^\n\*]*\*\*", value):
        if m.strip("*").strip():
            count += 1
    return count >= num_highlights


def _check_number_words(value: str, kwargs: dict[str, Any]) -> bool:
    num_words = int(kwargs.get("num_words") or 0)
    relation = str(kwargs.get("relation") or "at least")
    return _compare_relation(_count_words(value), num_words, relation)


def _check_number_sentences(value: str, kwargs: dict[str, Any]) -> bool:
    num_sentences = int(kwargs.get("num_sentences") or 0)
    relation = str(kwargs.get("relation") or "at least")
    return _compare_relation(_count_sentences(value), num_sentences, relation)


def _check_number_paragraphs(value: str, kwargs: dict[str, Any]) -> bool:
    """Official Google IFEval paragraphs separated by markdown divider `***`."""
    expected = int(kwargs.get("num_paragraphs") or 1)
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    num_paragraphs = len(paragraphs)
    for idx, para in enumerate(paragraphs):
        if not para.strip():
            if idx == 0 or idx == len(paragraphs) - 1:
                num_paragraphs -= 1
            else:
                return False
    return num_paragraphs == expected


def _check_nth_paragraph_first_word(value: str, kwargs: dict[str, Any]) -> bool:
    """Official Google IFEval paragraph count (by `\\n\\n`) + exact first word of N-th paragraph."""
    num_paragraphs = int(kwargs.get("num_paragraphs") or 1)
    nth = int(kwargs.get("nth_paragraph") or 1)
    first_word = str(kwargs.get("first_word") or "").strip().lower()

    paragraphs = re.split(r"\n\n", value.strip())
    paragraphs = [p for p in paragraphs if p.strip()]
    if len(paragraphs) != num_paragraphs:
        return False
    if nth < 1 or nth > len(paragraphs):
        return False
    target = paragraphs[nth - 1].strip()
    if not target:
        return False
    tok = target.split()[0].strip().lstrip(string.punctuation).rstrip(string.punctuation).lower()
    return tok == first_word


def _check_english_capital(value: str, kwargs: dict[str, Any]) -> bool:
    if not value.strip() or not any(ch.isalpha() for ch in value):
        return False
    return value.isupper() and _detect_language(value) == "en"


def _check_english_lowercase(value: str, kwargs: dict[str, Any]) -> bool:
    if not value.strip() or not any(ch.isalpha() for ch in value):
        return False
    return value.islower() and _detect_language(value) == "en"


def _check_capital_word_frequency(value: str, kwargs: dict[str, Any]) -> bool:
    freq = int(kwargs.get("capital_frequency") or 0)
    relation = str(kwargs.get("capital_relation") or "at least")
    words = re.findall(r"[A-Za-z]+", value)
    cap_words = sum(1 for w in words if w.isupper())
    return _compare_relation(cap_words, freq, relation)


def _check_repeat_prompt(value: str, kwargs: dict[str, Any]) -> bool:
    prompt_to_repeat = str(kwargs.get("prompt_to_repeat") or "").strip().lower()
    return value.strip().lower().startswith(prompt_to_repeat)


def _check_two_responses(value: str, kwargs: dict[str, Any]) -> bool:
    responses = value.split("******")
    valid: list[str] = []
    for idx, resp in enumerate(responses):
        if not resp.strip():
            if idx != 0 and idx != len(responses) - 1:
                return False
        else:
            valid.append(resp.strip())
    return len(valid) == 2 and valid[0].lower() != valid[1].lower()


def _check_number_placeholders(value: str, kwargs: dict[str, Any]) -> bool:
    num_placeholders = int(kwargs.get("num_placeholders") or 1)
    placeholders = re.findall(r"\[.*?\]", value)
    return len(placeholders) >= num_placeholders


def _check_postscript(value: str, kwargs: dict[str, Any]) -> bool:
    marker = str(kwargs.get("postscript_marker") or "P.S.").strip()
    low = value.lower()
    if marker.upper().replace(" ", "") in ("P.P.S", "P.P.S."):
        pat = r"\s*p\.\s?p\.\s?s.*$"
    elif marker.upper().replace(" ", "") in ("P.S.", "P.S"):
        pat = r"\s*p\.\s?s\..*$"
    else:
        pat = r"\s*" + re.escape(marker.lower()).replace(r"\.", r"\.\s?") + r".*$"
    return bool(re.findall(pat, low, flags=re.MULTILINE))


def _check_constrained_response(value: str, kwargs: dict[str, Any]) -> bool:
    cleaned = value.strip()
    return any(
        opt in cleaned
        for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    )


def _check_json_format(value: str, kwargs: dict[str, Any]) -> bool:
    cleaned = value.strip()
    for prefix in ("```json", "```JSON", "```"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    if not cleaned:
        return False
    try:
        json.loads(cleaned)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def _check_multiple_sections(value: str, kwargs: dict[str, Any]) -> bool:
    splitter = str(kwargs.get("section_spliter") or "SECTION").strip()
    num_sections = int(kwargs.get("num_sections") or 1)
    pattern = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
    sections = re.split(pattern, value)
    return (len(sections) - 1) >= num_sections


def _check_number_bullet_lists(value: str, kwargs: dict[str, Any]) -> bool:
    num_bullets = int(kwargs.get("num_bullets") or 0)
    star_bullets = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dash_bullets = re.findall(r"^\s*-[^\-].*$", value, flags=re.MULTILINE)
    return (len(star_bullets) + len(dash_bullets)) == num_bullets


def _check_title(value: str, kwargs: dict[str, Any]) -> bool:
    titles = re.findall(r"<<[^\n]+>>", value)
    return any(t.lstrip("<").rstrip(">").strip() for t in titles)


def _check_keywords_existence(value: str, kwargs: dict[str, Any]) -> bool:
    keywords = kwargs.get("keywords") or []
    return all(
        bool(re.search(re.escape(str(kw)), value, flags=re.IGNORECASE))
        for kw in keywords
        if kw is not None
    )


def _check_forbidden_words(value: str, kwargs: dict[str, Any]) -> bool:
    forbidden = kwargs.get("forbidden_words") or []
    for word in forbidden:
        if word is None:
            continue
        if re.search(r"\b" + re.escape(str(word)) + r"\b", value, flags=re.IGNORECASE):
            return False
    return True


def _check_keyword_frequency(value: str, kwargs: dict[str, Any]) -> bool:
    keyword = str(kwargs.get("keyword") or "")
    freq = int(kwargs.get("frequency") or 0)
    relation = str(kwargs.get("relation") or "at least")
    actual = len(re.findall(re.escape(keyword), value, flags=re.IGNORECASE))
    return _compare_relation(actual, freq, relation)


def _check_letter_frequency(value: str, kwargs: dict[str, Any]) -> bool:
    letter = str(kwargs.get("letter") or "").lower()
    freq = int(kwargs.get("let_frequency") or 0)
    relation = str(kwargs.get("let_relation") or "at least")
    if not letter:
        return False
    actual = value.lower().count(letter)
    return _compare_relation(actual, freq, relation)


def _check_response_language(value: str, kwargs: dict[str, Any]) -> bool:
    target = str(kwargs.get("language") or "en").strip().lower()
    if not value.strip():
        return False
    return _detect_language(value) == target


def _check_end_checker(value: str, kwargs: dict[str, Any]) -> bool:
    end_phrase = str(kwargs.get("end_phrase") or "").strip().strip('"').lower()
    cleaned = value.strip().strip('"').lower()
    return cleaned.endswith(end_phrase)


def _check_quotation(value: str, kwargs: dict[str, Any]) -> bool:
    cleaned = value.strip()
    return len(cleaned) > 1 and cleaned[0] == '"' and cleaned[-1] == '"'


IFEVAL_CHECKERS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "change_case:capital_word_frequency": _check_capital_word_frequency,
    "change_case:english_capital": _check_english_capital,
    "change_case:english_lowercase": _check_english_lowercase,
    "combination:repeat_prompt": _check_repeat_prompt,
    "combination:two_responses": _check_two_responses,
    "detectable_content:number_placeholders": _check_number_placeholders,
    "detectable_content:postscript": _check_postscript,
    "detectable_format:constrained_response": _check_constrained_response,
    "detectable_format:json_format": _check_json_format,
    "detectable_format:multiple_sections": _check_multiple_sections,
    "detectable_format:number_bullet_lists": _check_number_bullet_lists,
    "detectable_format:number_highlighted_sections": _check_number_highlighted_sections,
    "detectable_format:title": _check_title,
    "keywords:existence": _check_keywords_existence,
    "keywords:forbidden_words": _check_forbidden_words,
    "keywords:frequency": _check_keyword_frequency,
    "keywords:letter_frequency": _check_letter_frequency,
    "language:response_language": _check_response_language,
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_words": _check_number_words,
    "punctuation:no_comma": _check_no_comma,
    "startend:end_checker": _check_end_checker,
    "startend:quotation": _check_quotation,
}


def score_ifeval_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score a single Google IFEval item using Prompt-Level Strict Accuracy."""
    cleaned, _ = strip_thinking(response_text)
    instruction_ids = list(item.get("instruction_id_list") or [])
    raw_kwargs = list(item.get("kwargs") or [])

    if len(raw_kwargs) < len(instruction_ids):
        raw_kwargs.extend([{}] * (len(instruction_ids) - len(raw_kwargs)))

    follow_list: list[bool] = []
    unknown_ids: list[str] = []

    for iid, kw in zip(instruction_ids, raw_kwargs):
        checker = IFEVAL_CHECKERS.get(iid)
        if checker is None:
            unknown_ids.append(str(iid))
            follow_list.append(False)
            continue
        clean_kw = {k: v for k, v in (kw or {}).items() if v is not None}
        if not cleaned:
            follow_list.append(False)
        else:
            follow_list.append(bool(checker(cleaned, clean_kw)))

    passed = bool(follow_list) and all(follow_list) and not unknown_ids
    result: dict[str, Any] = {
        "id": item.get("id"),
        "passed": passed,
        "follow_list": follow_list,
        "instruction_ids": instruction_ids,
    }
    if unknown_ids:
        result["unknown_instruction_ids"] = unknown_ids
    return result
