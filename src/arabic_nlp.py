"""Arabic-first & Bilingual NLP normalization, tokenization, and entity extraction.

Addresses the exact failure modes of standard English-centric RAG pipelines on
Arabic and code-switched regulatory text:
  1. Arabic-Indic & Extended Arabic-Indic numerals (٠-٩, ۰-۹ -> 0-9)
  2. Diacritics (tashkeel), tatweel elongation, and zero-width characters
  3. Orthographic variance (أ/إ/آ -> ا, ى -> ي, ة -> ه, ؤ -> و, ئ -> ي)
  4. Attached Arabic proclitics (ال, وال, بال, كال, فال, لل, و, ب, ل, ف)
  5. Cross-script regulatory identifiers (PDPL, GDPR, HIPAA, SDAIA, Art. XX / المادة XX)
"""

import re
import unicodedata
from typing import Dict, List, Literal, Set

ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Arabic diacritics (tashkeel) + tatweel + bidi/zero-width control characters
TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u200B-\u200F\uFEFF]")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*")

ARABIC_STOPWORDS: Set[str] = {
    "في", "من", "على", "الى", "عن", "مع", "هل", "ما", "هي", "هو", "هذا", "هذه",
    "التي", "الذي", "التى", "ان", "او", "و", "ب", "ل", "ف", "قد", "كان", "كما",
    "لا", "لم", "لن", "عند", "بين", "كل", "بعد", "قبل", "حول", "وفق", "حسب",
    "كم", "متى", "كيف", "ماذا", "التي", "ذات", "ذلك", "تلك", "اى", "اي", "بموجب",
}

ENGLISH_STOPWORDS: Set[str] = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in",
    "for", "on", "with", "by", "at", "as", "be", "from", "that", "this", "it",
    "what", "which", "who", "when", "how", "does", "do", "must", "can", "under",
    "about", "into", "if", "any", "its", "their", "they", "have", "has", "not",
}

# Preserve Arabic stems that begin with prefix letters naturally
PROTECTED_ARABIC_TOKENS: Set[str] = {
    "بيان", "بيانات", "بلاغات", "بلاغ", "بنود", "فحص", "فئه", "فئات", "فورا",
    "لوائح", "لائحه", "وكاله", "وسائل", "وقت", "وزاره", "وصول", "وطنيه", "اليه",
    "ماده", "مواد", "ماليه", "مدد", "مده", "مبادئ", "مبدأ", "ملايين", "مليون",
}

ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "ولل", "ال", "لل")
SINGLE_CHAR_PREFIXES = ("و", "ب", "ل", "ف", "ك")

# Bilingual framework & domain canonicalization map
FRAMEWORK_ALIASES: Dict[str, List[str]] = {
    "saudi_pdpl": [
        "pdpl", "م/19", "م19", "m/19", "نظام حماية البيانات", "النظام السعودي",
        "السعودي", "المملكه", "حماية البيانات الشخصية", "سدايا", "اللائحة التنفيذية",
    ],
    "sdaia_ethics": [
        "sdaia", "سدايا", "اخلاقيات الذكاء الاصطناعي", "مبادئ سدايا",
        "ai ethics", "generative ai guidelines", "الذكاء الاصطناعي التوليدي",
    ],
    "gdpr": [
        "gdpr", "uk gdpr", "ico", "eea", "idta", "dpa", "dpia", "الاوروبيه",
        "البريطانيه", "اللائحه العامه", "مكتب مفوض المعلومات", "يورو", "جنيه استرليني",
    ],
    "hipaa": [
        "hipaa", "phi", "ephi", "baa", "hhs", "ocr", "safe harbor", "45 cfr",
        "164.514", "164.312", "164.404", "164.502", "160.404", "الملاذ الامن",
        "المعلومات الصحيه المحميه", "وزارة الصحه",
    ],
    "uae_pdpl": [
        "uae pdpl", "uae data office", "decree-law no. 45", "difc", "adgm",
        "الامارات", "الاماراتي", "مكتب الامارات للبيانات",
    ],
    "qatar_pdppl": [
        "qatar", "pdppl", "ncgaa", "law no. 13", "قطر", "قانون رقم 13",
    ],
}

# Cross-lingual concept anchors so code-switched queries align cleanly
BILINGUAL_CONCEPT_MAP: Dict[str, str] = {
    "سدايا": "sdaia",
    "التسريب": "breach",
    "تسريب": "breach",
    "خرق": "breach",
    "غرامه": "fine",
    "غرامات": "fine",
    "عقوبه": "penalty",
    "عقوبات": "penalty",
    "اخفاء": "deidentification",
    "موافقه": "consent",
    "اتلاف": "erasure",
    "نقل": "transfer",
    "صحيه": "health",
    "مريض": "patient",
    "ساعه": "hours",
    "يوم": "days",
    "يوما": "days",
    "مليون": "million",
    "ملايين": "million",
    "ماده": "article",
    "مادتان": "article",
    "مادتان": "article",
    "هلوسه": "hallucination",
    "اشراف": "oversight",
    "بشري": "human",
    "متحكم": "controller",
    "مسؤول": "dpo",
    "سجل": "ropa",
    "تشفير": "encryption",
    "ملاذ": "safeharbor",
    "امن": "security",
    "مؤتمته": "automated",
    "تدخل": "intervention",
    "ينطبق": "scope",
    "يسري": "scope",
    "نطاق": "scope",
    "جهات": "entity",
    "جهه": "entity",
}


def normalize_arabic_indic_digits(text: str) -> str:
    """Convert Arabic-Indic and Persian digits (٠-٩, ۰-۹) to ASCII 0-9."""
    return text.translate(ARABIC_INDIC_MAP)


def strip_tashkeel_and_tatweel(text: str) -> str:
    """Strip Arabic diacritics (tashkeel), tatweel elongation, and zero-width marks."""
    return TASHKEEL_RE.sub("", text)


def normalize_arabic_orthography(text: str) -> str:
    """Normalize common Arabic character variants for retrieval recall."""
    text = unicodedata.normalize("NFKC", text)
    text = normalize_arabic_indic_digits(text)
    text = strip_tashkeel_and_tatweel(text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


def strip_arabic_clitics(token: str) -> str:
    """Lightweight morphological prefix stripper for Arabic search terms."""
    if not ARABIC_CHAR_RE.search(token) or len(token) <= 3:
        return token
    if token in PROTECTED_ARABIC_TOKENS:
        return token

    stem = token
    for prefix in ARABIC_PREFIXES:
        if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
            candidate = stem[len(prefix):]
            if candidate not in ARABIC_STOPWORDS:
                stem = candidate
                break

    if stem == token and stem not in PROTECTED_ARABIC_TOKENS:
        for prefix in SINGLE_CHAR_PREFIXES:
            if stem.startswith(prefix) and len(stem) - 1 >= 4:
                candidate = stem[1:]
                if candidate in PROTECTED_ARABIC_TOKENS or candidate.startswith(("ال", "م", "ت", "ن")):
                    stem = candidate
                    break

    # Strip possessive suffix "ها" / "هم" / "ه" on longer stems
    if len(stem) >= 6 and stem.endswith(("ها", "هم")):
        stem = stem[:-2]
    return stem


def detect_language(text: str) -> Literal["ar", "en", "mixed"]:
    """Detect whether input is Arabic, English, or code-switched mixed."""
    ar_chars = len(ARABIC_CHAR_RE.findall(text))
    en_chars = len(LATIN_CHAR_RE.findall(text))
    total = ar_chars + en_chars
    if total == 0:
        return "en"
    if ar_chars >= 4 and en_chars >= 4:
        return "mixed"
    ar_ratio = ar_chars / total
    if ar_ratio >= 0.70:
        return "ar"
    if ar_ratio <= 0.15:
        return "en"
    return "mixed"


def tokenize_naive(text: str) -> List[str]:
    """Raw, unnormalized tokenizer mirroring English-centric baseline pipelines."""
    return [t.lower() for t in TOKEN_RE.findall(text) if len(t) > 1]


def tokenize_bilingual(
    text: str,
    remove_stopwords: bool = True,
    add_cross_lingual_anchors: bool = True,
) -> List[str]:
    """Arabic-normalized + English bilingual tokenizer for production hybrid search."""
    normalized = normalize_arabic_orthography(text).lower()
    raw_tokens = TOKEN_RE.findall(normalized)
    tokens: List[str] = []

    for tok in raw_tokens:
        if ARABIC_CHAR_RE.search(tok):
            stemmed = strip_arabic_clitics(tok)
            if remove_stopwords and (tok in ARABIC_STOPWORDS or stemmed in ARABIC_STOPWORDS):
                continue
            tokens.append(stemmed)
            if stemmed != tok:
                tokens.append(tok)
            if add_cross_lingual_anchors and stemmed in BILINGUAL_CONCEPT_MAP:
                tokens.append(BILINGUAL_CONCEPT_MAP[stemmed])
        else:
            if remove_stopwords and tok in ENGLISH_STOPWORDS:
                continue
            if len(tok) == 1 and not tok.isdigit():
                continue
            tokens.append(tok)
            # Split compound statutory refs like 164.514 or m/19 into searchable sub-tokens
            if any(sep in tok for sep in (".", "-", "/")):
                for part in re.split(r"[.\-/]", tok):
                    if len(part) >= 2:
                        tokens.append(part)

    return tokens


def extract_regulatory_frameworks(text: str) -> Set[str]:
    """Identify which regulatory framework(s) a query or chunk references."""
    norm = normalize_arabic_orthography(text).lower()
    found: Set[str] = set()
    for fw, aliases in FRAMEWORK_ALIASES.items():
        for alias in aliases:
            if normalize_arabic_orthography(alias).lower() in norm:
                found.add(fw)
                break
    return found


def extract_numbers_and_articles(text: str) -> Set[str]:
    """Extract normalized statutory numbers (e.g., 72, 60, 18, 29, 35, 164.514, 500)."""
    norm = normalize_arabic_indic_digits(text)
    nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm))
    return nums
