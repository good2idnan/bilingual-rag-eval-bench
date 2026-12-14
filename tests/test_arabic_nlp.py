"""Unit tests for Arabic-first & bilingual NLP normalization and entity extraction."""

from src.arabic_nlp import (
    detect_language,
    extract_numbers_and_articles,
    extract_regulatory_frameworks,
    normalize_arabic_indic_digits,
    normalize_arabic_orthography,
    strip_arabic_clitics,
    strip_tashkeel_and_tatweel,
    tokenize_bilingual,
)


def test_arabic_indic_numeral_normalization() -> None:
    assert normalize_arabic_indic_digits("المادة ٢٩ و ٧٢ ساعة") == "المادة 29 و 72 ساعة"
    assert normalize_arabic_indic_digits("٥٠٠ مريض") == "500 مريض"


def test_tashkeel_and_orthography_normalization() -> None:
    raw = "البَياناتِ الشَّخصيَّةِ الإلزاميَّة لأصحابِ المصلحة"
    cleaned = strip_tashkeel_and_tatweel(raw)
    assert "َ" not in cleaned
    norm = normalize_arabic_orthography("أفراد إلى آمن ة ى")
    assert norm == "افراد الي امن ه ي"


def test_clitic_stripping_preserves_protected_roots() -> None:
    assert strip_arabic_clitics("بالماده") == "ماده"
    assert strip_arabic_clitics("وللمتحكم") == "متحكم"
    assert strip_arabic_clitics("بيانات") == "بيانات"


def test_language_detection_bilingual() -> None:
    assert detect_language("ما هي مهلة الإبلاغ عن تسريب البيانات؟") == "ar"
    assert detect_language("What is the GDPR Article 33 breach deadline?") == "en"
    assert detect_language("ما الفرق بين GDPR و PDPL في الإبلاغ؟") == "mixed"


def test_framework_and_number_extraction() -> None:
    fws = extract_regulatory_frameworks("Compare Saudi PDPL Article 20 with EU GDPR and HIPAA 164.514")
    assert {"saudi_pdpl", "gdpr", "hipaa"}.issubset(fws)
    nums = extract_numbers_and_articles("المادة ٣٥ و 164.514 خلال ٧٢ ساعة")
    assert {"35", "164.514", "72"}.issubset(nums)


def test_bilingual_tokenization_adds_cross_lingual_anchors() -> None:
    tokens = tokenize_bilingual("مهلة الإبلاغ عن تسريب البيانات في سدايا خلال ٧٢ ساعة")
    assert "72" in tokens
    assert "breach" in tokens
    assert "sdaia" in tokens
