"""Pre-flight Bilingual PII/PHI Privacy Guardrail (Saudi PDPL, GDPR, HIPAA).

Automatically integrates with `cloakix` (https://github.com/good2idnan/cloakix)
when installed, and falls back to a zero-dependency algorithmic validator
(Luhn cards/IDs, ISO 7064 mod-97 IBANs, Saudi/GCC IDs, MRNs, phones, emails)
so sensitive customer/patient data never leaves the local trust boundary.
"""

import re
from typing import List, Tuple

from src.arabic_nlp import normalize_arabic_indic_digits

try:
    import cloakix  # type: ignore
    from cloakix import Masker as CloakixMasker  # type: ignore

    CLOAKIX_AVAILABLE = True
    CLOAKIX_VERSION = getattr(cloakix, "__version__", "unknown")
except ImportError:
    CloakixMasker = None
    CLOAKIX_AVAILABLE = False
    CLOAKIX_VERSION = ""


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN_RE = re.compile(r"\b(?:SA|AE|QA|KW|BH|OM|EG|GB|DE|FR|NL)[0-9A-Z]{13,30}\b")
SAUDI_ID_RE = re.compile(r"(?<!\d)[12]\d{9}(?!\d)")
GCC_UK_PHONE_RE = re.compile(r"(?:\+(?:966|971|974|44|1)[\s\-]?\d[\d\s\-]{7,12}\d|\b05\d{8}\b)")
MRN_RE = re.compile(r"(?:\bMRN[\s\-:#]*\d{4,10}\b|رقم\s+الملف[\s\-:#]*\d{4,10})", re.IGNORECASE)
CARD_RE = re.compile(r"\b(?:\d[ \-]?){13,19}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _luhn_valid(digits: str) -> bool:
    """Validate credit card or Luhn-checked identifier."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, ch in enumerate(reverse_digits):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _iban_mod97_valid(iban: str) -> bool:
    """Validate IBAN using ISO 7064 mod-97 checksum."""
    cleaned = re.sub(r"\s+", "", iban).upper()
    if len(cleaned) < 15 or len(cleaned) > 34:
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return numeric.isdigit() and int(numeric) % 97 == 1


class PIIGuardrail:
    """Bilingual on-premise PII/PHI scrubber for RAG query sanitization."""

    def __init__(self, prefer_cloakix: bool = True) -> None:
        if prefer_cloakix and CLOAKIX_AVAILABLE and CloakixMasker is not None:
            self._cloakix = CloakixMasker(
                languages=("ar", "en"),
                regions=("gcc", "eg"),
                domains=("healthcare",),
                ner=False,
            )
        else:
            self._cloakix = None

    @property
    def engine_name(self) -> str:
        return "cloakix" if self._cloakix is not None else "builtin_pdpl_gdpr_guard"

    def mask(self, text: str) -> Tuple[str, List[str], str]:
        """Redact sensitive identifiers and return (masked_text, entity_types, engine)."""
        if self._cloakix is not None:
            result = self._cloakix.mask(text)
            masked_text = getattr(result, "text", str(result))
            raw_entities = getattr(result, "entities", [])
            entities = sorted({getattr(ent, "type", "PII") for ent in raw_entities})
            return masked_text, entities, "cloakix"

        working = normalize_arabic_indic_digits(text)
        entities: List[str] = []

        # 1. IBANs (ISO 7064 mod-97 validated)
        def _replace_iban(match: re.Match) -> str:
            val = match.group(0)
            if _iban_mod97_valid(val):
                entities.append("IBAN")
                return "<IBAN_REDACTED>"
            return val

        working = IBAN_RE.sub(_replace_iban, working)

        # 2. Credit Cards (Luhn validated)
        def _replace_card(match: re.Match) -> str:
            raw = match.group(0)
            digits = re.sub(r"[\s\-]", "", raw)
            if _luhn_valid(digits):
                entities.append("CREDIT_CARD")
                return "<CARD_REDACTED>"
            return raw

        working = CARD_RE.sub(_replace_card, working)

        # 3. Emails
        if EMAIL_RE.search(working):
            working = EMAIL_RE.sub("<EMAIL_REDACTED>", working)
            entities.append("EMAIL")

        # 4. Medical Record Numbers (AR/EN)
        if MRN_RE.search(working):
            working = MRN_RE.sub("<MRN_REDACTED>", working)
            entities.append("MRN")

        # 5. US SSN
        if SSN_RE.search(working):
            working = SSN_RE.sub("<SSN_REDACTED>", working)
            entities.append("SSN")

        # 6. Phones (GCC / UK / US)
        if GCC_UK_PHONE_RE.search(working):
            working = GCC_UK_PHONE_RE.sub("<PHONE_REDACTED>", working)
            entities.append("PHONE")

        # 7. Saudi National ID / Iqama (10-digit starting with 1 or 2)
        if SAUDI_ID_RE.search(working):
            working = SAUDI_ID_RE.sub("<NATIONAL_ID_REDACTED>", working)
            entities.append("SAUDI_NATIONAL_ID")

        return working, sorted(set(entities)), self.engine_name
