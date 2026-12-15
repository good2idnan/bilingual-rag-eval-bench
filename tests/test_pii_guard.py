"""Unit tests for on-premise bilingual PII/PHI privacy guardrail (Cloakix + fallback)."""

from src.pii_guard import CLOAKIX_AVAILABLE, PIIGuardrail, _iban_mod97_valid, _luhn_valid


def test_luhn_and_iban_validators() -> None:
    assert _luhn_valid("4532015112830366") is True
    assert _luhn_valid("4532015112830367") is False
    assert _iban_mod97_valid("SA0380000000608010167519") is True
    assert _iban_mod97_valid("SA0080000000608010167519") is False


def test_cloakix_default_engine_masks_bilingual_pii() -> None:
    assert CLOAKIX_AVAILABLE is True
    guard = PIIGuardrail(prefer_cloakix=True)
    assert guard.engine_name == "cloakix"

    ar_sample = "المريض للدكتور خالد العتيبي رقم الهوية ١٠٤٨٢٩٣٨٤٧ ورقم الملف ٩٩١٢٠"
    ar_masked, ar_entities, ar_engine = guard.mask(ar_sample)
    assert ar_engine == "cloakix"
    assert "خالد" not in ar_masked
    assert "١٠٤٨٢٩٣٨٤٧" not in ar_masked
    assert {"PERSON", "NATIONAL_ID", "MRN"}.issubset(set(ar_entities))

    en_sample = (
        "Patient ID 1048293847, phone +966594735306, email patient@example.com, "
        "IBAN SA0380000000608010167519 asking about GDPR Article 33."
    )
    en_masked, en_entities, en_engine = guard.mask(en_sample)
    assert en_engine == "cloakix"
    assert "1048293847" not in en_masked
    assert "SA0380000000608010167519" not in en_masked
    assert "GDPR Article 33" in en_masked
    assert {"NATIONAL_ID", "PHONE", "EMAIL", "IBAN"}.issubset(set(en_entities))


def test_pii_guardrail_fallback_masks_gcc_and_global_identifiers() -> None:
    guard = PIIGuardrail(prefer_cloakix=False)
    sample = (
        "Patient Saudi ID 1048293847, phone +966594735306, email patient@example.com, "
        "MRN-88210, IBAN SA0380000000608010167519 asking about PDPL Article 20."
    )
    masked, entities, engine = guard.mask(sample)
    assert "1048293847" not in masked
    assert "+966594735306" not in masked
    assert "patient@example.com" not in masked
    assert "MRN-88210" not in masked
    assert "SA0380000000608010167519" not in masked
    assert "PDPL Article 20" in masked
    assert {"SAUDI_NATIONAL_ID", "PHONE", "EMAIL", "MRN", "IBAN"}.issubset(set(entities))
    assert engine == "builtin_pdpl_gdpr_guard"


def test_pii_guardrail_fallback_masks_arabic_indic_digits() -> None:
    guard = PIIGuardrail(prefer_cloakix=False)
    masked, entities, _ = guard.mask("رقم الهوية ١٠٤٨٢٩٣٨٤٧ ورقم الملف ٩٩١٢٠")
    assert "SAUDI_NATIONAL_ID" in entities
    assert "MRN" in entities
    assert "1048293847" not in masked
