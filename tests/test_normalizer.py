import pytest
from tools.normalizer import OCSNormalizer


@pytest.fixture
def normalizer() -> OCSNormalizer:
    return OCSNormalizer()


@pytest.mark.parametrize(
    "raw_token,expected",
    [
        ("б҃же", "б҃же"),
        ("г҃мь", "г҃мь"),
        ("гⷬ҇дъ", "гⷬ҇дъ"),
        ("о͑тъ", "о͑тъ"),
        ("ѹ", "ѹ"),
        ("ꙋ", "ꙋ"),
        ("у", "у"),
        ("ѡ", "ѡ"),
        ("о", "о"),
        ("ѧ", "ѧ"),
        ("ꙗ", "ꙗ"),
        ("съмрь͗ти", "съмрь͗ти"),
        ("от[ъ]падъшѧ", "от[ъ]падъшѧ"),
        ("Бо́же", "Бо́же"),
    ],
)
def test_lucy_spec_examples_preserved(normalizer: OCSNormalizer, raw_token: str, expected: str) -> None:
    result = normalizer.normalize_text(raw_token)
    assert result.raw == raw_token
    assert result.normalized == expected


def test_historical_variants_stay_distinct(normalizer: OCSNormalizer) -> None:
    uk_forms = [normalizer.normalize_text(ch).normalized for ch in ("ѹ", "ꙋ", "у")]
    assert len(set(uk_forms)) == 3

    yus_forms = [normalizer.normalize_text(ch).normalized for ch in ("ѧ", "ꙗ")]
    assert len(set(yus_forms)) == 2


def test_whitespace_normalized_only_in_processed(normalizer: OCSNormalizer) -> None:
    raw = "  б҃же   нашь\n\tиже  "
    result = normalizer.normalize_text(raw)
    assert result.raw == raw
    assert result.normalized == "б҃же нашь иже"


def test_invalid_utf8_raises(normalizer: OCSNormalizer) -> None:
    with pytest.raises(UnicodeDecodeError):
        normalizer.normalize_text(b"\xff\xfe")