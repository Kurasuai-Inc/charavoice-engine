from __future__ import annotations

import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from charavoice_engine.nlp.english import g2p as english_g2p
from charavoice_engine.nlp.english.normalizer import UnsupportedTextCharacterError, normalize_text
from charavoice_engine.server import app as app_module
from charavoice_engine.server.app import LoadedModel

_EN_TOKENIZER_REPO = "tsukumijima/deberta-v3-large-onnx"
_EN_TOKENIZER_REVISION = "6ae8206c31b4305707346f5ca8d036b558dafe87"


class _AccentSplitTokenizer:
    """Model a BERT tokenizer that splits accented words into subwords."""

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for token in re.findall(r"[^\W_]+|[^\w\s]", text, flags=re.UNICODE):
            accent_index = next((index for index, character in enumerate(token) if not character.isascii()), None)
            if token.isalpha() and accent_index is not None:
                pieces = [token[:accent_index], token[accent_index], token[accent_index + 1 :]]
                tokens.extend(
                    ("\u2581" + piece) if index == 0 else piece for index, piece in enumerate(pieces) if piece
                )
            elif token.isalnum():
                tokens.append("\u2581" + token)
            else:
                tokens.append(token)
        return tokens


@pytest.fixture
def accent_split_tokenizer(monkeypatch: pytest.MonkeyPatch) -> _AccentSplitTokenizer:
    tokenizer = _AccentSplitTokenizer()
    monkeypatch.setattr(english_g2p.onnx_bert_models, "load_tokenizer", lambda _language: tokenizer)
    return tokenizer


@pytest.mark.parametrize("text", ["café", "crème", "rêve", "mañana", "über"])
def test_accented_latin_text_is_preserved_for_english_g2p(text: str) -> None:
    assert normalize_text(text) == text


def test_cafe_dictionary_pronunciation_survives_accent_wordpiece_split(
    accent_split_tokenizer: _AccentSplitTokenizer,
) -> None:
    phones, tones, word2ph = english_g2p.g2p("café")

    assert phones[1:-1] == ["k", "ah", "f", "ey"]
    assert len(phones) == len(tones) == sum(word2ph)
    assert len(word2ph) == len(accent_split_tokenizer.tokenize("café")) + 2


def test_cafe_sentence_has_no_unknown_phones_when_accent_is_split(
    accent_split_tokenizer: _AccentSplitTokenizer,
) -> None:
    text = "The bus arrived late. I called Mina while I waited. She moved our meeting to the café, so we still had time to talk."

    phones, tones, word2ph = english_g2p.g2p(normalize_text(text))

    assert "UNK" not in phones
    assert len(phones) == len(tones) == sum(word2ph)


def _legacy_g2p_output(words: list[list[str]]) -> tuple[list[str], list[int], list[int]]:
    """Mirror the pre-PR wordpiece grouping for a real-tokenizer comparison."""
    phones: list[str] = []
    tones: list[int] = []
    phone_lengths: list[int] = []
    for pieces in words:
        group_phones: list[str] = []
        group_tones: list[int] = []
        legacy_pieces = ["".join(pieces)] if len(pieces) > 1 and "'" in pieces else pieces
        for piece in legacy_pieces:
            if piece in english_g2p.PUNCTUATIONS:
                group_phones.append(piece)
                group_tones.append(0)
            elif piece.upper() in english_g2p.eng_dict:
                word_phones, word_tones = english_g2p.__refine_syllables(english_g2p.eng_dict[piece.upper()])
                group_phones.extend(english_g2p.__post_replace_ph(phone) for phone in word_phones)
                group_tones.extend(word_tones)
            else:
                for phone in filter(lambda value: value != " ", english_g2p._g2p(piece)):
                    if phone in english_g2p.ARPA:
                        refined, tone = english_g2p.__refine_ph(phone)
                    else:
                        refined, tone = phone, 0
                    group_phones.append(english_g2p.__post_replace_ph(refined))
                    group_tones.append(tone)
        phones.extend(group_phones)
        tones.extend(group_tones)
        phone_lengths.append(len(group_phones))

    word2ph: list[int] = []
    for pieces, phone_length in zip(words, phone_lengths, strict=True):
        word2ph.extend(english_g2p.__distribute_phone(phone_length, len(pieces)))
    return ["_", *phones, "_"], [0, *tones, 0], [1, *word2ph, 1]


def test_real_tokenizer_and_dictionary_keep_ascii_g2p_equal_to_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare many ASCII words against the old grouping with shipped assets."""
    from transformers import DebertaV2TokenizerFast

    tokenizer = DebertaV2TokenizerFast.from_pretrained(
        _EN_TOKENIZER_REPO,
        revision=_EN_TOKENIZER_REVISION,
    )
    monkeypatch.setattr(english_g2p.onnx_bert_models, "load_tokenizer", lambda _language: tokenizer)
    text = (
        "abandons airplane agreement believe carries changes climate daughter examples favorite "
        "focused hospital interesting machine meeting minutes natural pronunciation quickly "
        "sentence tomorrow understand we know"
    )
    words = english_g2p.__text_to_words(text)

    assert ["abandon", "s"] in words
    assert len(words) >= 20
    assert all(piece.upper() in english_g2p.eng_dict for word in words for piece in word)

    def reject_dictionary_miss(piece: str) -> list[str]:
        raise AssertionError(f"ASCII regression fixture used G2P fallback for {piece!r}")

    monkeypatch.setattr(english_g2p, "_g2p", reject_dictionary_miss)
    assert english_g2p.g2p(text) == _legacy_g2p_output(words)


def test_curly_quotes_normalize_to_readable_english_punctuation() -> None:
    assert normalize_text("She said, \u201ccafé\u2019s open.\u201d") == "She said, 'café's open.'"


def test_ascii_colon_and_semicolon_normalize_for_g2p() -> None:
    assert normalize_text("Tea: coffee; or £2?") == "Tea, coffee, or two pounds?"


def test_pound_sign_requires_an_adjacent_amount_and_keeps_amount_pronunciation(
    accent_split_tokenizer: _AccentSplitTokenizer,
) -> None:
    with pytest.raises(UnsupportedTextCharacterError) as raised:
        normalize_text("pay £ now")

    assert raised.value.detail() == {
        "code": "unsupported_text_character",
        "character": "£",
        "codepoint": "U+00A3",
        "index": 4,
    }
    normalized = normalize_text("£5")
    assert normalized == "five pounds"
    phones, tones, word2ph = english_g2p.g2p(normalized)
    assert "UNK" not in phones
    assert len(phones) == len(tones) == sum(word2ph)


@pytest.mark.parametrize("character", ["€", "¥"])
def test_unsupported_currency_symbols_keep_typed_refusal(character: str) -> None:
    with pytest.raises(UnsupportedTextCharacterError) as raised:
        normalize_text(f"pay {character} now")

    assert raised.value.character == character
    assert raised.value.index == 4


def test_dollar_symbol_keeps_its_explicit_punctuation_mapping() -> None:
    assert normalize_text("pay $ now") == "pay . now"


def test_unreadable_character_has_typed_error_with_character_codepoint_and_index() -> None:
    with pytest.raises(UnsupportedTextCharacterError) as raised:
        normalize_text("café🙂")

    assert raised.value.detail() == {
        "code": "unsupported_text_character",
        "character": "🙂",
        "codepoint": "U+1F642",
        "index": 4,
    }


def test_latin_letter_without_ascii_pronunciation_base_is_rejected() -> None:
    with pytest.raises(UnsupportedTextCharacterError) as raised:
        normalize_text("Straße")

    assert raised.value.detail() == {
        "code": "unsupported_text_character",
        "character": "ß",
        "codepoint": "U+00DF",
        "index": 4,
    }


def test_non_latin_combining_mark_is_rejected_with_typed_error() -> None:
    with pytest.raises(UnsupportedTextCharacterError) as raised:
        normalize_text("a\u064e")

    assert raised.value.detail() == {
        "code": "unsupported_text_character",
        "character": "\u064e",
        "codepoint": "U+064E",
        "index": 1,
    }


def test_decomposed_latin_accent_remains_supported() -> None:
    assert normalize_text("cafe\u0301") == "cafe\u0301"


def test_typed_error_survives_executor_exception_serialization() -> None:
    original = UnsupportedTextCharacterError("🙂", 4)

    restored = pickle.loads(pickle.dumps(original))

    assert isinstance(restored, UnsupportedTextCharacterError)
    assert restored.detail() == original.detail()


def _post_voice_with_model(monkeypatch: pytest.MonkeyPatch, payload: dict[str, object]):
    model = LoadedModel(
        name="fixture",
        engine=SimpleNamespace(text_config=object()),  # type: ignore[arg-type]
        batcher=None,  # type: ignore[arg-type]
        style_vectors=np.zeros((1, 256), dtype=np.float32),
        spk2id={"speaker": 0},
        id2spk={0: "speaker"},
        style2id={"Neutral": 0},
        config_path="fixture/config.json",
        model_path="fixture/model.safetensors",
    )
    executor = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(app_module, "_models", {"fixture": model})
    monkeypatch.setattr(app_module, "_models_list", [model])
    monkeypatch.setattr(app_module, "_get_g2p_executor", lambda: executor)
    try:
        response = TestClient(app_module.app).post(
            "/voice",
            json={**payload, "model_name": "fixture", "speaker_name": "speaker"},
        )
    finally:
        executor.shutdown(wait=True)

    return response


def test_voice_returns_typed_422_for_unsupported_english_character(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post_voice_with_model(monkeypatch, {"text": "café🙂", "language": "EN"})

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_text_character",
        "character": "🙂",
        "codepoint": "U+1F642",
        "index": 4,
    }


def test_voice_returns_typed_422_for_pound_without_adjacent_amount(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post_voice_with_model(monkeypatch, {"text": "pay £ now", "language": "EN"})

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_text_character",
        "character": "£",
        "codepoint": "U+00A3",
        "index": 4,
    }


def test_voice_error_index_uses_original_text_before_line_splitting(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post_voice_with_model(monkeypatch, {"text": "Hi\ncafé🙂", "language": "EN"})

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_text_character",
        "character": "🙂",
        "codepoint": "U+1F642",
        "index": 7,
    }


def test_voice_error_index_accumulates_across_text_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _post_voice_with_model(
        monkeypatch,
        {
            "chunks": [
                {"language": "JP", "text": "hello"},
                {"language": "EN", "text": "café🙂"},
            ]
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_text_character",
        "character": "🙂",
        "codepoint": "U+1F642",
        "index": 9,
    }
