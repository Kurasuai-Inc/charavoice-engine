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


def test_curly_quotes_normalize_to_readable_english_punctuation() -> None:
    assert normalize_text("She said, \u201ccafé\u2019s open.\u201d") == "She said, 'café's open.'"


def test_ascii_colon_and_semicolon_normalize_for_g2p() -> None:
    assert normalize_text("Tea: coffee; or £2?") == "Tea, coffee, or two pounds?"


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


def test_typed_error_survives_executor_exception_serialization() -> None:
    original = UnsupportedTextCharacterError("🙂", 4)

    restored = pickle.loads(pickle.dumps(original))

    assert isinstance(restored, UnsupportedTextCharacterError)
    assert restored.detail() == original.detail()


def test_voice_returns_typed_422_for_unsupported_english_character(monkeypatch: pytest.MonkeyPatch) -> None:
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
            json={"text": "café🙂", "model_name": "fixture", "speaker_name": "speaker", "language": "EN"},
        )
    finally:
        executor.shutdown(wait=True)

    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_text_character",
        "character": "🙂",
        "codepoint": "U+1F642",
        "index": 4,
    }
