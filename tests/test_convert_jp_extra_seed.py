from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from charavoice_engine.training import convert_jp_extra_checkpoint as converter
from charavoice_engine.training import recipe


class TinyGenerator:
    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "emb_g.weight": torch.randn(3, 4),
            "enc_p.style_proj.weight": torch.randn(4, 4),
        }

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool) -> None:
        assert strict
        self.loaded = state_dict


def _convert(seed: int, save_file: object) -> None:
    with (
        patch.object(converter.HyperParameters, "load_from_json", return_value=object()),
        patch.object(converter, "build_bilingual_generator", side_effect=lambda _hps: TinyGenerator()),
        patch.object(
            converter,
            "read_state_dict",
            return_value=({"emb_g.weight": torch.tensor([[1.0, 2.0, 3.0, 4.0]])}, 0),
        ),
        patch.object(converter, "save_file", side_effect=save_file),
    ):
        converter.convert_generator_checkpoint(Path("source.safetensors"), Path("config.json"), Path("out.safetensors"), seed=seed)


def test_converter_seed_controls_initialized_parameters() -> None:
    outputs: list[dict[str, torch.Tensor]] = []

    def capture(tensors: dict[str, torch.Tensor], _path: Path) -> None:
        outputs.append(tensors)

    _convert(7, capture)
    _convert(7, capture)
    _convert(8, capture)

    expected_embedding = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).repeat(3, 1)
    assert torch.equal(outputs[0]["emb_g.weight"], expected_embedding)
    assert torch.equal(outputs[0]["emb_g.weight"], outputs[1]["emb_g.weight"])
    assert torch.equal(outputs[0]["enc_p.style_proj.weight"], outputs[1]["enc_p.style_proj.weight"])
    assert not torch.equal(outputs[0]["enc_p.style_proj.weight"], outputs[2]["enc_p.style_proj.weight"])


def test_source_jp_extra_requires_init_seed(tmp_path: Path) -> None:
    with (
        patch.object(recipe, "prepare_dataset"),
        patch.object(recipe, "_apply_config_overrides"),
        pytest.raises(ValueError, match="--init-seed is required"),
    ):
        recipe.run_recipe(
            tmp_path,
            "tiny",
            tmp_path,
            source_jp_extra_g=tmp_path / "source.safetensors",
            init_seed=None,
        )
