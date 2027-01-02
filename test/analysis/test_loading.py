from types import SimpleNamespace

import pytest
import torch
import yaml
from pytorch_lightning import LightningDataModule, LightningModule

from point_frustums.analysis.loading import load, load_weights
from point_frustums.models.training.ema import EMAMixin

# pylint: disable=missing-class-docstring

CATEGORIES = {"vehicle": ["moving"], "cycle": ["with_rider"]}


class Encoder(torch.nn.Module):
    def __init__(self, width: int = 2, pooling: str = "max"):
        super().__init__()
        self.pooling = pooling
        self.linear = torch.nn.Linear(width, width)


class Model(LightningModule):
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder


class Data(LightningDataModule):
    def __init__(self, num_workers: int = 0, categories: dict[str, list[str]] | None = None):
        super().__init__()
        self.num_workers = num_workers
        self.categories = categories
        self.dataset = SimpleNamespace(annotations="annotations")


@pytest.fixture(name="run")
def fixture_run(tmp_path):
    """A run's config and checkpoint, written with changes to the encoder's arguments and the weights"""

    def write(encoder: dict, state_dict: dict | None = None) -> tuple[str, str]:
        model = {
            "class_path": f"{__name__}.Model",
            "init_args": {"encoder": {"class_path": f"{__name__}.Encoder", "init_args": encoder}},
        }
        config = {
            "trainer": {"accelerator": "mps", "callbacks": [{"class_path": "gone.Callback"}]},
            "model": model,
            "data": {"class_path": f"{__name__}.Data", "init_args": {"num_workers": 4, "categories": CATEGORIES}},
            "ckpt_path": None,
        }
        weights = Model(Encoder(2)).state_dict() if state_dict is None else state_dict
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        torch.save({"state_dict": weights, "epoch": 3, "global_step": 7}, tmp_path / "last.ckpt")
        return str(tmp_path / "config.yaml"), str(tmp_path / "last.ckpt")

    return write


def test_a_run_is_loaded_with_its_weights(run, capsys):
    """Ensure that a run loads with its own weights although the code lacks a callback of its config, and that nothing
    is reported when the config sets every key the code knows."""
    weights = {k: v + 1 for k, v in Model(Encoder(2)).state_dict().items()}
    model, dm, checkpoint = load(*run({"width": 2, "pooling": "mean"}, weights))
    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    assert model.encoder.pooling == "mean" and not model.training and model._trainer.current_epoch == 3
    assert model._annotations == "annotations" and dm.num_workers == 1 and checkpoint["global_step"] == 7
    assert "WARNING: the code" not in capsys.readouterr().err


def test_the_order_of_the_config_is_kept(run):
    """Ensure that a mapping of the config keeps its order, by which the attributes are numbered."""
    assert list(load(*run({"width": 2, "pooling": "max"}))[1].categories) == list(CATEGORIES)


def test_a_config_key_the_code_does_not_know_is_named(run):
    """Ensure that a key the code dropped ends the job with the key's path, not with a model built without it."""
    with pytest.raises(SystemExit, match=r"does not know the config key model\.encoder\.old_option of .*config\.yaml"):
        load(*run({"width": 2, "pooling": "max", "old_option": 1}))


def test_an_invalid_config_is_reported_without_the_whole_config(run):
    """Ensure that a value the code does not accept is reported in short."""
    with pytest.raises(SystemExit, match="is not valid for the code in") as err:
        load(*run({"width": "wide", "pooling": "max"}))
    assert "width" in str(err.value) and "Given value" not in str(err.value)


@pytest.mark.parametrize("text", ["", "data:", "data: {class_path: Data}"])
def test_a_config_without_data_is_refused(run, text):
    """Ensure that a file that is no config of a run ends the job with a message that names the file."""
    config, ckpt = run({"width": 2})
    with open(config, "w", encoding="utf-8") as fp:
        fp.write(text)
    with pytest.raises(SystemExit, match="config.yaml is not the config of a run"):
        load(config, ckpt)


def test_config_keys_the_code_added_are_reported(run, capsys):
    """Ensure that a default the run was not trained with is named, since the weights may load all the same."""
    load(*run({"width": 2}))
    assert "its defaults: model.init_args.encoder.init_args.pooling=max\n" in capsys.readouterr().err


def test_weights_that_do_not_fit_end_the_job(run):
    """Ensure that a checkpoint of another model is refused with the first missing, unexpected and reshaped keys."""
    weights = Model(Encoder(2)).state_dict()
    weights["encoder.old"] = weights.pop("encoder.linear.bias")
    with pytest.raises(SystemExit) as err:
        load(*run({"width": 3, "pooling": "max"}, weights))
    message = str(err.value)
    assert "1 missing in the checkpoint (encoder.linear.bias)" in message
    assert "1 unknown to this code (encoder.old)" in message
    assert "1 of another shape (encoder.linear.weight (2, 2), here (3, 3))" in message


def test_only_the_first_keys_are_named():
    """Ensure that a model with many other weights gives a short message."""
    layers = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(5))
    with pytest.raises(SystemExit, match=r"10 missing in the checkpoint \(0\.weight; 0\.bias; 1\.weight; \.\.\.\)"):
        load_weights(layers, {})


class EMAModel(EMAMixin, LightningModule):
    def __init__(self, encoder: Encoder, ema_decay: float = 0.0):
        super().__init__()
        self.model = encoder
        self._init_ema(ema_decay)

    def on_load_checkpoint(self, checkpoint):
        self._ema_load_checkpoint(checkpoint)


def test_load_respects_use_ema_flag(tmp_path):
    """Ensure that analysis.loading.load applies EMA shadow weights when use_ema=True and keeps live weights when False."""
    live = EMAModel(Encoder(2), ema_decay=0.9)
    with torch.no_grad():
        live.model.linear.weight.fill_(1.0)
        live.model.linear.bias.fill_(0.0)
    live._ema.reset(live.model)  # pylint: disable=protected-access
    with torch.no_grad():
        live.model.linear.weight.fill_(5.0)
    live._ema.update(live.model)  # pylint: disable=protected-access

    ckpt = {"state_dict": live.state_dict(), "epoch": 1, "global_step": 1}
    live._ema_save_checkpoint(ckpt)  # pylint: disable=protected-access
    ckpt_path = tmp_path / "ema.ckpt"
    torch.save(ckpt, ckpt_path)

    config = {
        "model": {
            "class_path": f"{__name__}.EMAModel",
            "init_args": {
                "encoder": {"class_path": f"{__name__}.Encoder", "init_args": {"width": 2, "pooling": "max"}},
                "ema_decay": 0.9,
            },
        },
        "data": {"class_path": f"{__name__}.Data", "init_args": {"num_workers": 0, "categories": CATEGORIES}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))

    ema_loaded, _, _ = load(str(cfg_path), str(ckpt_path), use_ema=True)
    live_loaded, _, _ = load(str(cfg_path), str(ckpt_path), use_ema=False)
    torch.testing.assert_close(ema_loaded.model.linear.weight, ckpt["ema"]["shadow"]["linear.weight"])
    torch.testing.assert_close(live_loaded.model.linear.weight, torch.full((2, 2), 5.0))
