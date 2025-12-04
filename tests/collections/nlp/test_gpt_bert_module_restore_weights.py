import torch

from nemo.collections.nlp.modules.common.bert_module import BertModule
from nemo.collections.nlp.modules.common.gpt_module import GPTModule


class _DummyModule:
    def __init__(self):
        tensor = torch.ones(2, 2)
        # Keys are chosen to exercise the prefix-stripping logic in restore_weights
        self._state_dict = {"embeddings.position_ids": tensor, "foo": tensor.clone()}

    def state_dict(self):
        return self._state_dict.copy()

    def load_state_dict(self, state_dict):
        self._state_dict = state_dict


def _make_checkpoint(tmp_path, prefix: str):
    """
    Create a checkpoint dictionary compatible with restore_weights, with an
    optional prefix on parameter names.
    """
    tensor = torch.ones(2, 2)
    state_dict = {f"{prefix}foo": tensor.clone()}
    # simulate older-style checkpoints wrapped in a "state_dict" key
    checkpoint = {"state_dict": state_dict}

    ckpt_path = tmp_path / f"{prefix or 'base'}_ckpt.pt"
    ckpt_path.write_bytes(b"")  # ensure the path exists for os.path.exists
    return ckpt_path, checkpoint


def _assert_weights_only_used(monkeypatch, module_cls, prefix: str, tmp_path):
    dummy = _DummyModule()
    ckpt_path, checkpoint = _make_checkpoint(tmp_path, prefix)

    captured = {}

    def _wrapped_load(path, *args, **kwargs):
        captured["path"] = path
        captured["weights_only"] = kwargs.get("weights_only", None)
        return checkpoint

    monkeypatch.setattr(torch, "load", _wrapped_load)

    # Call the restore_weights implementation on a dummy instance that provides the
    # minimal interface (state_dict/load_state_dict) expected by the method.
    module_cls.restore_weights(dummy, str(ckpt_path))

    assert captured["path"] == str(ckpt_path)
    assert captured["weights_only"] is True


def test_gpt_module_restore_weights_uses_weights_only(tmp_path, monkeypatch):
    _assert_weights_only_used(monkeypatch, GPTModule, prefix="gpt.", tmp_path=tmp_path)


def test_bert_module_restore_weights_uses_weights_only(tmp_path, monkeypatch):
    _assert_weights_only_used(monkeypatch, BertModule, prefix="bert.", tmp_path=tmp_path)

