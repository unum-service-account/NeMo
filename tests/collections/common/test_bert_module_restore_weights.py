from unittest.mock import patch

import torch

from nemo.collections.nlp.modules.common.bert_module import BertModule


class DummyBertModule(BertModule):
    def __init__(self):
        super().__init__()
        # Add a simple parameter so that state_dict is non-empty and loadable.
        self.dummy_linear = torch.nn.Linear(2, 2)


def test_restore_weights_uses_safe_torch_load(tmp_path):
    """Ensure that restore_weights uses torch.load with weights_only=True."""
    module = DummyBertModule()
    ckpt_path = tmp_path / "dummy.ckpt"
    ckpt_path.write_bytes(b"dummy checkpoint")

    with patch("nemo.collections.nlp.modules.common.bert_module.torch.load") as mock_load:
        # Return a compatible state dict so restore_weights can complete successfully.
        mock_load.return_value = module.state_dict()

        module.restore_weights(str(ckpt_path))

    # torch.load should have been called with the checkpoint path and weights_only=True
    assert mock_load.call_args is not None
    args, kwargs = mock_load.call_args
    assert args[0] == str(ckpt_path)
    assert kwargs.get("weights_only") is True

