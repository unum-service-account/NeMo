# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from examples.speechlm2.to_hf import load_checkpoint


class _DummyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)


def test_load_checkpoint_uses_weights_only(tmp_path, monkeypatch):
    """Ensure that `load_checkpoint` loads checkpoints with `weights_only=True`."""

    model = _DummyModule()
    checkpoint_path = tmp_path / "checkpoint.ckpt"

    captured_kwargs = {}

    def _fake_torch_load(path, *args, **kwargs):
        captured_kwargs.update(kwargs)
        return {"state_dict": model.state_dict()}

    monkeypatch.setattr(torch, "load", _fake_torch_load)

    # `checkpoint_path` does not need to exist because `torch.load` is mocked.
    load_checkpoint(model, str(checkpoint_path))

    assert captured_kwargs.get("weights_only") is True
    assert captured_kwargs.get("map_location") == "cpu"
