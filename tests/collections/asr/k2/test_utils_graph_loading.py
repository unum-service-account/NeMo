#!/usr/bin/env python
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

from pickle import UnpicklingError

import pytest
import torch


@pytest.mark.unit
def test_load_graph_torch_saved_k2_fsa(tmp_path, k2_is_appropriate):
    supported, msg = k2_is_appropriate
    if not supported:
        pytest.skip(msg)

    # Import inside the test so it is guarded by k2_is_appropriate.
    from nemo.core.utils.k2_guard import k2
    from nemo.collections.asr.parts.k2.utils import load_graph

    # Simple FSA with one arc and a final state.
    fsa_str = "0 1 1 0\n1"
    with torch.inference_mode(False):
        fsa = k2.Fsa.from_str(fsa_str)

    graph_path = tmp_path / "graph.pt"
    torch.save(fsa.as_dict(), graph_path)

    with torch.inference_mode(False):
        loaded = load_graph(str(graph_path))

    assert isinstance(loaded, k2.Fsa)
    assert loaded.num_arcs == fsa.num_arcs
    assert loaded.shape == fsa.shape


@pytest.mark.unit
def test_load_graph_uses_weights_only(monkeypatch, tmp_path, k2_is_appropriate):
    supported, msg = k2_is_appropriate
    if not supported:
        pytest.skip(msg)

    import nemo.collections.asr.parts.k2.utils as k2_utils

    calls = {}

    def fake_load(path, *args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        raise UnpicklingError("test")

    # Ensure that load_graph passes weights_only=True to torch.load.
    monkeypatch.setattr(k2_utils.torch, "load", fake_load)

    graph_path = tmp_path / "dummy.pt"
    graph_path.write_text("dummy", encoding="utf-8")

    with pytest.raises(Exception):
        k2_utils.load_graph(str(graph_path))

    assert calls["kwargs"].get("weights_only") is True

