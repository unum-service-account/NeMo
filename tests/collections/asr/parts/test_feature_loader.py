import numpy as np
import pytest
import torch

from nemo.collections.asr.parts.preprocessing import feature_loader


class TestExternalFeatureLoader:
    def test_load_pt_uses_weights_only(self, monkeypatch):
        loader = feature_loader.ExternalFeatureLoader()
        captured_kwargs = {}

        def fake_load(path, **kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(1)

        monkeypatch.setattr(feature_loader, "_TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY", True)
        monkeypatch.setattr(feature_loader.torch, "load", fake_load)

        output = loader.load_feature_from_file("dummy.pt")

        assert captured_kwargs.get("weights_only") is True
        np.testing.assert_allclose(output, np.zeros(1, dtype=np.float32))

    def test_load_pt_without_weights_only_support(self, monkeypatch):
        loader = feature_loader.ExternalFeatureLoader()
        monkeypatch.setattr(feature_loader, "_TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY", False)

        with pytest.raises(RuntimeError):
            loader.load_feature_from_file("dummy.pt")
