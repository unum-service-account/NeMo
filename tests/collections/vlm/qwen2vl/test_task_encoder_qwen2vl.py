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

import pickle

import numpy as np
import pytest

from nemo.collections.vlm.qwen2vl.data.task_encoder import cook_chatml_sample


def _make_sample(jpgs_payload, videos_payload=None):
    sample = {
        "__key__": "sample1",
        "__subflavors__": {},
        "jpgs": jpgs_payload,
        "json": '[{"role": "user", "content": "<image> What is in the picture?"}, '
        '{"role": "assistant", "content": "Test."}]',
    }
    if videos_payload is not None:
        sample["videos"] = videos_payload
    return sample


def test_cook_chatml_sample_deserializes_webdataset_media():
    """Images and videos serialized by the helper script can be deserialized safely."""

    # Emulate scripts/vlm/convert_to_qwen2vl_wds.py
    img_arrays = [
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.ones((4, 4, 3), dtype=np.uint8) * 255,
    ]
    video_frames = [[np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(3)]]

    jpgs_payload = pickle.dumps([np.array(d) for d in img_arrays])
    videos_payload = pickle.dumps([[np.array(d) for d in video] for video in video_frames])

    sample = _make_sample(jpgs_payload, videos_payload)

    chat_sample = cook_chatml_sample(sample)

    # Images are converted to PIL.Image instances
    from PIL.Image import Image as PILImage

    assert chat_sample.imgs is not None
    assert len(chat_sample.imgs) == len(img_arrays)
    assert all(isinstance(img, PILImage) for img in chat_sample.imgs)

    # Videos keep list-of-frames structure
    assert chat_sample.videos is not None
    assert len(chat_sample.videos) == len(video_frames)
    assert len(chat_sample.videos[0]) == len(video_frames[0])


def test_cook_chatml_sample_rejects_unsafe_pickle():
    """Malicious pickles are rejected via a pickle.UnpicklingError."""

    import os

    class Exploit:
        def __reduce__(self):
            # Attempt to execute code if a generic unpickler were used.
            return (os.system, ("echo unsafe",))

    jpgs_payload = pickle.dumps([Exploit()])
    sample = _make_sample(jpgs_payload)

    with pytest.raises(pickle.UnpicklingError):
        cook_chatml_sample(sample)
