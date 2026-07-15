import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


def load_module():
    script_path = Path(__file__).resolve().parents[2] / "claude" / "vis" / "extract_vlm_embeddings.py"
    spec = importlib.util.spec_from_file_location("extract_vlm_embeddings", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_read_frame_returns_response_column_when_present(monkeypatch, tmp_path):
    module = load_module()
    reader = object.__new__(module.SimpleDatasetReader)
    reader.root = tmp_path
    reader.info = {"chunks_size": 10000}
    reader.tasks = {3: "pick cube"}
    reader.video_keys = []

    df = pd.DataFrame(
        {
            "observation.state": [np.array([1.0, 2.0], dtype=np.float32)],
            "action": [np.array([0.1], dtype=np.float32)],
            "task_index": [3],
            "response": ["pick a cube"],
        }
    )
    monkeypatch.setattr(module.pd, "read_parquet", lambda _: df)

    frame = reader.read_frame(episode_index=7, frame_index=0)

    assert frame["task"] == "pick cube"
    assert frame["response"] == "pick a cube"


def test_read_frame_can_use_custom_response_column(monkeypatch, tmp_path):
    module = load_module()
    reader = object.__new__(module.SimpleDatasetReader)
    reader.root = tmp_path
    reader.info = {"chunks_size": 10000}
    reader.tasks = {3: "pick cube"}
    reader.video_keys = []
    reader.response_column = "subtask_response"

    df = pd.DataFrame(
        {
            "observation.state": [np.array([1.0, 2.0], dtype=np.float32)],
            "action": [np.array([0.1], dtype=np.float32)],
            "task_index": [3],
            "response": ["pick a cube"],
            "subtask_response": ["grasp the cube"],
        }
    )
    monkeypatch.setattr(module.pd, "read_parquet", lambda _: df)

    frame = reader.read_frame(episode_index=7, frame_index=0)

    assert frame["response"] == "grasp the cube"


def test_prepare_batch_can_override_prompt_and_include_response():
    module = load_module()
    config = SimpleNamespace(input_features={}, max_state_dim=3, max_action_dim=2)
    frames = [
        {
            "state": np.array([1.0], dtype=np.float32),
            "action": np.array([0.2], dtype=np.float32),
            "task": "source specific prompt",
            "response": "shared response",
            "images": {},
        }
    ]

    batch = module.prepare_batch(
        frames,
        config,
        torch.device("cpu"),
        override_prompt="canonical prompt",
        include_response=True,
    )

    assert batch["prompt"] == ["canonical prompt"]
    assert batch["response"] == ["shared response"]
    assert batch["state"].shape == (1, 3)
    assert batch["actions"].shape == (1, 2)


def test_prepare_batch_can_use_response_as_prompt():
    module = load_module()
    config = SimpleNamespace(input_features={}, max_state_dim=3, max_action_dim=2)
    frames = [
        {
            "state": np.array([1.0], dtype=np.float32),
            "action": np.array([0.2], dtype=np.float32),
            "task": "source specific prompt",
            "response": "canonical task response",
            "images": {},
        }
    ]

    batch = module.prepare_batch(
        frames,
        config,
        torch.device("cpu"),
        prompt_from_response=True,
        include_response=True,
    )

    assert batch["prompt"] == ["canonical task response"]
    assert batch["response"] == ["canonical task response"]


def test_extract_vlm_embeddings_can_condition_on_response_tokens():
    module = load_module()

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            assert text == "Response: "
            return [1, 2]

    class FakeExpert:
        def forward(self, **kwargs):
            return (kwargs["inputs_embeds"][0], None), None

    class FakeModel:
        def __init__(self):
            self.paligemma_with_expert = FakeExpert()
            self.seen_response_tokens = None

        def embed_prefix(
            self,
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            response_tokens=None,
            response_masks=None,
        ):
            self.seen_response_tokens = response_tokens
            bsize = lang_tokens.shape[0]
            seq_len = 4 + lang_tokens.shape[1] + 2 + response_tokens.shape[1]
            hidden = torch.ones(bsize, seq_len, 8)
            pad = torch.ones(bsize, seq_len, dtype=torch.bool)
            att = torch.zeros(bsize, seq_len, dtype=torch.bool)
            return hidden, pad, att

    class FakePolicy:
        def __init__(self):
            self.config = SimpleNamespace(predict_response=True)
            self.language_tokenizer = FakeTokenizer()
            self.model = FakeModel()

        def eval(self):
            return None

        def normalize_inputs(self, batch):
            return batch

        def prepare_images(self, batch):
            return [torch.zeros(1, 3, 224, 224)], [torch.ones(1, dtype=torch.bool)]

        def prepare_language(self, batch):
            return torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool)

        def prepare_response(self, batch):
            assert batch["response"] == ["shared response"]
            return torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool)

    policy = FakePolicy()
    emb = module.extract_vlm_embeddings(
        policy,
        {"response": ["shared response"]},
        pool_mode="all_prefix",
        include_response=True,
    )

    assert policy.model.seen_response_tokens is not None
    assert emb.shape == (1, 8)


def test_apply_policy_embedding_overrides_sets_ablation_flags():
    module = load_module()
    policy = SimpleNamespace(
        config=SimpleNamespace(
            predict_response=False,
            constant_image_inputs=False,
            zero_state_inputs=False,
        )
    )

    module.apply_policy_embedding_overrides(
        policy,
        force_predict_response=True,
        constant_image_inputs=True,
        zero_state_inputs=True,
    )

    assert policy.config.predict_response is True
    assert policy.config.constant_image_inputs is True
    assert policy.config.zero_state_inputs is True


def test_normalize_batch_for_embedding_skips_state_stats_when_zero_state_enabled():
    module = load_module()

    class FakePolicy:
        def __init__(self):
            self.config = SimpleNamespace(zero_state_inputs=True)
            self.seen_state_during_normalize = False

        def normalize_inputs(self, batch):
            self.seen_state_during_normalize = "state" in batch
            if self.seen_state_during_normalize:
                raise AssertionError("state should be removed before normalization")
            return dict(batch)

    policy = FakePolicy()
    batch = {
        "state": torch.ones(2, 3),
        "camera0": torch.zeros(2, 3, 4, 4),
    }

    normalized = module.normalize_batch_for_embedding(policy, batch)

    assert policy.seen_state_during_normalize is False
    assert torch.equal(normalized["state"], torch.zeros(2, 3))
