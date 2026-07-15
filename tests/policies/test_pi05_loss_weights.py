import json
from pathlib import Path

import pytest
import torch

from opentau.policies.pi05 import modeling_pi05
from opentau.policies.pi05.configuration_pi05 import PI05Config
from opentau.policies.pi05.modeling_pi05 import (
    _apply_action_representation,
    _apply_pi05_input_ablations,
    _combine_pi05_ce_losses,
    _compute_embedding_alignment_loss,
    _discrete_action_token_span,
    _invert_action_representation,
    _matrix_to_rotation_6d,
    _maybe_constant_image,
    _response_ce_output_slice,
)
from opentau.policies.utils import PerSampleLoss


def test_fast_action_ce_weight_defaults_to_action_plus_response_ce():
    cfg = PI05Config()

    ce_loss = _combine_pi05_ce_losses(
        cfg,
        discrete_action_ce_loss=torch.tensor(3.0),
        response_ce_loss=torch.tensor(2.0),
    )

    assert ce_loss.item() == 5.0


def test_fast_action_ce_weight_zero_keeps_only_response_ce():
    cfg = PI05Config(fast_action_ce_weight=0.0)

    ce_loss = _combine_pi05_ce_losses(
        cfg,
        discrete_action_ce_loss=torch.tensor(3.0),
        response_ce_loss=torch.tensor(2.0),
    )

    assert ce_loss.item() == 2.0


def test_zero_fast_action_weight_drops_discrete_tokens_from_per_sample_ce():
    combine = getattr(modeling_pi05, "_combine_pi05_ce_per_sample", None)
    assert combine is not None
    cfg = PI05Config(fast_action_ce_weight=0.0)
    discrete = PerSampleLoss(sum=torch.tensor([6.0]), count=torch.tensor([3.0]))
    response = PerSampleLoss(sum=torch.tensor([4.0]), count=torch.tensor([2.0]))

    combined = combine(cfg, discrete, response, batch_size=1, device=torch.device("cpu"))

    torch.testing.assert_close(combined.sum, torch.tensor([4.0]))
    torch.testing.assert_close(combined.count, torch.tensor([2.0]))


def test_embedding_alignment_weight_defaults_to_zero():
    cfg = PI05Config()

    assert cfg.embedding_alignment_weight == 0.0


def test_embedding_alignment_source_defaults_to_unique_dataset_tag():
    cfg = PI05Config()

    assert cfg.embedding_alignment_source_key == "dataset_repo_id"


def test_response_alignment_config_uses_unique_dataset_tag():
    config_path = (
        Path(__file__).parents[2]
        / "configs/ph2d/train_ph2d_pick_cube_manual_subtask_20ep_response_align_pi05.json"
    )
    config = json.loads(config_path.read_text())

    assert config["policy"]["embedding_alignment_source_key"] == "dataset_repo_id"


def test_embedding_alignment_loss_matches_same_response_across_sources():
    cfg = PI05Config(embedding_alignment_weight=2.0)
    prefix_out = torch.tensor(
        [
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0]],
        ]
    )
    prefix_pad_masks = torch.ones(4, 2, dtype=torch.bool)
    source_labels = torch.tensor([0, 1, 0, 1])
    response_labels = ["approach", "approach", "lift", "lift"]

    loss = _compute_embedding_alignment_loss(
        prefix_out,
        prefix_pad_masks,
        source_labels=source_labels,
        group_labels=response_labels,
        config=cfg,
    )

    # "approach" centroids are orthogonal: 1 - cos = 1.
    # "lift" centroids are identical: 1 - cos = 0.
    # Mean over the two matched response groups, then internal weight 2.0.
    assert loss.item() == pytest.approx(1.0)


def test_disabling_discrete_action_prefix_requires_zero_fast_action_ce_weight():
    with pytest.raises(ValueError, match="fast_action_ce_weight must be 0.0"):
        PI05Config(include_discrete_actions_in_prefix=False, fast_action_ce_weight=1.0)


def test_action_representation_rejects_unknown_mode():
    with pytest.raises(ValueError, match="action_representation must be"):
        PI05Config(action_representation="relative")


def test_discrete_action_token_span_is_zero_when_action_prefix_is_disabled():
    cfg = PI05Config(include_discrete_actions_in_prefix=False, fast_action_ce_weight=0.0)

    assert _discrete_action_token_span(cfg, discrete_actions=None) == 0


def test_response_ce_slice_handles_missing_discrete_action_prefix():
    cfg = PI05Config(
        include_discrete_actions_in_prefix=False,
        fast_action_ce_weight=0.0,
        response_max_length=5,
    )

    assert _response_ce_output_slice(cfg, discrete_actions=None) == slice(-5, -1)


def test_zero_state_input_ablation_replaces_state_without_mutating_original_batch():
    cfg = PI05Config(zero_state_inputs=True)
    original_state = torch.tensor([[1.0, -2.0, 3.0]])
    batch = {"state": original_state}

    ablated = _apply_pi05_input_ablations(cfg, batch)

    assert torch.equal(ablated["state"], torch.zeros_like(original_state))
    assert torch.equal(batch["state"], original_state)


def test_constant_image_ablation_sets_neutral_pixel_value_before_siglip_normalization():
    cfg = PI05Config(constant_image_inputs=True)
    img = torch.tensor([[[[0.0, 1.0], [0.25, 0.75]]]])

    ablated = _maybe_constant_image(cfg, img)

    assert torch.equal(ablated, torch.full_like(img, 0.5))
    assert not torch.equal(img, ablated)


def test_action_representation_absolute_keeps_actions_unchanged():
    cfg = PI05Config(action_representation="absolute")
    actions = torch.tensor([[[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]]])
    state = torch.tensor([[1.0, 2.0, 3.0]])
    batch = {"actions": actions, "state": state}

    transformed = _apply_action_representation(cfg, batch)

    assert torch.equal(transformed["actions"], actions)
    assert torch.equal(batch["actions"], actions)


def test_action_representation_delta_subtracts_current_state_from_entire_action_chunk():
    cfg = PI05Config(action_representation="delta", action_delta_mask=[True, False, True])
    actions = torch.tensor([[[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]]])
    state = torch.tensor([[1.0, 2.0, 3.0]])
    batch = {"actions": actions, "state": state}

    transformed = _apply_action_representation(cfg, batch)

    expected = torch.tensor([[[1.0, 4.0, 3.0], [2.0, 5.0, 4.0]]])
    assert torch.equal(transformed["actions"], expected)
    assert torch.equal(batch["actions"], actions)


def test_action_representation_delta_uses_pre_dropout_state_when_available():
    cfg = PI05Config(action_representation="delta")
    actions = torch.tensor([[[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]]])
    dropped_state = torch.zeros((1, 3))
    state_for_action_delta = torch.tensor([[1.0, 2.0, 3.0]])
    batch = {
        "actions": actions,
        "state": dropped_state,
        "state_for_action_delta": state_for_action_delta,
    }

    transformed = _apply_action_representation(cfg, batch)

    expected = torch.tensor([[[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]])
    assert torch.equal(transformed["actions"], expected)


def test_action_representation_delta_inversion_restores_absolute_action_chunk():
    cfg = PI05Config(action_representation="delta", action_delta_mask=[True, False, True])
    delta_actions = torch.tensor([[[1.0, 4.0, 3.0], [2.0, 5.0, 4.0]]])
    state = torch.tensor([[1.0, 2.0, 3.0]])

    restored = _invert_action_representation(cfg, {"state": state}, delta_actions)

    expected = torch.tensor([[[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]]])
    assert torch.equal(restored, expected)
    assert torch.equal(delta_actions, torch.tensor([[[1.0, 4.0, 3.0], [2.0, 5.0, 4.0]]]))


def test_action_representation_ee_delta_uses_world_xyz_delta_and_relative_rot6d():
    cfg = PI05Config(action_representation="ee_delta", action_delta_pose_slices=[[0, 9]])
    r_state = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r_delta = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    r_action = r_state @ r_delta
    p_state = torch.tensor([1.0, 2.0, 3.0])
    world_delta = torch.tensor([1.0, 0.0, 0.0])
    p_action = p_state + world_delta

    state_pose = torch.cat([p_state, _matrix_to_rotation_6d(r_state), torch.tensor([0.2])])
    action_pose = torch.cat([p_action, _matrix_to_rotation_6d(r_action), torch.tensor([0.7])])
    batch = {
        "state": state_pose.unsqueeze(0),
        "actions": action_pose.reshape(1, 1, -1),
    }

    transformed = _apply_action_representation(cfg, batch)

    expected_pose = torch.cat([world_delta, _matrix_to_rotation_6d(r_delta), torch.tensor([0.7])])
    torch.testing.assert_close(transformed["actions"], expected_pose.reshape(1, 1, -1))
    torch.testing.assert_close(batch["actions"], action_pose.reshape(1, 1, -1))


def test_action_representation_ee_delta_uses_pre_dropout_state_when_available():
    cfg = PI05Config(action_representation="ee_delta", action_delta_pose_slices=[[0, 9]])
    state_pose = torch.tensor([[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    dropped_state = torch.zeros_like(state_pose)
    action_pose = torch.tensor([[[2.0, 4.0, 6.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]])
    batch = {
        "state": dropped_state,
        "state_for_action_delta": state_pose,
        "actions": action_pose,
    }

    transformed = _apply_action_representation(cfg, batch)

    expected = torch.tensor([[[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]])
    torch.testing.assert_close(transformed["actions"], expected)


def test_action_representation_ee_delta_inversion_restores_absolute_pose_from_world_xyz_delta():
    cfg = PI05Config(action_representation="ee_delta", action_delta_pose_slices=[[0, 9]])
    r_state = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r_delta = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    r_action = r_state @ r_delta
    p_state = torch.tensor([1.0, 2.0, 3.0])
    world_delta = torch.tensor([1.0, 0.0, 0.0])
    p_action = p_state + world_delta

    state_pose = torch.cat([p_state, _matrix_to_rotation_6d(r_state), torch.tensor([0.2])])
    delta_pose = torch.cat([world_delta, _matrix_to_rotation_6d(r_delta), torch.tensor([0.7])])

    restored = _invert_action_representation(
        cfg,
        {"state": state_pose.unsqueeze(0)},
        delta_pose.reshape(1, 1, -1),
    )

    expected_pose = torch.cat([p_action, _matrix_to_rotation_6d(r_action), torch.tensor([0.7])])
    torch.testing.assert_close(restored, expected_pose.reshape(1, 1, -1))
