import torch

from claude.research.spectral_flow_matching_toy import (
    DCT1D,
    VelocityMLP,
    generate_spectral_toy_dataset,
    make_hard_piecewise_path,
    split_low_high,
    write_pairwise_plots_from_samples,
)


def test_dct_round_trip_reconstructs_sequence():
    dct = DCT1D(length=16)
    x = torch.randn(3, 16, 2)

    coeffs = dct.dct(x)
    reconstructed = dct.idct(coeffs)

    torch.testing.assert_close(reconstructed, x, rtol=1e-5, atol=1e-5)


def test_toy_dataset_has_noisy_human_high_frequency_and_shared_low_frequency():
    dataset = generate_spectral_toy_dataset(
        n_human=256,
        n_robot=256,
        horizon=32,
        action_dim=2,
        low_dim=8,
        num_modes=4,
        seed=0,
    )
    human_high = dataset.human_coeffs[:, 8:, :]
    robot_high = dataset.robot_coeffs[:, 8:, :]
    human_low = dataset.human_coeffs[:, :8, :]
    robot_low = dataset.robot_coeffs[:, :8, :]

    assert torch.mean(human_high.square()) > torch.mean(robot_high.square()) * 4.0
    assert torch.mean((human_low.mean(dim=0) - robot_low.mean(dim=0)).square()) < 0.05


def test_hard_piecewise_path_freezes_inactive_frequency_block():
    x0 = torch.zeros(2, 10, 1)
    x1 = torch.ones(2, 10, 1)
    low_dim = 4

    early = make_hard_piecewise_path(x0=x0, x1=x1, t=torch.tensor([0.25, 0.25]), low_dim=low_dim)
    late = make_hard_piecewise_path(x0=x0, x1=x1, t=torch.tensor([0.75, 0.75]), low_dim=low_dim)
    early_low, early_high = split_low_high(early.dx_t, low_dim)
    late_low, late_high = split_low_high(late.dx_t, low_dim)

    assert torch.all(early_low == 2.0)
    assert torch.all(early_high == 0.0)
    assert torch.all(late_low == 0.0)
    assert torch.all(late_high == 2.0)
    assert torch.all(early.x_t[:, :low_dim] == 0.5)
    assert torch.all(early.x_t[:, low_dim:] == 0.0)
    assert torch.all(late.x_t[:, :low_dim] == 1.0)
    assert torch.all(late.x_t[:, low_dim:] == 0.5)


def test_write_pairwise_plots_from_samples_creates_per_variant_files(tmp_path):
    samples_path = tmp_path / "samples.pt"
    payload = {
        "robot_actions": torch.randn(4, 8, 2),
        "human_actions": torch.randn(4, 8, 2),
        "robot_coeffs": torch.randn(4, 8, 2),
        "human_coeffs": torch.randn(4, 8, 2),
        "generated_actions": {"toy_variant": torch.randn(4, 8, 2)},
        "generated_coeffs": {"toy_variant": torch.randn(4, 8, 2)},
    }
    torch.save(payload, samples_path)

    written = write_pairwise_plots_from_samples(samples_path, tmp_path, low_dim=3)

    assert len(written) == 2
    assert (tmp_path / "plots" / "pairwise_trajectories" / "toy_variant.png").is_file()
    assert (tmp_path / "plots" / "pairwise_spectra" / "toy_variant.png").is_file()


def test_velocity_mlp_condition_changes_prediction_shape_safely():
    model = VelocityMLP(horizon=8, action_dim=2, hidden_dim=32, time_dim=16, num_modes=4)
    x = torch.randn(5, 8, 2)
    t = torch.rand(5)
    mode = torch.tensor([0, 1, 2, 3, 0])

    pred = model(x, t, mode)

    assert pred.shape == x.shape
