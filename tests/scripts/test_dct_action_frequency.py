import numpy as np
import pandas as pd

from claude.ph2d.analyze_dct_action_frequency import _band_slices, _dct_time, _idct_time, _mean_band_energy


def test_dct_time_round_trip_reconstructs_input():
    rng = np.random.default_rng(0)
    array = rng.normal(size=(7, 50, 20))

    coeffs = _dct_time(array)
    reconstructed = _idct_time(coeffs)

    np.testing.assert_allclose(reconstructed, array, rtol=1e-10, atol=1e-10)


def test_band_slices_cover_all_frequencies_once():
    bands = _band_slices(chunk_size=50, low_cutoff=5, mid_cutoff=15)

    assert list(bands) == ["dc", "low", "mid", "high"]
    covered = []
    for band_slice in bands.values():
        covered.extend(range(band_slice.start, band_slice.stop))

    assert covered == list(range(50))


def test_mean_band_energy_is_finite_and_non_negative():
    coeffs = np.zeros((3, 50, 2), dtype=np.float64)
    coeffs[:, 0, :] = 2.0
    coeffs[:, 10, :] = 3.0
    bands = _band_slices(chunk_size=50, low_cutoff=5, mid_cutoff=15)

    energy = _mean_band_energy(coeffs, bands)

    assert set(energy) == {"dc", "low", "mid", "high"}
    assert energy["dc"] > 0
    assert energy["mid"] > 0
    assert energy["low"] == 0
    assert energy["high"] == 0
    assert all(np.isfinite(value) and value >= 0 for value in energy.values())


def test_extended_band_slices_include_dc_low_without_changing_base_bands():
    from claude.ph2d.analyze_dct_action_frequency import _extended_band_slices

    bands = _extended_band_slices(chunk_size=50, low_cutoff=5, mid_cutoff=15)

    assert bands["dc"] == slice(0, 1)
    assert bands["low_ac"] == slice(1, 6)
    assert bands["dc_low"] == slice(0, 6)
    assert bands["mid"] == slice(6, 16)
    assert bands["high"] == slice(16, 50)


def test_prefix_reconstruction_errors_are_monotonic_non_increasing():
    from claude.ph2d.analyze_dct_action_frequency import _prefix_reconstruction_errors

    rng = np.random.default_rng(1)
    chunks = rng.normal(size=(4, 50, 3))
    coeffs = _dct_time(chunks)

    errors = _prefix_reconstruction_errors(chunks, coeffs, prefix_counts=[1, 2, 4, 50])

    assert list(errors) == [1, 2, 4, 50]
    assert errors[1] >= errors[2] >= errors[4] >= errors[50]
    assert errors[50] < 1e-12


def test_group_feature_matrix_flattens_selected_dims_and_band():
    from claude.ph2d.analyze_dct_action_frequency import _group_feature_matrix

    coeffs = np.arange(2 * 50 * 20, dtype=np.float64).reshape(2, 50, 20)

    features = _group_feature_matrix(coeffs, band_slice=slice(1, 6), group_slice=slice(10, 13))

    assert features.shape == (2, 5 * 3)
    np.testing.assert_array_equal(features[0], coeffs[0, 1:6, 10:13].reshape(-1))


def test_tsne_frequency_bands_cover_dct_coefficients_once():
    from claude.ph2d.visualize_dct_action_tsne import _make_frequency_bands

    bands = _make_frequency_bands(chunk_size=50, boundaries=[1, 4, 8, 16, 32])

    assert list(bands) == ["dc", "very_low", "low", "mid", "mid_high", "high"]
    covered = []
    for band_slice in bands.values():
        covered.extend(range(band_slice.start, band_slice.stop))
    assert covered == list(range(50))


def test_balanced_source_response_indices_keep_both_sources():
    from claude.ph2d.visualize_dct_action_tsne import _balanced_source_response_indices

    meta = pd.DataFrame(
        {
            "source": ["human"] * 6 + ["robot"] * 6,
            "response": ["pick"] * 3 + ["pour"] * 3 + ["pick"] * 3 + ["pour"] * 3,
        }
    )

    indices = _balanced_source_response_indices(meta, max_rows=8, rng=np.random.default_rng(0))
    sampled = meta.iloc[indices]

    assert len(indices) == 8
    assert set(sampled["source"]) == {"human", "robot"}
    assert set(sampled["response"]) == {"pick", "pour"}
