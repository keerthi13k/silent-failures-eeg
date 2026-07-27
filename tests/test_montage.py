import numpy as np

from silent_failures.data.montage import (
    STANDARD_BIPOLAR_PAIRS,
    bipolar_channel_names,
    monopolar_to_bipolar,
    get_common_channels,
)


def test_monopolar_to_bipolar_computes_correct_difference():
    # 3 electrodes, 5 samples each, simple synthetic values
    channel_names = ["FP1", "F7", "T7"]
    signal = np.array([
        [10.0, 11.0, 12.0, 13.0, 14.0],   # FP1
        [1.0, 1.0, 1.0, 1.0, 1.0],        # F7
        [0.0, 0.0, 0.0, 0.0, 0.0],        # T7
    ])
    pairs = [("FP1", "F7"), ("F7", "T7")]
    bipolar, names = monopolar_to_bipolar(signal, channel_names, pairs=pairs)

    assert names == ["FP1-F7", "F7-T7"]
    np.testing.assert_allclose(bipolar[0], signal[0] - signal[1])
    np.testing.assert_allclose(bipolar[1], signal[1] - signal[2])


def test_monopolar_to_bipolar_is_case_insensitive():
    channel_names = ["fp1", "f7"]
    signal = np.ones((2, 4))
    bipolar, names = monopolar_to_bipolar(signal, channel_names, pairs=[("FP1", "F7")])
    assert names == ["FP1-F7"]
    assert bipolar.shape == (1, 4)


def test_monopolar_to_bipolar_skips_pairs_with_missing_electrodes():
    channel_names = ["FP1", "F7"]  # missing T7, P7
    signal = np.ones((2, 4))
    pairs = [("FP1", "F7"), ("T7", "P7")]
    bipolar, names = monopolar_to_bipolar(signal, channel_names, pairs=pairs)
    assert names == ["FP1-F7"]   # T7-P7 silently skipped, not zero-filled
    assert bipolar.shape == (1, 4)


def test_monopolar_to_bipolar_returns_empty_when_nothing_available():
    channel_names = ["X1", "X2"]
    signal = np.ones((2, 4))
    bipolar, names = monopolar_to_bipolar(signal, channel_names, pairs=[("FP1", "F7")])
    assert names == []
    assert bipolar.shape == (0, 4)


def test_bipolar_channel_names_matches_standard_pairs_length():
    assert len(bipolar_channel_names()) == len(STANDARD_BIPOLAR_PAIRS)
    assert bipolar_channel_names()[0] == "FP1-F7"


def test_get_common_channels_intersection_and_order():
    a = ["FP1-F7", "F7-T7", "T7-P7"]
    b = ["T7-P7", "FP1-F7", "SOMETHING-ELSE"]
    common = get_common_channels(a, b)
    # order follows STANDARD_BIPOLAR_PAIRS canonical order, not input order
    assert common == ["FP1-F7", "T7-P7"]


def test_get_common_channels_empty_when_no_overlap():
    assert get_common_channels(["FP1-F7"], ["F7-T7"]) == []
