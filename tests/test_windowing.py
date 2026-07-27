import numpy as np

from silent_failures.data.windowing import make_windows, label_windows


def test_make_windows_non_overlapping_shape():
    signal = np.zeros((16, 256 * 100))  # 16 channels, 100 s @ 256 Hz
    windows = make_windows(signal, sample_rate=256, window_seconds=10.0, stride_seconds=10.0)
    assert windows.shape == (10, 16, 2560)


def test_make_windows_overlapping_shape():
    signal = np.zeros((4, 256 * 20))  # 4 channels, 20 s @ 256 Hz
    windows = make_windows(signal, sample_rate=256, window_seconds=10.0, stride_seconds=5.0)
    # starts at 0s, 5s, 10s -> 3 windows fit fully within 20s
    assert windows.shape == (3, 4, 2560)


def test_make_windows_never_zero_pads_trailing_samples():
    signal = np.arange(4 * 25).reshape(4, 25).astype(float)  # 4 ch, 25 samples @ 1 Hz
    windows = make_windows(signal, sample_rate=1.0, window_seconds=10.0, stride_seconds=10.0)
    # 25 samples / 10s windows -> only 2 full windows (0-10, 10-20); 20-25 dropped
    assert windows.shape[0] == 2


def test_make_windows_rejects_wrong_ndim():
    signal = np.zeros(100)
    try:
        make_windows(signal, sample_rate=256, window_seconds=1.0, stride_seconds=1.0)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_label_windows_marks_seizure_overlap_above_threshold():
    # 5 windows of 10s each, non-overlapping
    labels = label_windows(
        n_windows=5,
        sample_rate=256,
        window_seconds=10.0,
        stride_seconds=10.0,
        seizure_intervals_seconds=[(22.0, 33.0)],  # overlaps windows 2 (20-30) and 3 (30-40)
        overlap_threshold=0.5,
    )
    # window 2 (20-30s): overlap = 30-22=8s -> 8/10=0.8 > 0.5 -> seizure
    # window 3 (30-40s): overlap = 33-30=3s -> 3/10=0.3 <= 0.5 -> non-seizure
    assert labels.tolist() == [0, 0, 1, 0, 0]


def test_label_windows_all_zero_when_no_seizures():
    labels = label_windows(
        n_windows=4,
        sample_rate=256,
        window_seconds=10.0,
        stride_seconds=10.0,
        seizure_intervals_seconds=[],
    )
    assert labels.sum() == 0
