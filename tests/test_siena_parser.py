from silent_failures.data.siena_parser import parse_siena_seizure_list, _clock_to_seconds

# NOTE: this text is a representative example matching the *assumed*
# Siena format documented in siena_parser.py -- not copied from a real
# downloaded file (no live access during design phase). These tests
# confirm the parser behaves correctly ON THAT ASSUMED FORMAT; they do
# NOT confirm the assumed format matches the real dataset. See the
# module docstring for the required Week 2 verification step.
ASSUMED_FORMAT_EXAMPLE = """
File name: PN00-1.edf
Registration start time: 20.35.00
Registration end time: 21.34.00
Seizure start time: 20.44.42
Seizure end time: 20.46.30

File name: PN00-2.edf
Registration start time: 08.00.00
Registration end time: 09.00.00
"""


def test_parses_seizure_interval_relative_to_registration_start():
    result = parse_siena_seizure_list(ASSUMED_FORMAT_EXAMPLE)
    starts, ends = result["PN00-1.edf"][0]
    # 20.44.42 - 20.35.00 = 9 min 42 s = 582 s
    assert abs(starts - 582.0) < 1e-6
    # 20.46.30 - 20.35.00 = 11 min 30 s = 690 s
    assert abs(ends - 690.0) < 1e-6


def test_file_with_no_seizure_returns_empty_list():
    result = parse_siena_seizure_list(ASSUMED_FORMAT_EXAMPLE)
    assert result["PN00-2.edf"] == []


def test_clock_to_seconds_handles_dot_separator():
    assert _clock_to_seconds("01.02.03") == 1 * 3600 + 2 * 60 + 3


def test_clock_to_seconds_handles_colon_separator():
    assert _clock_to_seconds("01:02:03") == 1 * 3600 + 2 * 60 + 3


def test_clock_to_seconds_rejects_malformed_input():
    try:
        _clock_to_seconds("not-a-time")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_raises_on_apparent_midnight_rollover():
    text = """
File name: PN99-1.edf
Registration start time: 23.50.00
Seizure start time: 00.05.00
Seizure end time: 00.06.00
"""
    try:
        parse_siena_seizure_list(text)
        raised = False
    except ValueError:
        raised = True
    assert raised
