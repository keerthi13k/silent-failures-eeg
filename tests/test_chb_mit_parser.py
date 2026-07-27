from silent_failures.data.chb_mit_parser import parse_chb_mit_summary

# Representative excerpt matching the publicly documented CHB-MIT
# summary file format (unnumbered single-seizure style).
UNNUMBERED_EXAMPLE = """
Data Sampling Rate: 256 Hz
Channels in EDF Files:
Channel 1: FP1-F7

File Name: chb01_01.edf
File Start Time: 11:42:54
File End Time: 12:42:54
Number of Seizures in File: 0

File Name: chb01_03.edf
File Start Time: 13:43:04
File End Time: 14:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_04.edf
File Start Time: 14:43:12
File End Time: 15:43:12
Number of Seizures in File: 0
"""

# Representative excerpt matching the numbered multi-seizure style
# used by later patients in the original release.
NUMBERED_EXAMPLE = """
File Name: chb21_19.edf
File Start Time: 10:00:00
File End Time: 11:00:00
Number of Seizures in File: 2
Seizure 1 Start Time: 100 seconds
Seizure 1 End Time: 140 seconds
Seizure 2 Start Time: 900 seconds
Seizure 2 End Time: 950 seconds
"""


def test_parses_zero_seizure_file():
    result = parse_chb_mit_summary(UNNUMBERED_EXAMPLE)
    assert result["chb01_01.edf"] == []


def test_parses_single_unnumbered_seizure():
    result = parse_chb_mit_summary(UNNUMBERED_EXAMPLE)
    assert result["chb01_03.edf"] == [(2996.0, 3036.0)]


def test_parses_second_zero_seizure_file_after_a_seizure_file():
    result = parse_chb_mit_summary(UNNUMBERED_EXAMPLE)
    assert result["chb01_04.edf"] == []


def test_parses_multiple_numbered_seizures_in_one_file():
    result = parse_chb_mit_summary(NUMBERED_EXAMPLE)
    assert result["chb21_19.edf"] == [(100.0, 140.0), (900.0, 950.0)]


def test_returns_empty_dict_for_text_with_no_file_blocks():
    result = parse_chb_mit_summary("Data Sampling Rate: 256 Hz\n")
    assert result == {}


def test_all_filenames_present_as_keys():
    result = parse_chb_mit_summary(UNNUMBERED_EXAMPLE)
    assert set(result.keys()) == {"chb01_01.edf", "chb01_03.edf", "chb01_04.edf"}
