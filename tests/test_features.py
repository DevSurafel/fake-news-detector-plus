import math

from fake_news.utils.features import compute_bin_idx
from fake_news.utils.features import normalize_and_clean
from fake_news.utils.features import normalize_and_clean_counts
from fake_news.utils.features import normalize_and_clean_party_affiliations
from fake_news.utils.features import normalize_and_clean_speaker_title
from fake_news.utils.features import normalize_and_clean_state_info
from fake_news.utils.features import normalize_labels


def test_compute_bin_idx():
    bins = [0, 4, 10, 12]
    assert compute_bin_idx(0, bins) == 0
    assert compute_bin_idx(3, bins) == 1
    assert compute_bin_idx(4, bins) == 1
    assert compute_bin_idx(12, bins) == 3


def test_normalize_labels():
    datapoints = [
        {"label": "pants-fire", "ignored_field": "blah"},
        {"label": "barely-true"},
        {"label": "false"},
        {"label": "true"},
        {"label": "half-true"},
        {"label": "mostly-true"}
    ]
    
    expected_converted_datapoints = [
        {"label": False, "ignored_field": "blah"},
        {"label": False},
        {"label": False},
        {"label": True},
        {"label": True},
        {"label": True}
    ]
    
    assert normalize_labels(datapoints) == expected_converted_datapoints


def test_normalize_speaker_title():
    datapoints = [
        {"speaker_title": "mr-president ", "ignored_label": "true"},
        {"speaker_title": "  U. S. CONGRESSMAN"}
    ]
    
    expected_converted_datapoints = [
        {"speaker_title": "mr president", "ignored_label": "true"},
        {"speaker_title": "u.s. congressman"}
    ]
    
    assert normalize_and_clean_speaker_title(datapoints) == expected_converted_datapoints


def test_normalize_party_affiliations():
    datapoints = [
        {"party_affiliation": "democrat", "ignored_label": "true"},
        {"party_affiliation": "boston tea"}
    ]
    
    expected_converted_datapoints = [
        {"party_affiliation": "democrat", "ignored_label": "true"},
        {"party_affiliation": "none"}
    ]
    
    assert normalize_and_clean_party_affiliations(datapoints) == expected_converted_datapoints


def test_normalize_state_info():
    datapoints = [
        {"state_info": " Virgina ", "ignored_label": "true"},
        {"state_info": " TEX "}
    ]
    
    expected_converted_datapoints = [
        {"state_info": "virginia", "ignored_label": "true"},
        {"state_info": "texas"}
    ]
    
    assert normalize_and_clean_state_info(datapoints) == expected_converted_datapoints


def test_normalize_counts():
    datapoints = [
        {"barely_true_count": "23.0", "ignored_label": "true"},
        {"false_count": "1.0"}
    ]
    
    expected_converted_datapoints = [
        {"barely_true_count": 23, "ignored_label": "true"},
        {"false_count": 1}
    ]
    
    assert normalize_and_clean_counts(datapoints) == expected_converted_datapoints


def test_compute_bin_idx_handles_missing_and_overflow():
    bins = [0, 4, 10, 12]
    assert compute_bin_idx(float("nan"), bins) is None
    assert compute_bin_idx(13, bins) is None


def test_normalize_labels_is_case_and_whitespace_insensitive():
    datapoints = [{"label": " TRUE "}, {"label": "Pants-Fire"}]
    assert normalize_labels(datapoints) == [{"label": True}, {"label": False}]


def test_normalize_counts_empty_values_become_nan():
    normalized = normalize_and_clean_counts([{"false_count": "", "half_true_count": None}])
    assert math.isnan(normalized[0]["false_count"])
    assert math.isnan(normalized[0]["half_true_count"])


def test_normalize_missing_title_and_state():
    assert normalize_and_clean_speaker_title([{"speaker_title": None}]) == [{"speaker_title": ""}]
    assert normalize_and_clean_state_info([{"state_info": None}]) == [{"state_info": ""}]


def test_normalization_does_not_mutate_input():
    datapoints = [{"label": "true", "speaker_title": "Retired", "state_info": "Tex",
                   "party_affiliation": "unknown", "false_count": "2"}]
    snapshot = [dict(d) for d in datapoints]
    normalize_and_clean(datapoints)
    assert datapoints == snapshot
