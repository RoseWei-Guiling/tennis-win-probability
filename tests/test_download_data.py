"""Offline tests for the download selection rules and integrity check."""

from __future__ import annotations

import hashlib
import subprocess

import pytest

from src.download_data import RemoteFile, Selection, git_blob_sha, select_files

TREE = [
    RemoteFile(p, 1, "x")
    for p in [
        "LICENSE",
        "atp/UPSTREAM_README.md",
        "atp/matches_data_dictionary.txt",
        "atp/atp_matches_1990.csv",
        "atp/atp_matches_1991.csv",
        "atp/atp_matches_2026.csv",
        "atp/atp_matches_futures_2019.csv",
        "atp/atp_matches_qual_chall_2019.csv",
        "atp/atp_matches_doubles_2019.csv",
        "atp/atp_matches_amateur.csv",
        "atp/atp_players.csv",
        "atp/atp_rankings_10s.csv",
        "wta/wta_matches_2019.csv",
        "wta/wta_matches_qual_itf_2019.csv",
        "wta/wta_players.csv",
        "slam_pointbypoint/data_dictionary.txt",
        "slam_pointbypoint/2019-wimbledon-matches.csv",
        "slam_pointbypoint/2019-wimbledon-points.csv",
        "slam_pointbypoint/2019-wimbledon-points-doubles.csv",
        "slam_pointbypoint/2019-wimbledon-matches-mixed.csv",
    ]
]


def paths(sel: Selection) -> set[str]:
    return {f.path for f in select_files(TREE, sel)}


def test_default_selection_is_tour_level_singles_only() -> None:
    got = paths(Selection())
    assert got == {
        "atp/UPSTREAM_README.md",
        "atp/matches_data_dictionary.txt",
        "atp/atp_matches_1991.csv",
        "atp/atp_matches_2026.csv",
        "atp/atp_players.csv",
        "wta/wta_matches_2019.csv",
        "wta/wta_players.csv",
        "slam_pointbypoint/data_dictionary.txt",
        "slam_pointbypoint/2019-wimbledon-matches.csv",
        "slam_pointbypoint/2019-wimbledon-points.csv",
    }


@pytest.mark.parametrize(
    "excluded",
    [
        "atp/atp_matches_futures_2019.csv",
        "atp/atp_matches_qual_chall_2019.csv",
        "atp/atp_matches_doubles_2019.csv",
        "atp/atp_matches_amateur.csv",
        "wta/wta_matches_qual_itf_2019.csv",
        "slam_pointbypoint/2019-wimbledon-points-doubles.csv",
        "slam_pointbypoint/2019-wimbledon-matches-mixed.csv",
        "LICENSE",
    ],
)
def test_non_tour_and_doubles_files_are_excluded(excluded: str) -> None:
    assert excluded not in paths(Selection())


def test_year_range_and_tour_filters() -> None:
    got = paths(Selection(tours=("atp",), start_year=2019, end_year=2019, pointbypoint=False))
    assert got == {
        "atp/UPSTREAM_README.md",
        "atp/matches_data_dictionary.txt",
        "atp/atp_players.csv",
    }
    got = paths(Selection(tours=("wta",), start_year=2019, end_year=2019))
    assert "wta/wta_matches_2019.csv" in got
    assert not any(p.startswith("atp/") for p in got)


def test_rankings_are_opt_in() -> None:
    assert "atp/atp_rankings_10s.csv" not in paths(Selection())
    assert "atp/atp_rankings_10s.csv" in paths(Selection(rankings=True))


def test_git_blob_sha_matches_git(tmp_path) -> None:
    data = b"winner_id,loser_id\n1,2\n"
    f = tmp_path / "x.csv"
    f.write_bytes(data)
    expected = subprocess.run(
        ["git", "hash-object", str(f)], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert git_blob_sha(data) == expected
    assert git_blob_sha(data) != hashlib.sha1(data).hexdigest()
