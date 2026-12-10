"""Download the raw tennis data into ``data/raw/``.

Source: the Jeff Sackmann Tennis Data Archive
(https://github.com/Aneeshers/tennis-sackmann-archive), an archival mirror of
Sackmann's ``tennis_atp``, ``tennis_wta`` and ``tennis_slam_pointbypoint``
repositories. Data licence: CC BY-NC-SA 4.0, compiled by Jeff Sackmann.

Design choices:

* **Pinned commit.** Files are fetched from one fixed commit (``ARCHIVE_REF``),
  not ``main``, so every clone of this project models the same data.
* **Integrity check.** One call to the GitHub tree API lists every file with
  its git blob hash; each download is checked against that hash before it is
  kept. A truncated or altered file fails loudly instead of corrupting results.
* **Only what the models need.** By default: tour-level singles match files
  (``{tour}_matches_{year}.csv``), the player tables, and Grand Slam singles
  point-by-point files. Futures, challengers, qualifying, doubles and the large
  rankings files are left out (match files already carry each player's ranking
  at the time of the match); ``--rankings`` adds the rankings files.

Usage::

    python -m src.download_data                      # default selection
    python -m src.download_data --dry-run            # list files and total size
    python -m src.download_data --tours atp --start-year 2000 --no-pbp
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ARCHIVE_REPO = "Aneeshers/tennis-sackmann-archive"
# Commit of 2026-06-25 ("Archive of Jeff Sackmann tennis datasets"). Bump deliberately.
ARCHIVE_REF = "83733587353df8a41f2fd4f516147d5aa83f5a8d"

TREE_URL = f"https://api.github.com/repos/{ARCHIVE_REPO}/git/trees/{ARCHIVE_REF}?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/{ARCHIVE_REPO}/{ARCHIVE_REF}/{{path}}"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = PROJECT_ROOT / "data" / "raw"

# 1991 is the first season with serve statistics in the ATP files; earlier
# seasons add little for this project and would only lengthen the Elo burn-in.
DEFAULT_START_YEAR = 1991
DEFAULT_END_YEAR = 2026

TOURS = ("atp", "wta")

_MATCHES_RE = re.compile(r"^(atp|wta)/\1_matches_(\d{4})\.csv$")
_PLAYERS_RE = re.compile(r"^(atp|wta)/\1_players\.csv$")
_RANKINGS_RE = re.compile(r"^(atp|wta)/\1_rankings_[\w]+\.csv$")
# Singles only: doubles and mixed files carry a "-doubles"/"-mixed" suffix.
_PBP_RE = re.compile(r"^slam_pointbypoint/(\d{4})-[a-z]+-(matches|points)\.csv$")
_DOCS = {
    "atp/matches_data_dictionary.txt",
    "atp/UPSTREAM_README.md",
    "wta/UPSTREAM_README.md",
    "slam_pointbypoint/data_dictionary.txt",
    "slam_pointbypoint/UPSTREAM_README.md",
}


@dataclass(frozen=True)
class RemoteFile:
    """One file in the archive tree."""

    path: str  # path inside the archive, e.g. "atp/atp_matches_2019.csv"
    size: int  # bytes
    blob_sha: str  # git blob SHA-1


@dataclass(frozen=True)
class Selection:
    """Which files to download."""

    tours: tuple[str, ...] = TOURS
    start_year: int = DEFAULT_START_YEAR
    end_year: int = DEFAULT_END_YEAR
    pointbypoint: bool = True
    rankings: bool = False


def select_files(tree: list[RemoteFile], sel: Selection) -> list[RemoteFile]:
    """Filter the archive tree down to the files described by ``sel``.

    Pure function (no network) so the selection rules can be unit-tested.
    """
    chosen: list[RemoteFile] = []
    for f in tree:
        p = f.path
        if p in _DOCS:
            # Keep the data dictionaries and upstream READMEs for provenance,
            # but only for sources that are actually selected.
            top = p.split("/", 1)[0]
            if top in sel.tours or (top == "slam_pointbypoint" and sel.pointbypoint):
                chosen.append(f)
        elif m := _MATCHES_RE.match(p):
            if m.group(1) in sel.tours and sel.start_year <= int(m.group(2)) <= sel.end_year:
                chosen.append(f)
        elif m := _PLAYERS_RE.match(p):
            if m.group(1) in sel.tours:
                chosen.append(f)
        elif m := _RANKINGS_RE.match(p):
            if sel.rankings and m.group(1) in sel.tours:
                chosen.append(f)
        elif m := _PBP_RE.match(p):
            if sel.pointbypoint and sel.start_year <= int(m.group(1)) <= sel.end_year:
                chosen.append(f)
    return sorted(chosen, key=lambda f: f.path)


def git_blob_sha(data: bytes) -> str:
    """Return the git blob SHA-1 of ``data`` (what the tree API reports)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _get(url: str, retries: int = 3, timeout: float = 60.0) -> bytes:
    """HTTP GET with simple exponential backoff."""
    req = urllib.request.Request(url, headers={"User-Agent": "tennis-win-probability-downloader"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"GET {url} failed after {retries} attempts: {exc}") from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_tree() -> list[RemoteFile]:
    """List every file at the pinned commit (one GitHub API call)."""
    payload = json.loads(_get(TREE_URL))
    if payload.get("truncated"):
        raise RuntimeError("GitHub returned a truncated tree; the file list would be incomplete.")
    return [
        RemoteFile(path=e["path"], size=int(e["size"]), blob_sha=e["sha"])
        for e in payload["tree"]
        if e["type"] == "blob"
    ]


def _is_current(target: Path, f: RemoteFile) -> bool:
    """True if ``target`` already holds exactly this file."""
    return target.exists() and target.stat().st_size == f.size and git_blob_sha(target.read_bytes()) == f.blob_sha


def download(files: list[RemoteFile], dest: Path, force: bool = False) -> list[dict[str, str]]:
    """Download ``files`` into ``dest``, verifying each, and return manifest rows."""
    rows: list[dict[str, str]] = []
    n = len(files)
    for i, f in enumerate(files, 1):
        target = dest / f.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not force and _is_current(target, f):
            status = "cached"
            data = target.read_bytes()
        else:
            data = _get(RAW_URL.format(path=f.path))
            if git_blob_sha(data) != f.blob_sha:
                raise RuntimeError(f"{f.path}: content does not match the archive's blob hash")
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(target)  # atomic: no half-written files are left behind
            status = "downloaded"
        print(f"[{i:>3}/{n}] {status:<10} {f.path} ({f.size / 1e6:.1f} MB)")
        rows.append(
            {
                "path": f.path,
                "bytes": str(f.size),
                "sha256": hashlib.sha256(data).hexdigest(),
                "source_url": RAW_URL.format(path=f.path),
            }
        )
    return rows


def write_manifest(rows: list[dict[str, str]], dest: Path) -> Path:
    """Record what was downloaded and from where (provenance for the README)."""
    path = dest / "MANIFEST.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "bytes", "sha256", "source_url"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="output folder (default: data/raw)")
    ap.add_argument("--tours", nargs="+", choices=TOURS, default=list(TOURS))
    ap.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    ap.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    ap.add_argument("--no-pbp", action="store_true", help="skip Grand Slam point-by-point files")
    ap.add_argument("--rankings", action="store_true", help="also download weekly rankings files (large)")
    ap.add_argument("--force", action="store_true", help="re-download files that are already present")
    ap.add_argument("--dry-run", action="store_true", help="list the selection without downloading")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    if args.start_year > args.end_year:
        print("--start-year must not be after --end-year", file=sys.stderr)
        return 2
    sel = Selection(
        tours=tuple(args.tours),
        start_year=args.start_year,
        end_year=args.end_year,
        pointbypoint=not args.no_pbp,
        rankings=args.rankings,
    )
    files = select_files(fetch_tree(), sel)
    total_mb = sum(f.size for f in files) / 1e6
    print(f"{len(files)} files, {total_mb:.0f} MB, from {ARCHIVE_REPO}@{ARCHIVE_REF[:7]}")
    if args.dry_run:
        for f in files:
            print(f"  {f.path} ({f.size / 1e6:.1f} MB)")
        return 0
    args.dest.mkdir(parents=True, exist_ok=True)
    rows = download(files, args.dest, force=args.force)
    print(f"Manifest: {write_manifest(rows, args.dest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
