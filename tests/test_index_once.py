"""Operations on the indexed probe (genomics-interval-kernels src/indexed_probe.rs): the index is built once per query
(index mode `shared`: one task builds it into a file, every executor maps it) or once per
executor process (mode `local`), and the probe input is read in P equal parts in one stage.

Every case compares the result with polars-bio on the same files. Overlap indexes the smaller
input (`BIO_OVERLAP_INDEX_SIDE=smaller`, the default) or always df2 (`right`, as polars-bio).

A missing binary is an ERROR, not a skip. Build:
CARGO_BUILD_JOBS=1 cargo build --bins
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.generic_oracle import read_intervals, reference
from tests.parquet_fixture import FIXTURE_A, FIXTURE_B, write_parts
from tests.support.ops import UNARY_OPS, row_multiset
from tests.test_ballista_multiprocess import _start_cluster
from tests.test_ballista_parquet import check_result, op_args, run_client

MODES = ["shared", "local"]
SIDES = ["smaller", "right"]


def env_for(index_dir: Path, mode: str = "shared", side: str = "smaller", parts: int = 4, **extra) -> dict:
    return {
        **os.environ,
        "BIO_TARGET_PARTITIONS": str(parts),
        "BIO_INDEX_MODE": mode,
        "BIO_OVERLAP_INDEX_SIDE": side,
        "BIO_INDEX_DIR": str(index_dir),
        **extra,
    }


def expected(op: str, left: Path, right: Path | None):
    return row_multiset(op, reference(op, read_intervals(left), None if op in UNARY_OPS else read_intervals(right)))


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    """(df1, df2) with df2 smaller (A: 12 rows, B: 7 rows) and with df1 smaller."""
    root = tmp_path_factory.mktemp("index_once")
    a = write_parts(FIXTURE_A, root / "a", n_files=3)
    b = write_parts(FIXTURE_B, root / "b", n_files=2)
    return {"df2_smaller": (a, b), "df1_smaller": (b, a)}


@pytest.fixture(scope="module")
def pair_expected(pairs):
    return {name: expected("overlap", *dirs) for name, dirs in pairs.items()}


@pytest.mark.parametrize("parts", [2, 3, 4])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pair", ["df2_smaller", "df1_smaller"])
def test_overlap_matches_polars_bio(pair, mode, side, parts, pairs, pair_expected, tmp_path):
    left, right = pairs[pair]
    out = tmp_path / "overlap.parquet"
    r = run_client(op_args("overlap", left, right, out), env=env_for(tmp_path / "index", mode, side, parts))
    check_result("overlap", r, out, pair_expected[pair])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("mode", MODES)
def test_overlap_empty_indexed_side(mode, side, tmp_path):
    """An empty df2 is the indexed side either way (smaller, or right): an index without
    trees, no rows."""
    left = write_parts(FIXTURE_A, tmp_path / "a")
    right = write_parts([], tmp_path / "b", n_files=1)
    out = tmp_path / "overlap.parquet"
    r = run_client(op_args("overlap", left, right, out), env=env_for(tmp_path / "index", mode, side))
    check_result("overlap", r, out, expected("overlap", left, right))


@pytest.mark.parametrize("mode", MODES)
def test_contig_only_on_probe_side(mode, tmp_path):
    """Chromosomes of the probe side without a tree in the index give no rows; the others are
    joined as usual."""
    left = write_parts([("chrX", 1, 10), ("chr1", 5, 15), ("chrY", 0, 5), ("chr1", 90, 120)], tmp_path / "a")
    right = write_parts([("chr1", 0, 100)], tmp_path / "b", n_files=1)
    out = tmp_path / "overlap.parquet"
    r = run_client(op_args("overlap", left, right, out), env=env_for(tmp_path / "index", mode, "right"))
    want = expected("overlap", left, right)
    assert sum(want.values()) == 2
    check_result("overlap", r, out, want)


def _rss_bytes(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise AssertionError(f"no VmRSS for {pid}")


def test_two_queries_in_one_cluster_do_not_share_index(pairs, pair_expected, tmp_path_factory):
    """Overlap A x B, then B x A on the same cluster: both correct (the second query does not
    reuse the first one's index), the first query's index directory is gone, and the executors'
    memory does not grow by more than 10%."""
    tmp = tmp_path_factory.mktemp("two_queries")
    cluster = _start_cluster(tmp, [("executor_1", []), ("executor_2", [])])
    try:
        index_dir = tmp / "index"
        env = env_for(index_dir, "shared", "right", 4, BALLISTA_SCHEDULER_URL=cluster.url)
        executors = [pid for name, pid in cluster.pids().items() if name.startswith("executor")]
        rss = []
        for pair in ("df2_smaller", "df1_smaller"):
            left, right = pairs[pair]
            out = tmp / f"{pair}.parquet"
            check_result("overlap", run_client(op_args("overlap", left, right, out), env=env), out, pair_expected[pair])
            rss.append(sum(_rss_bytes(pid) for pid in executors))
            assert len([d for d in index_dir.iterdir() if d.is_dir()]) <= 1, list(index_dir.iterdir())
        assert rss[1] <= rss[0] * 1.10, rss
    finally:
        cluster.stop()


@pytest.fixture(scope="module")
def ab_expected(pairs):
    a, b = pairs["df2_smaller"]
    return {op: expected(op, a, b) for op in ("nearest", "coverage")}


@pytest.mark.parametrize("parts", [2, 3, 4])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("op", ["nearest", "coverage"])
def test_nearest_and_coverage_match_polars_bio(op, mode, parts, pairs, ab_expected, tmp_path):
    """df2 is the indexed side (nearest: the candidates; coverage: the reads)."""
    left, right = pairs["df2_smaller"]
    out = tmp_path / f"{op}.parquet"
    r = run_client(op_args(op, left, right, out), env=env_for(tmp_path / "index", mode, "smaller", parts))
    check_result(op, r, out, ab_expected[op])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("op", ["nearest", "coverage"])
def test_nearest_and_coverage_empty_indexed_side(op, mode, tmp_path):
    """An empty df2: an index without trees; nearest and coverage as polars-bio (every df1 row,
    without a neighbour / with coverage 0)."""
    left = write_parts(FIXTURE_A, tmp_path / "a")
    right = write_parts([], tmp_path / "b", n_files=1)
    out = tmp_path / f"{op}.parquet"
    r = run_client(op_args(op, left, right, out), env=env_for(tmp_path / "index", mode))
    check_result(op, r, out, expected(op, left, right))


@pytest.mark.parametrize("parts", [2, 3, 4])
@pytest.mark.parametrize("mode", MODES)
def test_subtract_matches_polars_bio(mode, parts, pairs, tmp_path):
    """df1 streamed, df2 indexed (touching, overlapping and duplicate intervals, a chromosome on
    one side only - see parquet_fixture.py)."""
    left, right = pairs["df2_smaller"]
    out = tmp_path / "subtract.parquet"
    r = run_client(op_args("subtract", left, right, out), env=env_for(tmp_path / "index", mode, "smaller", parts))
    check_result("subtract", r, out, expected("subtract", left, right))


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_merge_matches_polars_bio(parts, pairs, tmp_path):
    """Two phases: each task merges its equal part, one pass glues the seams (A has overlapping
    chr1 intervals in different files and parts)."""
    left, _ = pairs["df2_smaller"]
    out = tmp_path / "merge.parquet"
    r = run_client(op_args("merge", left, None, out), env=env_for(tmp_path / "index", parts=parts))
    check_result("merge", r, out, expected("merge", left, None))
