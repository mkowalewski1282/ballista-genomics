"""The probe input is split into P equal parts of rows, read by a standard `DataSourceExec`
with `RowRangeParquetSource` (distributed/row_range.rs of genomics-interval-kernels), and the row ranges reach the executors through
the physical codec.

Coverage is the first operation on this path: its probe side (the scenario's df1) goes through
`row_range_scan`. The result must agree with polars-bio for any P, also when a part starts or
ends in the middle of a file or a row group, and when the files have no page index. A CSV probe
keeps the standard CSV scan, split into min(P, files) groups of whole files.

A missing binary is an ERROR, not a skip. Build:
CARGO_BUILD_JOBS=1 cargo build --bins
"""

from __future__ import annotations

import os
import re

import pytest

from tests.parquet_fixture import FIXTURE_A, FIXTURE_B, write_parts
from tests.test_ballista_parquet import check_result, op_args, run_client

STAGE_RE = re.compile(r"SuccessfulStage\[stage_id=(\d+), partitions=(\d+)\]")
ROWS_PER_PARTITION_RE = re.compile(r"rows_per_partition=\[([\d, ]*)\]")
OUTPUT_ROWS_RE = re.compile(r"output_rows=(\d+)")


def env_with_partitions(parts: int) -> dict[str, str]:
    return {**os.environ, "BIO_TARGET_PARTITIONS": str(parts)}


@pytest.fixture(scope="module")
def eight_file_dirs(tmp_path_factory):
    """FIXTURE_A in 8 files (2, 2, 2, 2, 1, 1, 1, 1 rows) and FIXTURE_B in 2 files."""
    root = tmp_path_factory.mktemp("row_range_8")
    return write_parts(FIXTURE_A, root / "a", n_files=8), write_parts(FIXTURE_B, root / "b")


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_coverage_matches_polars_bio_with_row_ranges(
    parts, eight_file_dirs, parquet_expected, tmp_path
):
    a, b = eight_file_dirs
    out = tmp_path / "coverage.parquet"
    r = run_client(op_args("coverage", a, b, out), env=env_with_partitions(parts))
    check_result("coverage", r, out, parquet_expected["coverage"])


@pytest.mark.parametrize("parts", [3, 7, 13])
def test_multi_row_group_without_page_index(parts, parquet_dirs, parquet_expected, tmp_path):
    """Two files of 6 rows in row groups of 3, without the page index: parts start and end
    inside row groups; P = 13 is more than the 12 rows, so some parts are empty."""
    a = write_parts(FIXTURE_A, tmp_path / "a", n_files=2, row_group_size=3, write_page_index=False)
    out = tmp_path / "coverage.parquet"
    r = run_client(op_args("coverage", a, parquet_dirs[1], out), env=env_with_partitions(parts))
    check_result("coverage", r, out, parquet_expected["coverage"])


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_csv_probe_still_works(parts, tmp_path):
    """The CSV test data (data/parts_a, data/parts_b): the probe keeps the standard CSV scan,
    in min(P, files) groups of whole files."""
    from tests.coverage_subtract_oracle import reference_coverage
    from tests.test_ballista_distributed_ops import INTERVALS_A, INTERVALS_B
    import polars as pl

    out = tmp_path / "coverage.parquet"
    r = run_client(
        ["--op", "coverage", "--left", "data/parts_a", "--right", "data/parts_b",
         "--cols", "chrom,start,end", "--output", str(out)],
        env=env_with_partitions(parts),
    )
    assert r.returncode == 0, r.stderr[-3000:]
    actual = {(c, int(s), int(e), int(v)) for c, s, e, v in pl.read_parquet(out).iter_rows()}
    assert actual == reference_coverage(INTERVALS_A, INTERVALS_B)


def test_probe_partitions_are_balanced(parquet_dirs, tmp_path):
    """EXPLAIN ANALYZE (AQE path) of coverage with P = 3 on two files of 6 rows: the probe
    stage has 3 partitions, the planned parts differ by at most one row, and the scan of the
    stage read every row once (Ballista sums operator metrics over the tasks of a stage, so a
    task reading more than its part would raise the total above 12)."""
    a, b = parquet_dirs
    plan = tmp_path / "coverage_explain.txt"
    r = run_client(
        ["--op", "coverage", "--left", str(a), "--right", str(b), "--explain-analyze", str(plan)],
        env=env_with_partitions(3),
    )
    assert r.returncode == 0, r.stderr[-3000:]
    txt = plan.read_text()
    sections = re.split(r"(?=={9}SuccessfulStage)", txt)
    probe = [s for s in sections if "rows_per_partition=" in s]
    assert len(probe) == 1, txt
    stage = STAGE_RE.search(probe[0])
    assert stage and int(stage.group(2)) == 3, probe[0]
    line = next(l for l in probe[0].splitlines() if "rows_per_partition=" in l)
    sizes = [int(x) for x in ROWS_PER_PARTITION_RE.search(line).group(1).split(",")]
    assert len(sizes) == 3 and sum(sizes) == len(FIXTURE_A), line
    assert max(sizes) - min(sizes) <= 1, line
    assert int(OUTPUT_ROWS_RE.search(line).group(1)) == len(FIXTURE_A), line
