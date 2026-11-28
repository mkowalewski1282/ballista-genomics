"""
Assertions on the EVIDENCE of distribution, not only on the correctness of the result.

Motivation: a query can give a 100% correct result and still be computed in a
single query stage, with no parallelism at all. There would be no visible symptom,
and the claim of "distributed execution" would be empty. This is exactly what was
found for overlap (see `test_overlap_crosses_serialization_boundary` below).

Ballista implements `EXPLAIN ANALYZE` so that it returns sections
`=========SuccessfulStage[stage_id=N, partitions=M]=========` with the operator
tree and per-stage metrics. The `dist_ops` binary dumps this to
`output/dist_<op>_explain.txt`, and this file is parsed here (a missing file is
generated first by running `dist_ops <op>` in standalone mode).

This module deliberately does not import polars_bio, so it runs in a few seconds
(importing polars_bio takes ~4.5 min) and gives a fast feedback loop when working
on the codecs. The full correctness tests are in test_ballista_distributed_ops.py

Run: pytest tests/test_ballista_distribution_evidence.py -v
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

BALLISTA_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BALLISTA_DIR / "output"
TECHNICAL_DOC = BALLISTA_DIR / "TECHNICAL.md"
CLIENT_BINARY = BALLISTA_DIR / "target" / "debug" / "bench_client"
DIST_BINARY = BALLISTA_DIR / "target" / "debug" / "dist_ops"

STAGE_RE = re.compile(r"SuccessfulStage\[stage_id=(\d+), partitions=(\d+)\]")
#: Keyed shuffle reader in Ballista 55: `ShuffleReaderExec: upstream_stage: N,
#: partitioning: Hash([chrom@0], 4)` (in 53 without `upstream_stage`).
HASH_READER_RE = re.compile(r"ShuffleReaderExec: upstream_stage: \d+, partitioning: Hash\(\[chrom")


def _run_binary(binary: Path, args: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Runs a debug binary in standalone mode; a missing binary is an error, not a skip."""
    if not binary.exists():
        pytest.fail(
            f"missing binary {binary.name} - build it: "
            "CARGO_BUILD_JOBS=1 cargo build --bins"
        )
    return subprocess.run(
        [str(binary), *args],
        cwd=BALLISTA_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _run_client(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Runs `bench_client` (standalone mode)."""
    return _run_binary(CLIENT_BINARY, args, timeout)


def _explain(op: str) -> tuple[str, list[tuple[int, int]]]:
    """Returns (raw plan text, [(stage_id, number_of_partitions), ...]). A missing plan file is
    generated with `dist_ops <op>` (standalone mode, as test_ballista_distributed_ops.py and
    test_ballista_overlap.py run it), so the result does not depend on the order of the test
    files."""
    path = OUTPUT_DIR / f"dist_{op}_explain.txt"
    if not path.exists():
        r = _run_binary(DIST_BINARY, [op], timeout=180)
        assert r.returncode == 0, f"dist_ops {op} failed:\n{r.stdout}\n{r.stderr[-3000:]}"
        assert path.exists(), f"dist_ops {op} did not write {path}"
    txt = path.read_text()
    stages = [(int(a), int(b)) for a, b in STAGE_RE.findall(txt)]
    return txt, stages


# --------------------------------------------------------------------------
# merge: hash-shuffle pattern (the strongest evidence of distribution)
# --------------------------------------------------------------------------


def test_merge_plan_is_split_into_stages():
    """The plan must be cut into stages; otherwise there was no shuffle at all."""
    txt, stages = _explain("merge")
    assert len(stages) >= 2, f"merge ran in a single stage:\n{txt}"


def test_merge_has_hash_shuffle_on_contig():
    """
    The shuffle must be HASH-based ON THE CONTIG COLUMN, not round-robin.
    This is a necessary condition for correctness: rows of the same chromosome
    must land in the same partition so that MergeExec can merge them.
    """
    txt, _ = _explain("merge")
    assert re.search(r"ShuffleWriterExec: partitioning=Hash\(\[chrom", txt), txt


def test_merge_operator_reads_from_network():
    """
    MergeExec must have ShuffleReaderExec as its source, i.e. consume data
    FROM THE NETWORK (from another stage), not from a local file scan.
    """
    txt, _ = _explain("merge")
    assert "MergeExec" in txt, txt
    merge_pos = txt.index("MergeExec")
    after = txt[merge_pos:]
    assert "ShuffleReaderExec" in after, (
        f"MergeExec does not read from ShuffleReaderExec - no real shuffle:\n{txt}"
    )
    assert HASH_READER_RE.search(after), after


def test_merge_source_stage_is_parallel():
    """
    The source stage must have >1 partitions, and the scan must see both input
    files as separate groups. Without this the correctness test (overlapping
    gene_A1/gene_A2 in different files) would not test distribution.
    """
    txt, stages = _explain("merge")
    assert stages[0][1] >= 2, f"source stage is not parallel:\n{txt}"
    assert re.search(r"file_groups=\{2 groups:", txt), (
        f"both parts_a/ files should be read as separate groups:\n{txt}"
    )


def test_merge_compute_stage_is_parallel():
    """The stage that runs MergeExec must have >1 partitions."""
    txt, stages = _explain("merge")
    assert max(p for _, p in stages) > 1, f"all stages have a single partition:\n{txt}"


# --------------------------------------------------------------------------
# subtract: TWO-SIDED hash-shuffle pattern (binary node)
# --------------------------------------------------------------------------


def test_subtract_has_two_shuffled_inputs():
    """
    SubtractExec is a binary node: `execute(partition)` reaches for the same
    partition on BOTH sides. Both must therefore be co-partitioned by `chrom`;
    in the plan this shows up as two separate source stages with a hash shuffle.
    """
    txt, stages = _explain("subtract")
    assert len(stages) >= 3, f"subtract needs >=3 stages:\n{txt}"
    assert txt.count("partitioning=Hash([chrom") >= 2, (
        f"both subtract sides should be hash-partitioned by chrom:\n{txt}"
    )


def test_subtract_operator_reads_both_sides_from_network():
    """SubtractExec must have TWO ShuffleReaderExec as children."""
    txt, _ = _explain("subtract")
    assert "SubtractExec" in txt, txt
    after = txt[txt.index("SubtractExec"):]
    # cut off at the end of this stage so that readers from later stages are not counted
    stage_end = after.find("=========SuccessfulStage")
    block = after if stage_end == -1 else after[:stage_end]
    readers = len(HASH_READER_RE.findall(block))
    assert readers == 2, (
        f"SubtractExec should read from 2 ShuffleReaderExec (Hash by chrom), "
        f"found {readers}:\n{block}"
    )


def test_subtract_both_source_stages_are_parallel():
    """Both source stages (parts_a and parts_b) must be parallel."""
    txt, stages = _explain("subtract")
    assert stages[0][1] >= 2 and stages[1][1] >= 2, (
        f"both source stages should have >=2 partitions:\n{txt}"
    )
    assert txt.count("file_groups={2 groups:") >= 2, txt


# --------------------------------------------------------------------------
# nearest: BROADCAST pattern (parallelism on the right side, no shuffle)
# --------------------------------------------------------------------------


def test_nearest_is_broadcast_not_shuffle():
    """
    NearestExec does not override `required_input_distribution()`, so a hash
    shuffle does NOT occur and should not. The evidence of distribution here is
    a different pattern: parallelism on the right-table side plus the left table
    carried in the plan payload.
    """
    txt, stages = _explain("nearest")
    assert "NearestExec" in txt, txt
    assert not re.search(r"partitioning=Hash\(", txt), (
        f"nearest should not have a hash shuffle (broadcast pattern):\n{txt}"
    )


def test_nearest_compute_stage_is_parallel():
    """NearestExec must run on >1 partitions (parallelism from the right side)."""
    txt, stages = _explain("nearest")
    assert max(p for _, p in stages) >= 2, (
        f"NearestExec does not run in parallel:\n{txt}"
    )
    assert re.search(r"file_groups=\{2 groups:", txt), (
        f"the right table should be read as 2 separate file groups:\n{txt}"
    )


def test_nearest_left_table_travels_in_plan_not_as_scan():
    """
    Evidence of the BROADCAST: the left (indexed) table does NOT appear in the plan
    as a separate DataSourceExec; its data travelled inside the physical-plan
    payload (Arrow IPC), and the executor rebuilt the index from it locally.
    The left (broadcast) table is B (parts_b), because the result has a row for each
    row of the RIGHT table, while pb.nearest(A, B) has one for each interval of A;
    so only the scan of A (parts_a) is visible in the plan.
    """
    txt, _ = _explain("nearest")
    assert "parts_a" in txt, f"no scan of the right table (A):\n{txt}"
    assert "parts_b" not in txt, (
        "The left table appears in the plan as a scan - so it is NOT "
        f"broadcast in the plan payload:\n{txt}"
    )


# --------------------------------------------------------------------------
# coverage: broadcast + our own carrier node
# --------------------------------------------------------------------------


def test_coverage_uses_carrier_node_with_broadcast():
    """
    The plan must contain OUR carrier node with a visible number of broadcast
    rows. `broadcast_rows` in DisplayAs is deliberate: it is both evidence that
    the left table travelled in the plan payload and material for judging how
    close we are to the 16 MB gRPC message limit.
    """
    txt, _ = _explain("coverage")
    assert re.search(r"DistCoverageExec: coverage=true, broadcast_rows=\d+", txt), txt


def test_coverage_compute_stage_is_parallel():
    """The coverage node must run on >1 partitions (parallelism from the source)."""
    txt, stages = _explain("coverage")
    assert max(p for _, p in stages) >= 2, txt
    assert re.search(r"file_groups=\{2 groups:", txt), txt


def test_coverage_roundrobin_is_absent():
    """
    AN ASSERTION DOCUMENTING A FINDING: `CountOverlapsProvider::scan()` in the vendored
    code inserts RepartitionExec(RoundRobinBatch), and the static planner of Ballista 53
    removed from the distributed plan every repartition other than a hash one
    (ballista-scheduler/src/planner.rs). Our DistCoverageProvider therefore deliberately
    does not insert it, so the local and distributed plans have the same shape and
    parallelism comes from partitioning the source.

    Ballista 55 with AQE does not remove such repartitions; they do not appear because the
    sessions have `datafusion.optimizer.enable_round_robin_repartition = false`
    (`cluster::bio_ballista_config`: `upgrade_for_ballista()` before the Ballista setters;
    without it standalone got RoundRobinBatch(4) in front of DistCoverageExec).
    """
    txt, _ = _explain("coverage")
    assert "RoundRobinBatch" not in txt, (
        f"RoundRobinBatch appeared in the distributed plan - check whether "
        f"Ballista changed its behaviour:\n{txt}"
    )


# --------------------------------------------------------------------------
# overlap: one stage, an index built once, an equally split probe, no shuffle
# --------------------------------------------------------------------------


def test_overlap_crosses_serialization_boundary():
    """
    Overlap runs on the executors: the indexed probe (`IndexedProbeExec`, src/indexed_probe.rs)
    sits in a stage that the executors run and that writes the stage result
    (ShuffleWriterExec); that is, the logical and physical codecs worked. The join itself is
    built inside the node from a template carried in the plan, with the prebuilt build side
    (vendor/PATCH.md, L2), so `IntervalJoinExec` does not appear as a plan node.
    """
    txt, stages = _explain("overlap")
    assert len(stages) == 1, txt
    stages_text = txt[txt.index("SuccessfulStage"):]
    assert "ShuffleWriterExec" in stages_text, txt
    assert "IndexedProbeExec: op=overlap" in stages_text, txt
    assert "IntervalJoinExec" not in stages_text, txt


def test_overlap_has_no_hash_partitioned_parallelism():
    """Overlap never repartitions by hash: its parallelism is the P parts of the probe input
    (row_range.rs); the CSV test data is one file, so one part."""
    txt, stages = _explain("overlap")
    assert not re.search(r"partitioning=Hash\(", txt), txt
    assert "RepartitionExec" not in txt, txt


def _metric(block: str, name: str) -> int:
    """Value of a counter from the plan metrics; the test dataset is small, so the numbers are
    plain integers (no abbreviations like `1.75 M`)."""
    found = re.findall(rf"\b{name}=(\d+)(?=[,\]])", block)
    assert len(found) == 1, f"expected exactly one plain integer {name}, found {found}:\n{block}"
    return int(found[0])


def _client_explain(args: list[str], target: Path, **env: str) -> tuple[str, list[tuple[int, int]]]:
    """EXPLAIN ANALYZE of a bench_client scenario in result mode A (count) with extra environment."""
    if not CLIENT_BINARY.exists():
        pytest.fail("missing binary bench_client - build it: CARGO_BUILD_JOBS=1 cargo build --bins")
    r = subprocess.run(
        [str(CLIENT_BINARY), *args, "--result-mode", "count", "--explain-analyze", str(target)],
        cwd=BALLISTA_DIR, capture_output=True, text=True, timeout=180,
        env={**os.environ, "BIO_INDEX_DIR": str(target.parent / "index"), **env},
    )
    assert r.returncode == 0, r.stderr[-3000:]
    txt = target.read_text()
    return txt, [(int(a), int(b)) for a, b in STAGE_RE.findall(txt)]


def _probe_line(txt: str) -> str:
    lines = [line.strip() for line in txt.splitlines() if line.strip().startswith("IndexedProbeExec")]
    assert len(lines) == 1, txt
    return lines[0]


def test_overlap_single_stage_one_build(parquet_dirs, tmp_path):
    """
    Index mode shared, P = 3: overlap is ONE stage of 3 tasks (probe scan -> indexed probe ->
    result sink); the index is built by exactly one task (`index_builds` summed over the tasks)
    from the smaller input (B: 7 rows, A: 12), and the probe input is not shuffled.
    """
    left, right = parquet_dirs
    txt, stages = _client_explain(
        ["--op", "overlap", "--left", str(left), "--right", str(right)],
        tmp_path / "overlap_explain.txt",
        BIO_TARGET_PARTITIONS="3", BIO_INDEX_MODE="shared",
    )
    assert stages == [(stages[0][0], 3)], txt
    probe = _probe_line(txt)
    assert _metric(probe, "index_builds") == 1, txt
    assert _metric(probe, "index_rows") == 7, txt
    assert "ResultSinkExec: op=overlap, mode=count" in txt, txt


def test_no_shuffle_of_input_data(parquet_dirs, tmp_path):
    """The only exchange of overlap is the result: the single stage reads the probe input
    from files (no ShuffleReaderExec) and writes only the sink's rows (no hash or round-robin
    repartitioning of the input)."""
    left, right = parquet_dirs
    txt, stages = _client_explain(
        ["--op", "overlap", "--left", str(left), "--right", str(right)],
        tmp_path / "overlap_explain.txt",
        BIO_TARGET_PARTITIONS="3",
    )
    assert len(stages) == 1, txt
    assert "ShuffleReaderExec" not in txt and "RepartitionExec" not in txt, txt
    writers = re.findall(r"ShuffleWriterExec: partitioning: (\w+)", txt)
    assert writers == ["UnknownPartitioning"], txt
    order = [line.strip().split(":")[0] for line in txt.splitlines() if line.strip()[:1].isalpha()]
    assert order[-4:] == ["ShuffleWriterExec", "ResultSinkExec", "IndexedProbeExec", "DataSourceExec"], order


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="needs 2 free CPUs for 2 executors")
def test_overlap_shared_builds_once_across_executors(parquet_dirs, tmp_path):
    """Index mode shared on a cluster of 2 executor processes: one task builds the index under
    the lock file, the other process maps the file it wrote: 1 build, 1 load."""
    from tests.test_ballista_multiprocess import _start_cluster

    cluster = _start_cluster(tmp_path, [("executor_1", []), ("executor_2", [])])
    try:
        left, right = parquet_dirs
        txt, _ = _client_explain(
            ["--op", "overlap", "--left", str(left), "--right", str(right)],
            tmp_path / "overlap_explain.txt",
            BIO_TARGET_PARTITIONS="4", BIO_INDEX_MODE="shared", BALLISTA_SCHEDULER_URL=cluster.url,
        )
    finally:
        cluster.stop()
    probe = _probe_line(txt)
    assert (_metric(probe, "index_builds"), _metric(probe, "index_loads")) == (1, 1), txt


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="needs 2 free CPUs for 2 executors")
def test_overlap_local_builds_per_executor(parquet_dirs, tmp_path):
    """Index mode local on a cluster of 2 executor processes: every executor builds the index
    itself, once (its tasks share it): 2 builds in total."""
    from tests.test_ballista_multiprocess import _start_cluster

    cluster = _start_cluster(tmp_path, [("executor_1", []), ("executor_2", [])])
    try:
        left, right = parquet_dirs
        txt, _ = _client_explain(
            ["--op", "overlap", "--left", str(left), "--right", str(right)],
            tmp_path / "overlap_explain.txt",
            BIO_TARGET_PARTITIONS="4", BIO_INDEX_MODE="local", BALLISTA_SCHEDULER_URL=cluster.url,
        )
    finally:
        cluster.stop()
    assert _metric(_probe_line(txt), "index_builds") == 2, txt


# --------------------------------------------------------------------------
# Ballista 55 settings: explicit and consistent with TECHNICAL.md
# --------------------------------------------------------------------------


def _declared(key: str) -> str:
    """Value of a Ballista key declared in TECHNICAL.md in the form `key` = `value`
    (exactly one declaration)."""
    found = re.findall(rf"`{re.escape(key)}` = `([^`]+)`", TECHNICAL_DOC.read_text())
    assert len(found) == 1, f"TECHNICAL.md must declare `{key}` = `...` exactly once, found: {found}"
    return found[0]


def _version_info() -> dict:
    """Ballista settings read from the cluster configuration (`bench_client --version-info`)."""
    r = _run_client(["--version-info"], timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_aqe_setting_is_explicit():
    """
    AQE (the adaptive query planner) is enabled by default in Ballista 55 (#2315), and 53
    disabled it by default, so the setting is explicit (`cluster::ADAPTIVE_QUERY_PLANNER`) and the
    decision is described in TECHNICAL.md. A single source of truth: the value from the cluster
    configuration (`--version-info`) must be the one declared in TECHNICAL.md, and the plan must
    come from that planner: AQE numbers stages from 0 (`AdaptivePlanner`: `stage_id_generator: 0`),
    the static planner from 1 (as Ballista 53 did).
    """
    declared = _declared("ballista.planner.adaptive.enabled")
    assert declared in ("true", "false"), declared
    assert _version_info()["adaptive_query_planner"] == (declared == "true")
    _, stages = _explain("merge")
    first_stage_id = min(stage_id for stage_id, _ in stages)
    assert first_stage_id == (0 if declared == "true" else 1), stages


def test_scheduling_settings_are_explicit():
    """
    Ballista 55 settings that restore the 53 semantics; the values from the cluster
    configuration must be those from TECHNICAL.md:
    - `ballista.scheduler.max_partitions_per_task`: by default (0, no limit) 55 packs into one
      task as many partitions as the executor has free slots; with 2 slots a stage of two
      partitions ran as one task on one executor; 1 = one partition per task;
    - `ballista.scheduler.share_file_statistics_cache`: a file-statistics cache in the scheduler
      shared across sessions (new in 55); disabled, as in 53 (each session starts with a cold one).
    """
    info = _version_info()
    partitions = _declared("ballista.scheduler.max_partitions_per_task")
    assert partitions == "1", partitions
    assert info["max_partitions_per_task"] == int(partitions)
    shared = _declared("ballista.scheduler.share_file_statistics_cache")
    assert shared == "false", shared
    assert info["share_file_statistics_cache"] is False
