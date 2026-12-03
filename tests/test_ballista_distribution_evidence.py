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

#: The result modes whose last stage ends in a node of this crate, and that node: result mode A
#: (`ResultSinkExec`) and mode stream (`ResultStreamExec`, the built-in receiver).
SUMMARY_MODES = [("count", "ResultSinkExec"), ("stream-count", "ResultStreamExec")]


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
# merge: two phases, no shuffle by chromosome
# --------------------------------------------------------------------------


@pytest.mark.parametrize("result_mode, sink", SUMMARY_MODES)
def test_merge_two_stages_no_contig_hash(result_mode, sink, parquet_dirs, tmp_path):
    """Parquet, P = 3: exactly two stages - the equal parts merged in parallel (3 tasks), then
    one task gluing the sorted partial results; nothing is hashed by chromosome. The result
    node (sink or stream) sits on the gluing task, no exchange below it."""
    left, _ = parquet_dirs
    txt, stages = _client_explain(["--op", "merge", "--left", str(left)], tmp_path / "merge_explain.txt",
                                  result_mode, BIO_TARGET_PARTITIONS="3")
    assert [p for _, p in stages] == [3, 1], txt
    assert not re.search(r"Hash\(\[(chrom|contig)", txt), txt
    first, second = txt.split("=========SuccessfulStage")[1:]
    assert "PartialMergeExec" in first and "DataSourceExec" in first and "rows_per_partition=[4, 4, 4]" in first, txt
    assert "FinalMergeExec" in second and sink in second and "DataSourceExec" not in second, txt
    order = [line.strip().split(":")[0] for line in second.splitlines() if line.strip()[:1].isalpha()]
    assert order[:3] == ["ShuffleWriterExec", sink, "FinalMergeExec"], order


def test_merge_runs_in_two_phases():
    """merge (dist_ops, CSV): the inputs are read once, by the partial merges; no MergeExec node
    and no hash shuffle."""
    txt, _ = _explain("merge")
    assert "PartialMergeExec" in txt and "FinalMergeExec" in txt, txt
    nodes = [line.strip().split(":")[0] for line in txt.splitlines()]
    assert "MergeExec" not in nodes and not HASH_READER_RE.search(txt), txt


# --------------------------------------------------------------------------
# subtract: the indexed probe, df1 streamed, no repartition by chromosome
# --------------------------------------------------------------------------


def test_subtract_runs_on_the_indexed_probe():
    """subtract (dist_ops, CSV) reads its inputs in one stage of the indexed probe (dist_ops
    sorts the result in a second stage - an exchange of the result only): no hash shuffle on
    the chromosome, no SubtractExec."""
    txt, _ = _explain("subtract")
    sections = txt.split("=========SuccessfulStage")[1:]
    assert sum("DataSourceExec" in s for s in sections) == 1, txt
    assert "IndexedProbeExec: op=subtract" in txt, txt
    assert "SubtractExec" not in txt and not HASH_READER_RE.search(txt), txt


def test_subtract_no_contig_repartition(parquet_dirs, tmp_path):
    """Parquet, P = 3: one stage of 3 tasks over equal parts of df1, df2 indexed once; nothing is
    repartitioned by chromosome."""
    left, right = parquet_dirs
    txt, stages = _client_explain(
        ["--op", "subtract", "--left", str(left), "--right", str(right)],
        tmp_path / "subtract_explain.txt",
        BIO_TARGET_PARTITIONS="3",
    )
    assert stages == [(stages[0][0], 3)], txt
    assert not re.search(r"Hash\(\[(chrom|contig)", txt), txt
    assert "RepartitionExec" not in txt and "ShuffleReaderExec" not in txt, txt
    probe = _probe_line(txt)
    assert _metric(probe, "index_builds") == 1 and _metric(probe, "index_rows") == 7, txt


# --------------------------------------------------------------------------
# nearest, coverage: the indexed probe, no table in the plan
# --------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["nearest", "coverage"])
def test_operation_runs_on_the_indexed_probe(op):
    """nearest and coverage (dist_ops, CSV) run as one stage of the indexed probe; the indexed
    table no longer travels in the plan (no broadcast node, no data in the task)."""
    txt, stages = _explain(op)
    assert len(stages) >= 1, txt
    assert f"IndexedProbeExec: op={op}" in txt, txt
    for node in ("NearestExec", "DistCoverageExec", "broadcast_rows", "RoundRobinBatch"):
        assert node not in txt, f"{node} in the plan:\n{txt}"


@pytest.mark.parametrize("op", ["nearest", "coverage"])
def test_nearest_coverage_single_stage_one_build(op, parquet_dirs, tmp_path):
    """Index mode shared, P = 3: one stage of 3 tasks (probe scan -> indexed probe -> sink), the
    index of df2 (B: 7 rows) built by exactly one task."""
    left, right = parquet_dirs
    txt, stages = _client_explain(
        ["--op", op, "--left", str(left), "--right", str(right)],
        tmp_path / f"{op}_explain.txt",
        BIO_TARGET_PARTITIONS="3", BIO_INDEX_MODE="shared",
    )
    assert stages == [(stages[0][0], 3)], txt
    probe = _probe_line(txt)
    assert _metric(probe, "index_builds") == 1, txt
    assert _metric(probe, "index_rows") == 7, txt
    assert "ShuffleReaderExec" not in txt and "RepartitionExec" not in txt, txt


def test_no_broadcast_symbols_left():
    """The in-plan broadcast is gone from the sources (its guard, its IPC encoding of the table
    and the coverage carrier node)."""
    for path in (BALLISTA_DIR / "src").rglob("*.rs"):
        text = path.read_text()
        for symbol in ("check_broadcast_fits", "write_batch_ipc", "DistCoverageExec"):
            assert symbol not in text, f"{symbol} in {path}"


# --------------------------------------------------------------------------
# overlap: one stage, an index built once, an equally split probe, no shuffle
# --------------------------------------------------------------------------


def test_overlap_crosses_serialization_boundary():
    """
    Overlap runs on the executors: the indexed probe (`IndexedProbeExec`, genomics-interval-kernels src/indexed_probe.rs)
    sits in a stage that the executors run and that writes the stage result
    (ShuffleWriterExec); that is, the logical and physical codecs worked. The join itself is
    built inside the node from a template carried in the plan, with the prebuilt build side
    (vendor/PATCH.md of genomics-interval-kernels, L2), so `IntervalJoinExec` does not appear as a plan node.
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


def _client_explain(args: list[str], target: Path, result_mode: str = "count",
                    **env: str) -> tuple[str, list[tuple[int, int]]]:
    """EXPLAIN ANALYZE of a bench_client scenario in result mode A (count, by default) or another
    mode, with extra environment."""
    if not CLIENT_BINARY.exists():
        pytest.fail("missing binary bench_client - build it: CARGO_BUILD_JOBS=1 cargo build --bins")
    r = subprocess.run(
        [str(CLIENT_BINARY), *args, "--result-mode", result_mode, "--explain-analyze", str(target)],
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


def test_overlap_tie_indexes_df2(tmp_path):
    """Equal row counts (12 and 12, in 3 and 2 files): `BIO_OVERLAP_INDEX_SIDE=smaller` indexes
    df2, as polars-bio does - df1 is indexed only when it has fewer rows."""
    from tests.parquet_fixture import FIXTURE_A, write_parts

    left = write_parts(FIXTURE_A, tmp_path / "a", n_files=3)
    right = write_parts(FIXTURE_A, tmp_path / "b", n_files=2)
    txt, stages = _client_explain(
        ["--op", "overlap", "--left", str(left), "--right", str(right)],
        tmp_path / "overlap_explain.txt",
        BIO_TARGET_PARTITIONS="2", BIO_INDEX_MODE="shared", BIO_OVERLAP_INDEX_SIDE="smaller",
    )
    probe = _probe_line(txt)
    assert "op=overlap, indexed=df2" in probe, txt
    assert _metric(probe, "index_rows") == len(FIXTURE_A), txt


@pytest.mark.parametrize("result_mode, sink", SUMMARY_MODES)
def test_no_shuffle_of_input_data(result_mode, sink, parquet_dirs, tmp_path):
    """The only exchange of overlap is the result: the single stage reads the probe input
    from files (no ShuffleReaderExec) and writes only the sink's rows (no hash or round-robin
    repartitioning of the input). In mode stream the result itself leaves the stage over Flight,
    above no exchange either."""
    left, right = parquet_dirs
    txt, stages = _client_explain(
        ["--op", "overlap", "--left", str(left), "--right", str(right)],
        tmp_path / "overlap_explain.txt",
        result_mode,
        BIO_TARGET_PARTITIONS="3",
    )
    assert len(stages) == 1, txt
    assert "ShuffleReaderExec" not in txt and "RepartitionExec" not in txt, txt
    writers = re.findall(r"ShuffleWriterExec: partitioning: (\w+)", txt)
    assert writers == ["UnknownPartitioning"], txt
    order = [line.strip().split(":")[0] for line in txt.splitlines() if line.strip()[:1].isalpha()]
    assert order[-4:] == ["ShuffleWriterExec", sink, "IndexedProbeExec", "DataSourceExec"], order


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


def _locked_kernels_rev() -> str:
    """The revision of genomics-interval-kernels pinned in Cargo.lock (a git dependency)."""
    lock = (BALLISTA_DIR / "Cargo.lock").read_text()
    block = re.search(r'\[\[package\]\]\nname = "genomics-interval-kernels"\nversion = "[^"]+"\n(source = "[^"]+")?', lock)
    assert block, "genomics-interval-kernels is not in Cargo.lock"
    source = re.search(r'source = "git\+https://github\.com/mkowalewski1282/genomics-interval-kernels\?rev=([0-9a-f]{40})#([0-9a-f]{40})"', block.group(0))
    assert source, f"genomics-interval-kernels is not a git dependency with a pinned rev: {block.group(0)}"
    assert source.group(1) == source.group(2), block.group(0)
    return source.group(2)


def test_version_info_reports_pinned_kernels():
    """
    The kernels come from the commit pinned in Cargo.lock, and the binary says so: a build from a
    local copy (`cargo --config` with a `[patch]`) reports `path:<dir>` and is rejected by the
    benchmark harness.
    """
    assert _version_info()["kernels_source"] == f"git:{_locked_kernels_rev()}"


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


def test_shuffle_codec_is_none():
    """The shuffle writer does not compress (the only exchanges left are the result rows and the
    partial merge results); the value from the cluster configuration is the one in TECHNICAL.md."""
    declared = _declared("ballista.shuffle.compression.codec")
    assert declared == "none", declared
    assert _version_info()["shuffle_compression_codec"] == declared


def test_aqe_partition_coalescing_is_off():
    declared = _declared("ballista.planner.coalesce.enabled")
    assert declared == "false", declared
    assert _version_info()["coalesce_enabled"] is False


def test_technical_doc_lists_copy_audit():
    """TECHNICAL.md has the copy audit table, and every execution node of src/ is in it."""
    text = TECHNICAL_DOC.read_text()
    assert "## Copy audit" in text, "no copy audit section"
    audit = text[text.index("## Copy audit"):]
    audit = audit[: audit.find("\n## ", 4)] if "\n## " in audit[4:] else audit
    assert "| hop |" in audit.lower() or "| Hop |" in audit, audit[:500]
    nodes = set()
    for path in (BALLISTA_DIR / "src").rglob("*.rs"):
        nodes.update(re.findall(r"impl ExecutionPlan for (\w+)", path.read_text()))
    assert nodes, "no execution nodes found"
    missing = sorted(n for n in nodes if f"`{n}`" not in audit)
    assert not missing, f"nodes missing from the copy audit: {missing}"


def test_coitrees_variant_matches_polars_bio_wheel():
    """The binaries report the COITree variant they were built with (`coitrees::VARIANT`): on
    x86_64 it must be `avx`, the variant of the polars-bio wheel (built for `target-cpu=skylake`).
    A `RUSTFLAGS` in the build environment overrides `.cargo/config.toml` and gives `basic`."""
    import platform

    variant = _version_info()["coitrees_variant"]
    if platform.machine() == "x86_64":
        assert variant == "avx", variant
    else:
        assert variant in ("neon", "basic"), variant
