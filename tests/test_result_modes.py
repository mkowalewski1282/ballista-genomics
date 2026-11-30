"""Result mode A (`bench_client --result-mode count|checksum`): the result stays on the
executors, each partition of the last stage returns one row `{rows, checksum}`
(src/result_sink.rs), and the client adds them up.

The row count and the checksum must be the same as when the whole result is delivered to the
client (`--result-mode full`, the default); in mode `count` the checksum is not computed and the
report carries `null`.

A missing binary is an ERROR, not a skip. Build:
CARGO_BUILD_JOBS=1 cargo build --bins
"""

from __future__ import annotations

import json
import os

import pytest

from tests.support.ops import OPS, UNARY_OPS
from tests.test_ballista_parquet import check_result, op_args, run_client


def env_with(**extra: str) -> dict[str, str]:
    return {**os.environ, "BIO_TARGET_PARTITIONS": "4", **extra}


def scenario_args(op: str, parquet_dirs) -> list[str]:
    a, b = parquet_dirs
    args = ["--op", op, "--left", str(a)]
    return args if op in UNARY_OPS else [*args, "--right", str(b)]


def report(args: list[str], **extra: str) -> dict:
    r = run_client(args, env=env_with(**extra))
    assert r.returncode == 0, f"{args}: exit code {r.returncode}\nstderr:\n{r.stderr[-3000:]}"
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 1, r.stdout
    return json.loads(lines[0])


@pytest.mark.parametrize("op", OPS)
def test_count_and_checksum_modes_match_full(op, parquet_dirs):
    args = scenario_args(op, parquet_dirs)
    full = report(args)
    count = report([*args, "--result-mode", "count"])
    checksum = report([*args, "--result-mode", "checksum"])
    assert count["rows"] == full["rows"]
    assert count["checksum"] is None
    assert checksum["rows"] == full["rows"]
    assert checksum["checksum"] == full["checksum"]
    assert count["extra"]["result_mode"] == "count"
    assert checksum["extra"]["result_mode"] == "checksum"


def test_full_mode_output_unchanged(parquet_dirs, parquet_expected, tmp_path):
    a, b = parquet_dirs
    out = tmp_path / "overlap.parquet"
    r = run_client([*op_args("overlap", a, b, out), "--result-mode", "full"], env=env_with())
    check_result("overlap", r, out, parquet_expected["overlap"])
    assert json.loads(r.stdout)["extra"]["result_mode"] == "full"


@pytest.mark.parametrize(
    "extra_args, env, message",
    [
        (["--result-mode", "rows"], {}, "unknown result mode: rows"),
        (["--result-mode", "count", "--output", "x.parquet"], {}, "cannot be combined with --output"),
        ([], {"BIO_INDEX_MODE": "global"}, "BIO_INDEX_MODE"),
        ([], {"BIO_OVERLAP_INDEX_SIDE": "left"}, "BIO_OVERLAP_INDEX_SIDE"),
    ],
)
def test_bad_result_mode_or_index_options_are_usage_errors(extra_args, env, message, parquet_dirs):
    r = run_client([*scenario_args("overlap", parquet_dirs), *extra_args], env=env_with(**env))
    assert r.returncode == 2, f"exit code {r.returncode}, stderr: {r.stderr}"
    assert message in r.stderr
    assert r.stdout == ""


STREAM_TO = ["--stream-to", "grpc://127.0.0.1:1"]


@pytest.mark.parametrize(
    "extra_args, message",
    [
        (["--result-mode", "stream-count", *STREAM_TO], "--stream-token"),
        (["--result-mode", "stream-count", "--stream-token", "ff"], "--stream-to"),
        (["--result-mode", "count", *STREAM_TO, "--stream-token", "ff"], "--stream-to"),
        (["--result-mode", "stream-count", *STREAM_TO, "--stream-token", "zz"], "--stream-token"),
        (["--result-mode", "stream-count", "--stream-to", "http://127.0.0.1:1", "--stream-token", "ff"], "grpc://"),
        (["--result-mode", "stream-checksum", "--output", "x.parquet"], "cannot be combined with --output"),
        (["--result-mode", "stream"], "unknown result mode: stream"),
    ],
)
def test_stream_cli_usage_errors(extra_args, message, parquet_dirs):
    r = run_client([*scenario_args("overlap", parquet_dirs), *extra_args], env=env_with())
    assert r.returncode == 2, f"exit code {r.returncode}, stderr: {r.stderr}"
    assert message in r.stderr
    assert r.stdout == ""
