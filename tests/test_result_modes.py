"""Result mode A (`bench_client --result-mode count|checksum`): the result stays on the
executors, each partition of the last stage returns one row `{rows, checksum}`
(src/result_sink.rs), and the client adds them up.

Result mode stream (`--result-mode stream-count|stream-checksum`): every partition of the last
stage sends its batches over Arrow Flight to a receiver (result_stream.rs and flight_stream.rs of
genomics-interval-kernels) - the one built into bench_client, or an external one (`--stream-to`).

The row count and the checksum must be the same as when the whole result is delivered to the
client (`--result-mode full`, the default); in modes `count` and `stream-count` the checksum is
not computed and the report carries `null`.

A missing binary is an ERROR, not a skip. Build:
CARGO_BUILD_JOBS=1 cargo build --bins
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import polars as pl
import pytest

from tests.support.flight_receivers import STREAM_END_MARKER, CountingReceiver, FailingReceiver
from tests.support.kernels import kernels_dir
from tests.support.ops import OPS, OUTPUT_COLUMNS, UNARY_OPS
from tests.test_ballista_parquet import BALLISTA_DIR, check_result, op_args, run_client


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


@pytest.mark.parametrize("op", OPS)
def test_stream_modes_match_full(op, parquet_dirs):
    args = scenario_args(op, parquet_dirs)
    full = report(args)
    count = report([*args, "--result-mode", "stream-count"])
    checksum = report([*args, "--result-mode", "stream-checksum"])
    assert count["rows"] == full["rows"]
    assert count["checksum"] is None
    assert checksum["rows"] == full["rows"]
    assert checksum["checksum"] == full["checksum"]
    for r, mode in ((count, "stream-count"), (checksum, "stream-checksum")):
        extra = r["extra"]
        assert extra["result_mode"] == mode
        assert extra["receiver"] == "rust"
        assert extra["stream_rows"] == full["rows"]
        assert extra["t_submit_unix"] <= extra["t_done_unix"]
        phases = r["phases"]
        assert 0 <= phases["first_batch_s"] <= phases["last_batch_s"] <= r["t_total_s"]


def stream_to(url: str, token: int) -> list[str]:
    return ["--result-mode", "stream-count", "--stream-to", url, "--stream-token", f"{token:x}"]


def test_stream_to_external_receiver(parquet_dirs):
    args = scenario_args("overlap", parquet_dirs)
    full = report(args)
    token = 0x00C0_FFEE_0000_0001
    receiver = CountingReceiver(token)
    try:
        r = report([*args, *stream_to(receiver.url, token)])
    finally:
        receiver.shutdown()
    assert receiver.errors == []
    assert receiver.rows == r["rows"] == full["rows"]
    assert receiver.streams
    assert r["checksum"] is None
    assert r["extra"]["receiver"] == "external"
    assert r["extra"]["stream_rows"] == full["rows"]
    assert r["extra"]["t_submit_unix"] <= r["extra"]["t_done_unix"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_stream_to_unreachable_endpoint_fails_fast(parquet_dirs):
    started = time.monotonic()
    r = run_client(
        [*scenario_args("overlap", parquet_dirs), *stream_to(f"grpc://127.0.0.1:{free_port()}", 0xFF)],
        env=env_with(),
        timeout=120,
    )
    assert r.returncode == 1, f"exit code {r.returncode}, stderr: {r.stderr[-3000:]}"
    assert time.monotonic() - started < 30
    assert "stream to grpc://127.0.0.1" in r.stderr, r.stderr[-3000:]


def test_stream_receiver_closing_mid_stream_fails(parquet_dirs):
    receiver = FailingReceiver()
    started = time.monotonic()
    try:
        r = run_client(
            [*scenario_args("overlap", parquet_dirs), *stream_to(receiver.url, 0xFF)],
            env=env_with(),
            timeout=120,
        )
    finally:
        receiver.shutdown()
    assert r.returncode == 1, f"exit code {r.returncode}, stderr: {r.stderr[-3000:]}"
    assert time.monotonic() - started < 30


def test_stream_receiver_killed_mid_stream_fails(parquet_dirs):
    """The receiver's process dies after the first message of a stream (no gRPC error, the
    connection breaks): the query fails with exit code 1, nothing hangs."""
    receiver = subprocess.Popen(
        [sys.executable, "-m", "tests.support.flight_receivers", "dying"],
        cwd=BALLISTA_DIR, stdout=subprocess.PIPE, text=True,
    )
    try:
        port = int(receiver.stdout.readline())
        started = time.monotonic()
        r = run_client(
            [*scenario_args("overlap", parquet_dirs), *stream_to(f"grpc://127.0.0.1:{port}", 0xFF)],
            env=env_with(),
            timeout=120,
        )
        assert receiver.wait(timeout=10) != 0, "the receiver did not die"
    finally:
        receiver.kill()
        receiver.wait()
    assert r.returncode == 1, f"exit code {r.returncode}, stderr: {r.stderr[-3000:]}"
    assert time.monotonic() - started < 30


def test_stream_explain_shows_the_stream_sink(parquet_dirs, tmp_path):
    plan = tmp_path / "plan.txt"
    r = run_client(
        [*scenario_args("overlap", parquet_dirs), "--result-mode", "stream-count", "--explain-analyze", str(plan)],
        env=env_with(),
    )
    assert r.returncode == 0, f"exit code {r.returncode}, stderr: {r.stderr[-3000:]}"
    assert "ResultStreamExec: op=overlap" in plan.read_text()


def test_end_marker_matches_the_sender():
    # The sender is the Flight transport of genomics-interval-kernels (feature `flight`).
    source = (kernels_dir() / "src" / "flight_stream.rs").read_text()
    assert f'STREAM_END_MARKER: &[u8] = b"{STREAM_END_MARKER.decode()}";' in source


@pytest.mark.parametrize("op", OPS)
def test_parquet_mode_writes_the_whole_result(op, parquet_dirs, tmp_path):
    """Result mode parquet: every task of the last stage writes its part of the result to its own
    file; together the files hold the result of mode A (rows and checksum), in the normalized
    schema."""
    args = scenario_args(op, parquet_dirs)
    checksum = report([*args, "--result-mode", "checksum"])
    out = tmp_path / "out"
    out.mkdir()
    r = report([*args, "--result-mode", "parquet", "--parquet-dir", str(out)])
    files = sorted(out.glob("*.parquet"))
    # One file per partition of the last stage: the BIO_TARGET_PARTITIONS (4) parts of the probe
    # input, one task for merge's final phase.
    assert len(files) == (1 if op in UNARY_OPS else 4), [f.name for f in files]
    df = pl.read_parquet(files)
    assert r["rows"] == checksum["rows"] == df.height
    assert tuple(df.columns) == OUTPUT_COLUMNS[op]
    assert r["checksum"] is None
    assert r["extra"]["result_mode"] == "parquet"
    assert r["extra"]["sync_s"] >= 0
    merged = tmp_path / "merged.parquet"
    df.write_parquet(merged)
    c = run_client(["--op", op, "--checksum", str(merged)], env=env_with())
    assert c.returncode == 0, c.stderr
    assert json.loads(c.stdout)["checksum"] == checksum["checksum"]


@pytest.mark.parametrize(
    "extra_args, message",
    [
        (["--result-mode", "parquet"], "--parquet-dir"),
        (["--result-mode", "count", "--parquet-dir", "."], "--parquet-dir"),
        (["--result-mode", "parquet", "--parquet-dir", "missing-directory"], "--parquet-dir"),
        (["--result-mode", "parquet", "--parquet-dir", "NOT_EMPTY"], "not empty"),
        (["--result-mode", "parquet", "--parquet-dir", "EMPTY", "--output", "x.parquet"], "cannot be combined with --output"),
    ],
)
def test_parquet_cli_usage_errors(extra_args, message, parquet_dirs, tmp_path):
    empty, not_empty = tmp_path / "empty", tmp_path / "not_empty"
    empty.mkdir()
    not_empty.mkdir()
    (not_empty / "part-old-0.parquet").write_bytes(b"")
    extra_args = [{"EMPTY": str(empty), "NOT_EMPTY": str(not_empty)}.get(a, a) for a in extra_args]
    r = run_client([*scenario_args("overlap", parquet_dirs), *extra_args], env=env_with())
    assert r.returncode == 2, f"exit code {r.returncode}, stderr: {r.stderr}"
    assert message in r.stderr
    assert r.stdout == ""
