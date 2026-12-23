//! Ballista runner for the benchmark tool.
//!
//! Runs ONE scenario on the given data - a file or a directory of Parquet files
//! (the databio-8p datasets) or CSV - and prints ONE JSON line to stdout:
//! `{"rows": N, "checksum": "0x…", "t_total_s": T, "phases": {"first_batch_s": F}, "extra":
//! {"target_partitions": P, "checksum_s": C}, "peak_rss_bytes": M}`.
//!
//! - time: from sending the query (`ctx.sql`) to receiving the last batch - excluding process
//!   start-up; Ballista connects to the scheduler and to the executors while the query runs, so the
//!   connections are inside the time; `phases.first_batch_s` - time to the first batch;
//! - checksum: `checksum.rs`, computed AFTER the clock is stopped, on the batches held in
//!   memory; its time is `extra.checksum_s`;
//! - peak memory: VmHWM of this process, the counter reset right before the query;
//! - `extra.target_partitions`: the number of session partitions (`BIO_TARGET_PARTITIONS`).
//!
//! The result is held in client memory (in the normalized schema, `scenario.rs`) until the
//! timing ends - in result mode `full` (the default). `--result-mode count|checksum` is result
//! mode A: the result stays on the executors, each partition of the last stage returns one row
//! with its row count (and, in `checksum`, its partial checksum; `result_sink.rs`), and the
//! client adds them up - nothing of the result is held, `checksum` is `null` in mode `count`,
//! and `extra.checksum_s` is 0 (the checksum is computed on the executors, inside the timing).
//! `extra.result_mode` names the mode. `--result-mode stream-count|stream-checksum` is mode
//! `stream`: every partition of the last stage sends its batches to a Flight receiver while they
//! are computed; the receiver counts them (and, in `stream-checksum`, computes the checksum).
//! The receiver is built into this client, or is external (`--stream-to URL --stream-token
//! HEX`, e.g. the Python runner of the benchmark). With the built-in receiver `rows` and
//! `checksum` are the receiver's, checked against the sum of the rows the tasks report
//! (`extra.stream_rows`), `phases.first_batch_s` and `phases.last_batch_s` are the first and the
//! last received batch, and the timing ends with the later of the query's end and the last
//! received batch (the query ends after its last stream: Ballista's job status and the summary
//! rows come after the last batch). With an external receiver
//! `rows` is the tasks' sum, `checksum` is `null` and the timing ends with the query; the external
//! receiver keeps its own clock from `extra.t_submit_unix` (wall-clock seconds when the query
//! is sent) to its last batch, and checks its rows against `rows`. `extra.receiver` is `rust` or
//! `external`; `extra.t_done_unix` is the wall-clock end of the query. `--result-mode parquet
//! --parquet-dir DIR` is mode `parquet`: every partition of the last stage writes its result to its
//! own Parquet file in DIR (an existing, empty directory; `result_parquet.rs`) and returns one
//! row with its row count; the timing ends with the last of these rows (every file closed), then
//! `sync` writes the files to the disk and its time is `extra.sync_s`; `checksum` is `null`.
//! Cluster mode as in `dist_ops`:
//! `BALLISTA_SCHEDULER_URL` -> an external scheduler, unset -> in-process standalone.
//! `--output` additionally writes the result to Parquet (correctness tests).
//!
//! `--checksum FILE --op OP` computes only the checksum of a Parquet file in the normalized
//! schema, without an engine - a test of agreement with `tests/support/checksum.py`.
//!
//! `--version-info` prints the Ballista and DataFusion versions and the Ballista settings read
//! from the cluster configuration (`cluster::bio_ballista_config`) - a single source for tests
//! and documentation.
//!
//! Exit codes: 0 - success, 1 - execution error, 2 - bad arguments or environment.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ballista_core::extension::SessionConfigExt;
use ballista_genomics::bench::{
    Report, StreamReport, SummaryTotals, add_up_summary_rows, checksum_file, collect_result, explain_text,
    kernels_source, parquet_dir, peak_rss_bytes, reset_peak_rss, scenario_from_flags, sync_files,
};
use ballista_genomics::cli::{optional, parse_flags, required};
use ballista_genomics::cluster::bio_ballista_config;
use ballista_genomics::dist_options::{
    fresh_query_id, result_mode_from_cli, DistOptions, ReceiveMode, ResultMode, StreamEndpoint,
};
use ballista_genomics::flight_stream::StreamReceiver;
use ballista_genomics::dist_udtf::remove_issued_index_dirs;
use ballista_genomics::runner::{connect_with_options, grpc_max_message_bytes, target_partitions};
use ballista_genomics::scenario::Scenario;
use ballista_genomics::DistOp;
use datafusion::error::{DataFusionError, Result};
use datafusion::prelude::SessionContext;

const USAGE: &str = "usage:
  bench_client --op <overlap|nearest|coverage|merge|subtract> --left <PATH>
               [--right <PATH>] [--cols <contig,start,end>] [--output <FILE.parquet>]
               [--result-mode <MODE>] [--stream-to <URL> --stream-token <HEX>] [--parquet-dir <DIR>]
  bench_client --op <OPERATION> --checksum <FILE.parquet>
  bench_client --op <OPERATION> --left <PATH> [--right <PATH>] [--cols <contig,start,end>]
               [--result-mode <MODE>] --explain-analyze <FILE.txt>
  bench_client --version-info
  PATH: a Parquet (or CSV) file or a directory of them; --right for operations other than merge.
  Default --cols: contig,pos_start,pos_end (databio-8p datasets).
  --result-mode: full (default) - the whole result to the client; count / checksum - result
  mode A: one row per partition of the last stage with its row count (and partial checksum),
  added up by the client (not with --output); stream-count / stream-checksum - mode stream:
  the last stage sends the result over Arrow Flight to a receiver that counts the rows (and
  computes the checksum), built into this client unless --stream-to is given.
  parquet - mode parquet: every task of the last stage writes its part of the result to its own
  Parquet file in --parquet-dir (an existing, empty directory); `sync` after the clock, its time
  in extra.sync_s.
  --stream-to, --stream-token: an external receiver (grpc://HOST:PORT) and the token of the run
  (hexadecimal u64) - both or neither, only with stream-count / stream-checksum.
  --checksum: checksum of a file in the normalized schema, without running an operation.
  --explain-analyze: write the EXPLAIN ANALYZE plan (with operator metrics) to a file instead of
  measuring; stdout: {\"explain_bytes\": N}.
  --version-info: Ballista and DataFusion versions and the Ballista settings of the cluster
  configuration, as one JSON line.
  Environment: BALLISTA_SCHEDULER_URL (cluster), BIO_TARGET_PARTITIONS (≥ 2, default 4),
  BALLISTA_GRPC_MAX_MESSAGE_BYTES (16 MiB .. 4 GiB - 1, default 512 MiB),
  BIO_INDEX_MODE (shared|local), BIO_OVERLAP_INDEX_SIDE (smaller|right), BIO_INDEX_DIR.";

enum Mode {
    /// One scenario on the engine; optionally writes the result to Parquet.
    /// In mode `stream`, `receive` is the receiver's mode and `options.stream_endpoint` an
    /// external receiver (`None` -> the built-in one).
    Run {
        scenario: Scenario,
        output: Option<String>,
        options: DistOptions,
        receive: Option<ReceiveMode>,
    },
    /// Only the checksum of a file in the normalized schema.
    Checksum { op: DistOp, file: String },
    /// The scenario's EXPLAIN ANALYZE plan written to a file (an extra, unmeasured run).
    Explain { scenario: Scenario, file: String, options: DistOptions, receive: Option<ReceiveMode> },
    /// Ballista versions and settings from the cluster configuration, without connecting to a cluster.
    VersionInfo,
}

fn parse(args: &[String]) -> std::result::Result<Mode, String> {
    let flags = parse_flags(
        args,
        &[
            "--op", "--left", "--right", "--cols", "--output", "--checksum", "--explain-analyze",
            "--result-mode", "--stream-to", "--stream-token", "--parquet-dir",
        ],
        &["--version-info"],
    )?;
    if flags.contains_key("--version-info") {
        if let Some(other) = flags.keys().find(|f| f.as_str() != "--version-info") {
            return Err(format!("--version-info cannot be combined with {other}"));
        }
        // The cluster configuration reads environment variables: an error = exit code 2, as in the other modes.
        target_partitions()?;
        grpc_max_message_bytes()?;
        return Ok(Mode::VersionInfo);
    }
    let op_name: String = required(&flags, "--op")?;
    let op = DistOp::from_cli(&op_name).ok_or_else(|| format!("unknown operation: {op_name}"))?;
    if let Some(file) = optional::<String>(&flags, "--checksum")? {
        if let Some(other) =
            [
                "--left", "--right", "--cols", "--output", "--explain-analyze", "--result-mode",
                "--stream-to", "--stream-token", "--parquet-dir",
            ]
            .into_iter()
            .find(|f| flags.contains_key(*f))
        {
            return Err(format!("--checksum cannot be combined with {other}"));
        }
        return Ok(Mode::Checksum { op, file });
    }
    // An environment variable is also input: an error = exit code 2, before anything starts.
    target_partitions()?;
    grpc_max_message_bytes()?;
    let (result_mode, receive) = match optional::<String>(&flags, "--result-mode")? {
        None => (ResultMode::Full, None),
        Some(m) => result_mode_from_cli(&m).ok_or_else(|| format!("unknown result mode: {m}"))?,
    };
    let mut options = DistOptions::from_env()?.with_result_mode(result_mode);
    if let Some(endpoint) = external_receiver(&flags, result_mode)? {
        options = options.with_stream_endpoint(endpoint);
        options.validate().map_err(|e| e.to_string())?;
    }
    if let Some(dir) = parquet_dir(&flags, result_mode)? {
        options = options.with_parquet_dir(dir);
        options.validate().map_err(|e| e.to_string())?;
    }
    let scenario = scenario_from_flags(op, &flags)?;
    let output = optional(&flags, "--output")?;
    if output.is_some() && result_mode.returns_summary() {
        return Err(format!(
            "--result-mode {} cannot be combined with --output",
            result_mode.as_str()
        ));
    }
    match optional::<String>(&flags, "--explain-analyze")? {
        Some(_) if output.is_some() => Err("--explain-analyze cannot be combined with --output".to_string()),
        Some(file) => Ok(Mode::Explain { scenario, file, options, receive }),
        None => Ok(Mode::Run { scenario, output, options, receive }),
    }
}

/// `--stream-to URL --stream-token HEX`: both or neither, only in mode `stream`.
fn external_receiver(
    flags: &ballista_genomics::cli::Flags,
    result_mode: ResultMode,
) -> std::result::Result<Option<StreamEndpoint>, String> {
    let url = optional::<String>(flags, "--stream-to")?;
    let token = optional::<String>(flags, "--stream-token")?;
    if (url.is_some() || token.is_some()) && result_mode != ResultMode::Stream {
        return Err(format!(
            "--stream-to and --stream-token need --result-mode stream-count or stream-checksum, not {}",
            result_mode.as_str()
        ));
    }
    match (url, token) {
        (None, None) => Ok(None),
        (Some(_), None) => Err("--stream-to needs --stream-token".to_string()),
        (None, Some(_)) => Err("--stream-token needs --stream-to".to_string()),
        (Some(url), Some(token)) => {
            let token = u64::from_str_radix(&token, 16).map_err(|_| {
                format!("--stream-token: expected a hexadecimal u64, got {token:?}")
            })?;
            Ok(Some(StreamEndpoint { url, token }))
        }
    }
}

/// Ballista logs on stderr - only when `RUST_LOG` is set (diagnostics; stdout is the
/// protocol, and by default stderr should contain only the error message).
fn init_logging() {
    if std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .init();
    }
}

/// The `--result-mode` value of a mode.
fn result_mode_name(mode: ResultMode, receive: Option<ReceiveMode>) -> &'static str {
    match (mode, receive) {
        (ResultMode::Stream, Some(ReceiveMode::Checksum)) => "stream-checksum",
        (ResultMode::Stream, _) => "stream-count",
        (mode, _) => mode.as_str(),
    }
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// A token for the streams of one run: the time, the process id and a counter, folded to 64 bits.
fn fresh_stream_token() -> u64 {
    let id = fresh_query_id();
    (id as u64) ^ ((id >> 64) as u64)
}

async fn run(
    scenario: &Scenario,
    output: Option<&str>,
    options: DistOptions,
    receive: Option<ReceiveMode>,
) -> Result<Report> {
    match options.result_mode {
        ResultMode::Count | ResultMode::Checksum => return run_result_mode_a(scenario, options).await,
        ResultMode::Parquet => return run_result_mode_parquet(scenario, options).await,
        ResultMode::Stream => {
            let receive = receive
                .ok_or_else(|| DataFusionError::Internal("result mode stream without a receiver mode".into()))?;
            let external = options.stream_endpoint.clone();
            return run_stream(scenario, options, receive, external).await;
        }
        ResultMode::Full => {}
    }
    let ctx = connect_with_options(options).await?;
    let target_partitions = ctx.state().config().target_partitions();
    reset_peak_rss()?;
    let t0 = Instant::now();
    let stream = ctx.sql(&scenario.sql()).await?.execute_stream().await?;
    collect_result(stream, t0, scenario.op, target_partitions, output).await
}

/// The summary rows `{rows, checksum}` of the partitions of the last stage (mode A and the modes
/// stream and parquet), added up.
async fn summary_rows(ctx: &SessionContext, scenario: &Scenario, t0: Instant) -> Result<SummaryTotals> {
    let stream = ctx.sql(&scenario.result_mode_sql()).await?.execute_stream().await?;
    add_up_summary_rows(stream, t0).await
}

/// Result mode A: the client receives one row `{rows, checksum}` per partition of the last
/// stage and adds them up; the timing ends with the last of these rows.
async fn run_result_mode_a(scenario: &Scenario, options: DistOptions) -> Result<Report> {
    let mode = options.result_mode;
    let ctx = connect_with_options(options).await?;
    let target_partitions = ctx.state().config().target_partitions();
    reset_peak_rss()?;
    let t0 = Instant::now();
    let totals = summary_rows(&ctx, scenario, t0).await?;
    let total = t0.elapsed();
    Ok(Report::of_summary(scenario.op, mode, &totals, total, target_partitions, peak_rss_bytes()?))
}

/// Result mode parquet: every task of the last stage writes its part of the result to its own file
/// in `options.parquet_dir` and returns one row `{rows, null}`; the client adds the rows up. The
/// timing ends with the last of these rows - every task has closed its file by then. After the
/// clock, `sync` writes the files' pages to the disk; its time is `sync_s` (`extra.sync_s`).
async fn run_result_mode_parquet(scenario: &Scenario, options: DistOptions) -> Result<Report> {
    let ctx = connect_with_options(options).await?;
    let target_partitions = ctx.state().config().target_partitions();
    reset_peak_rss()?;
    let t0 = Instant::now();
    let totals = summary_rows(&ctx, scenario, t0).await?;
    let total = t0.elapsed();
    let peak_rss_bytes = peak_rss_bytes()?;
    let sync_s = Some(sync_files()?);
    let mode = ResultMode::Parquet;
    Ok(Report { sync_s, ..Report::of_summary(scenario.op, mode, &totals, total, target_partitions, peak_rss_bytes) })
}

/// Result mode stream: the tasks of the last stage send the result to a Flight receiver - the
/// built-in one (`external` = `None`) or an external one - and return one row each with the
/// number of rows they sent. See the module documentation for what the report carries.
async fn run_stream(
    scenario: &Scenario,
    options: DistOptions,
    receive: ReceiveMode,
    external: Option<StreamEndpoint>,
) -> Result<Report> {
    let (receiver, endpoint) = match external {
        Some(endpoint) => (None, endpoint),
        None => {
            let receiver = StreamReceiver::start(scenario.op, receive, fresh_stream_token()).await?;
            let endpoint = receiver.endpoint();
            (Some(receiver), endpoint)
        }
    };
    let ctx = connect_with_options(options.with_stream_endpoint(endpoint)).await?;
    let target_partitions = ctx.state().config().target_partitions();
    reset_peak_rss()?;
    let t_submit_unix = unix_now();
    let t0 = Instant::now();
    let SummaryTotals { rows: stream_rows, first_row, .. } = summary_rows(&ctx, scenario, t0).await?;
    let done = t0.elapsed();
    let t_done_unix = t_submit_unix + done.as_secs_f64();
    let (rows, checksum, first_batch, last_batch, total, receiver_name) = match receiver {
        None => (stream_rows, None, first_row.unwrap_or(done), None, done, "external"),
        Some(receiver) => {
            let summary = receiver.finish(stream_rows).await?;
            let since_t0 = |at: Option<Instant>| at.map(|at| at.saturating_duration_since(t0));
            let last_batch = since_t0(summary.last_batch).unwrap_or(done);
            (
                summary.rows,
                summary.checksum.map(|c| c.hex()),
                since_t0(summary.first_batch).unwrap_or(done),
                Some(last_batch),
                done.max(last_batch),
                "rust",
            )
        }
    };
    Ok(Report {
        rows,
        checksum,
        result_mode: result_mode_name(ResultMode::Stream, Some(receive)),
        t_total_s: total.as_secs_f64(),
        first_batch_s: first_batch.as_secs_f64(),
        last_batch_s: last_batch.map(|d| d.as_secs_f64()),
        checksum_s: 0.0,
        target_partitions,
        peak_rss_bytes: peak_rss_bytes()?,
        stream: Some(StreamReport { receiver: receiver_name, t_submit_unix, t_done_unix, stream_rows }),
        sync_s: None,
    })
}

/// An extra, unmeasured run: the EXPLAIN ANALYZE plan with operator metrics, written to a
/// file. Returns the number of bytes written. In result mode A the plan includes the sink; in
/// mode stream the plan's tasks send their result, to the built-in receiver unless `--stream-to`
/// names one (the received rows are not checked: the run is not measured); in mode parquet they
/// write a full set of result files into `--parquet-dir`, which is not empty afterwards.
async fn explain(
    scenario: &Scenario,
    file: &str,
    options: DistOptions,
    receive: Option<ReceiveMode>,
) -> Result<usize> {
    let receiver = match (options.result_mode, &options.stream_endpoint) {
        (ResultMode::Stream, None) => Some(
            StreamReceiver::start(scenario.op, receive.unwrap_or(ReceiveMode::Count), fresh_stream_token())
                .await?,
        ),
        _ => None,
    };
    let options = match &receiver {
        Some(receiver) => options.with_stream_endpoint(receiver.endpoint()),
        None => options,
    };
    let sql = if options.result_mode.returns_summary() {
        scenario.result_mode_sql()
    } else {
        scenario.sql()
    };
    let ctx = connect_with_options(options).await?;
    let batches = ctx
        .sql(&format!("EXPLAIN ANALYZE {sql}"))
        .await?
        .collect()
        .await?;
    let text = explain_text(&batches);
    std::fs::write(file, &text)?;
    Ok(text.len())
}

/// Ballista versions and settings read from the same configuration that the client,
/// scheduler and executors get (`bio_ballista_config`), not from constants - a test compares
/// them with the values documented in the technical description.
fn version_info() -> String {
    let config = bio_ballista_config();
    let ballista = config.ballista_config();
    let codec = match ballista.shuffle_compression_codec() {
        Ok(None) => "none".to_string(),
        Ok(Some(codec)) => format!("{codec:?}").to_lowercase(),
        Err(e) => format!("invalid: {e}"),
    };
    format!(
        "{{\"ballista\": \"{}\", \"datafusion\": \"{}\", \"adaptive_query_planner\": {}, \
         \"max_partitions_per_task\": {}, \"share_file_statistics_cache\": {}, \
         \"grpc_client_max_message_size\": {}, \"coalesce_enabled\": {}, \
         \"shuffle_compression_codec\": \"{}\", \"coitrees_variant\": \"{}\", \"kernels_source\": \"{}\"}}",
        ballista_core::BALLISTA_VERSION,
        datafusion::DATAFUSION_VERSION,
        config.ballista_adaptive_query_planner_enabled(),
        ballista.max_partitions_per_task(),
        ballista.share_file_statistics_cache(),
        config.ballista_grpc_client_max_message_size(),
        ballista.coalesce_enabled(),
        codec,
        genomics_interval_kernels::COITREE_VARIANT,
        kernels_source(env!("KERNELS_LOCK_SOURCE")),
    )
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Parsing ONLY first (exit code 2), then running (exit code 1) - as in ballista_node.
    let mode = parse(&args).unwrap_or_else(|msg| {
        eprintln!("error: {msg}\n{USAGE}");
        std::process::exit(2);
    });
    init_logging();
    let line = match mode {
        Mode::Checksum { op, file } => checksum_file(op, &file).await.map(|c| {
            format!("{{\"rows\": {}, \"checksum\": \"{}\"}}", c.rows(), c.hex())
        }),
        Mode::Explain { scenario, file, options, receive } => explain(&scenario, &file, options, receive)
            .await
            .map(|bytes| format!("{{\"explain_bytes\": {bytes}}}")),
        Mode::VersionInfo => Ok(version_info()),
        Mode::Run { scenario, output, options, receive } => {
            run(&scenario, output.as_deref(), options, receive).await.map(|report| report.to_json())
        }
    };
    // The client's queries have finished: their index files are no longer needed.
    remove_issued_index_dirs();
    match line {
        Ok(line) => println!("{line}"),
        Err(e) => {
            eprintln!("bench_client: {e}");
            std::process::exit(1);
        }
    }
}
