//! A common "run harness" for all distributed operations: one session
//! configuration, one place holding the SQL, one place that writes the
//! result and the proof of distribution.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ballista::prelude::SessionContextExt;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::error::{DataFusionError, Result};
use datafusion::prelude::SessionContext as DFSessionContext;

pub use genomics_interval_kernels::distributed::config::{
    DEFAULT_TARGET_PARTITIONS, TARGET_PARTITIONS_ENV, bio_session_config, target_partitions,
};

use crate::bench::explain_text;
use crate::cluster::{bio_ballista_config, bio_session_state};
use crate::dist_options::DistOptions;
use crate::dist_payload::{DistOp, DistOpCodec};
use crate::dist_udtf::DistTableFunction;

/// Address of an external scheduler (e.g. `df://localhost:50050`). A non-empty value
/// -> the client connects to a cluster of separate processes (`ballista_node`); empty
/// or unset -> the standalone mode (scheduler + executor in-process).
pub const SCHEDULER_URL_ENV: &str = "BALLISTA_SCHEDULER_URL";

/// Directory for the result and the EXPLAIN ANALYZE plan; empty or unset -> `output`.
/// Tests of the separate-process cluster pass their own directory so as not to overwrite
/// the files that the standalone-mode tests rely on.
pub const OUTPUT_DIR_ENV: &str = "DIST_OUTPUT_DIR";

fn output_dir() -> PathBuf {
    match std::env::var(OUTPUT_DIR_ENV) {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => PathBuf::from("output"),
    }
}

/// Address of the external scheduler from `BALLISTA_SCHEDULER_URL`; an empty value = unset.
pub fn scheduler_url() -> Option<String> {
    std::env::var(SCHEDULER_URL_ENV).ok().filter(|url| !url.is_empty())
}

/// The gRPC message size limit (bytes) of the client, scheduler and executors. Task plans
/// carry no data (a few KB, `indexed_probe.rs`); the limit was raised when nearest and coverage
/// still carried the indexed table in the plan, and is kept so that all processes agree on it.
/// The orchestrator passes the same value to all cluster processes and to the client.
pub const GRPC_MAX_MESSAGE_ENV: &str = "BALLISTA_GRPC_MAX_MESSAGE_BYTES";
pub const DEFAULT_GRPC_MAX_MESSAGE_BYTES: usize = 512 * 1024 * 1024;
/// The smallest allowed value - Ballista's default limit; a lower one would break ordinary messages.
pub const MIN_GRPC_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// The value of `BALLISTA_GRPC_MAX_MESSAGE_BYTES`: an integer from 16 MiB to `u32::MAX` (the
/// configuration fields of Ballista's gRPC servers are u32); unset or empty -> 512 MiB. The
/// binaries validate it at start-up.
pub fn grpc_max_message_bytes() -> std::result::Result<usize, String> {
    match std::env::var(GRPC_MAX_MESSAGE_ENV) {
        Ok(v) if !v.is_empty() => v
            .parse::<usize>()
            .ok()
            .filter(|n| (MIN_GRPC_MAX_MESSAGE_BYTES..=u32::MAX as usize).contains(n))
            .ok_or_else(|| {
                format!(
                    "{GRPC_MAX_MESSAGE_ENV}: expected an integer from {MIN_GRPC_MAX_MESSAGE_BYTES} \
                     to {}, got {v:?}",
                    u32::MAX
                )
            }),
        _ => Ok(DEFAULT_GRPC_MAX_MESSAGE_BYTES),
    }
}

/// A bio-enabled Ballista client session with the `dist_*` functions registered:
/// an external scheduler when an address is given, otherwise in-process standalone.
/// Prints nothing to stdout - the stdout of `bench_client` is the protocol.
/// `connect_with_options` with the query options from the environment
/// (`DistOptions::from_env`, result mode `full`).
pub async fn connect_from_env() -> Result<DFSessionContext> {
    let options = DistOptions::from_env().map_err(DataFusionError::Configuration)?;
    connect_with_options(options).await
}

/// A client session (remote or standalone, see `scheduler_url`) with the `dist_*` table
/// functions registered with the given query options.
pub async fn connect_with_options(options: DistOptions) -> Result<DFSessionContext> {
    // The client session MUST be bio-enabled (new_with_bio), and the configuration must
    // have both codecs - see cluster.rs. The standalone scheduler gets the same state.
    let state = bio_session_state(bio_ballista_config())?;
    let ctx = match scheduler_url() {
        Some(url) => DFSessionContext::remote_with_state(&url, state).await?,
        None => DFSessionContext::standalone_with_state(state).await?,
    };
    for o in DistOp::ALL {
        ctx.register_udtf(o.udtf_name(), Arc::new(DistTableFunction::new(o, options.clone())));
    }
    Ok(ctx)
}

pub struct OpSpec {
    pub sql: String,
    pub output_csv: &'static str,
    pub explain_txt: &'static str,
    pub title: &'static str,
}

pub fn op_definition(op: DistOp) -> OpSpec {
    match op {
        DistOp::Overlap => OpSpec {
            sql: "SELECT left_chrom AS chrom, \
                         left_start AS start_a, left_end AS end_a, left_name AS name_a, \
                         right_start AS start_b, right_end AS end_b, right_name AS name_b \
                  FROM dist_overlap('intervals_a', 'data/intervals_a.csv', \
                                    'intervals_b', 'data/intervals_b.csv', \
                                    'chrom', 'start', 'end', 'strict') \
                  ORDER BY chrom, start_a, start_b"
                .to_string(),
            output_csv: "dist_overlap_result.csv",
            explain_txt: "dist_overlap_explain.txt",
            title: "dist_overlap + COITrees, fully distributed",
        },
        DistOp::Merge => OpSpec {
            // The data is deliberately split into TWO files (data/parts_a/): the overlapping
            // gene_A1=[100,200) and gene_A2=[150,300) are in DIFFERENT files, so they are in
            // different parts, and the correct result [100,300) appears ONLY if the second
            // phase glues the parts' merged intervals (`two_phase_merge.rs`). Otherwise the
            // result would have two intervals instead of one - the correctness test would fail
            // loudly.
            sql: "SELECT * FROM dist_merge('intervals_a', 'data/parts_a', \
                                           'chrom', 'start', 'end', 0, 'strict') \
                  ORDER BY chrom, start"
                .to_string(),
            output_csv: "dist_merge_result.csv",
            explain_txt: "dist_merge_explain.txt",
            title: "dist_merge, fully distributed (two phases, no shuffle of the input)",
        },
        DistOp::Subtract => OpSpec {
            // df2 (intervals_b) is indexed once, df1 is streamed in equal parts through the
            // index (`streaming_subtract.rs`): one stage, no shuffle of either input.
            sql: "SELECT * FROM dist_subtract('intervals_a', 'data/parts_a', \
                                              'intervals_b', 'data/parts_b', \
                                              'chrom', 'start', 'end', 'strict') \
                  ORDER BY chrom, start"
                .to_string(),
            output_csv: "dist_subtract_result.csv",
            explain_txt: "dist_subtract_explain.txt",
            title: "dist_subtract, fully distributed (indexed df2, df1 in equal parts)",
        },
        DistOp::Nearest => OpSpec {
            // The indexed probe (indexed_probe.rs): the left (indexed) table is indexed once,
            // the RIGHT side is read in equal parts, one stage. The arguments (k=1, include_overlaps, compute_distance, 'strict')
            // mirror nearest_local.rs 1:1; 'strict' = 0-based data.
            //
            // ORIENTATION: the result has ONE row per row of the RIGHT table, with the
            // nearest neighbour from the left - the opposite of pb.nearest(A, B), which gives
            // a row per interval of A. Therefore A is the right (queried) side and B the left
            // (indexed) one. The sides used to be swapped, and the agreement test
            // with pb passed by accident (5 x 5 intervals, all distances 0).
            sql: "SELECT * FROM dist_nearest('intervals_b', 'data/parts_b', \
                                             'intervals_a', 'data/parts_a', \
                                             1, true, true, \
                                             'chrom', 'start', 'end', 'strict') \
                  ORDER BY right_chrom, right_start"
                .to_string(),
            output_csv: "dist_nearest_result.csv",
            explain_txt: "dist_nearest_explain.txt",
            title: "dist_nearest, fully distributed (indexed probe)",
        },
        DistOp::Coverage => OpSpec {
            // REVERSED ARGUMENT CONVENTION (see coverage_local.rs):
            // pb.coverage(a, b) reports the coverage of the intervals of `a` by `b`,
            // whereas the SQL coverage('reads','targets',...) does the reverse. To get a
            // result identical to pb.coverage(INTERVALS_A, INTERVALS_B), we call it
            // with intervals_b as 'reads' and intervals_a as 'targets' -
            // exactly like coverage_local.rs.
            sql: "SELECT * FROM dist_coverage('intervals_b', 'data/parts_b', \
                                              'intervals_a', 'data/parts_a', \
                                              'chrom', 'start', 'end', 'strict') \
                  ORDER BY chrom, start"
                .to_string(),
            output_csv: "dist_coverage_result.csv",
            explain_txt: "dist_coverage_explain.txt",
            title: "dist_coverage, fully distributed (indexed probe)",
        },
    }
}

pub async fn run(op: DistOp) -> Result<()> {
    let s = op_definition(op);

    println!("============================================================");
    println!("  {}", s.title);
    println!("============================================================\n");

    match scheduler_url() {
        Some(url) => println!("Connecting to external Ballista scheduler: {url}"),
        None => println!("Connecting to Ballista standalone (scheduler + executor in-proc)..."),
    }
    let ctx = connect_from_env().await?;
    println!("Ballista cluster ready.\n");

    let t0 = Instant::now();
    let result = ctx.sql(&s.sql).await?.collect().await?;
    let elapsed = t0.elapsed();

    println!("Time: {:.4}s", elapsed.as_secs_f64());
    for batch in &result {
        println!(
            "{}",
            datafusion::arrow::util::pretty::pretty_format_batches(std::slice::from_ref(batch))?
        );
    }
    println!("============================================================");

    let out_dir = output_dir();
    std::fs::create_dir_all(&out_dir)?;
    let output_csv = out_dir.join(s.output_csv);
    let explain_txt = out_dir.join(s.explain_txt);
    write_csv(&result, &output_csv)?;
    println!("Result written to {}", output_csv.display());

    // CHECKPOINT: a dump of the DISTRIBUTED plan split into query stages.
    // Ballista implements EXPLAIN ANALYZE so that it returns sections
    // `=========SuccessfulStage[stage_id=N, partitions=M]=========` with the operator
    // tree and per-stage metrics - the only machine-checkable proof that the
    // query was REALLY cut into stages and went through a shuffle, and did not
    // merely "run without an error". Assertions: tests/test_ballista_distribution_evidence.py
    match ctx.sql(&format!("EXPLAIN ANALYZE {}", s.sql)).await {
        Ok(df) => match df.collect().await {
            Ok(batches) => {
                std::fs::write(&explain_txt, explain_text(&batches))?;
                println!(
                    "Distributed plan (EXPLAIN ANALYZE) written to {}",
                    explain_txt.display()
                );
            }
            Err(e) => eprintln!("WARNING: EXPLAIN ANALYZE failed: {e}"),
        },
        Err(e) => eprintln!("WARNING: EXPLAIN ANALYZE could not be parsed: {e}"),
    }

    // The queries of this client have finished: their index files are no longer needed.
    crate::dist_udtf::remove_issued_index_dirs();
    Ok(())
}

fn write_csv(batches: &[RecordBatch], path: &Path) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut writer = datafusion::arrow::csv::WriterBuilder::new()
        .with_header(true)
        .build(file);
    for batch in batches {
        writer.write(batch)?;
    }
    Ok(())
}
