//! polars-bio genomic interval operations in distributed mode (Apache Ballista).
//!
//! The library target exists so that the binaries in `src/bin/` can share code with
//! `main.rs` - files in `src/bin/` are separate crate roots and cannot import
//! anything from `main.rs`.
//!
//! The engine-independent part - the kernels, the index, the planning of an operation, the result
//! sink of mode A, the checksum - lives in the `genomics-interval-kernels` crate (the same code
//! runs in sail-genomics); this crate adds what is Ballista's: the probe input split into row
//! ranges, the codecs, the table functions, the result stream, the cluster and the binaries.
//!
//! Module map:
//! - `codec_io`        - binary encoding primitives shared by the codecs
//! - `bio_phys_codec`  - `BioRangesPhysicalCodec`: serialization of the range-operation nodes
//! - `cli`             - strict flag parsing shared by the binaries
//! - `cluster`         - codecs and session state shared by the client and the nodes
//! - `dist_options`    - `DistOptions`: result mode and index options of a query
//! - `dist_payload`    - `DistQuery` and the encoding of the operations' parameters (`PayloadCodec`)
//! - `dist_provider`   - `DistBioProvider`: a TableProvider planning an operation with the kernels
//! - `logical_codec`   - `BioDistLogicalCodec`: provider serialization (client -> scheduler)
//! - `physical_codec`  - `IntervalJoinPhysicalCodec`: IntervalJoinExec serialization
//! - `result_parquet`  - `ResultParquetExec`: result mode parquet (every task writes its part to a Parquet file)
//! - `result_stream`   - `ResultStreamExec`: result mode stream (the result sent to the client over Flight)
//! - `row_range`       - equal split of the probe input into row ranges (`RowRangeParquetSource`, `RowRangeProbe`)
//! - `dist_udtf`       - registration of the operations as SQL table functions
//! - `flight_stream`   - result mode stream: the Flight sender of the tasks and the client's receiver
//! - `runner`          - session configuration, SQL, running, proof of distribution
//! - `scenario`        - a benchmark scenario -> SQL in the normalized schema

pub mod bio_phys_codec;
pub mod cli;
pub mod cluster;
pub mod codec_io;
pub mod dist_options;
pub mod dist_payload;
pub mod dist_provider;
pub mod dist_udtf;
/// The Flight transport of result mode stream, shared with sail-genomics (genomics-interval-kernels,
/// feature `flight`).
pub use genomics_interval_kernels::flight_stream;
pub mod logical_codec;
pub mod physical_codec;
pub mod result_parquet;
pub mod result_stream;
pub mod row_range;
pub mod runner;
pub mod scenario;

pub use dist_payload::{Cols, DistOp, DistPayload, TableRef};
