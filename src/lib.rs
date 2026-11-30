//! polars-bio genomic interval operations in distributed mode (Apache Ballista).
//!
//! The library target exists so that the binaries in `src/bin/` can share code with
//! `main.rs` - files in `src/bin/` are separate crate roots and cannot import
//! anything from `main.rs`.
//!
//! Module map:
//! - `codec_io`        - binary encoding primitives shared by the codecs
//! - `bio_phys_codec`  - `BioRangesPhysicalCodec`: serialization of the range-operation nodes
//! - `checksum`        - row-order-independent checksum of a result
//! - `cli`             - strict flag parsing shared by the binaries
//! - `cluster`         - codecs and session state shared by the client and the nodes
//! - `dist_options`    - `DistOptions`: result mode and index options of a query
//! - `dist_payload`    - `DistOp`, `DistPayload`, `DistQuery`: parameters of the operations
//! - `dist_provider`   - `DistBioProvider`: a TableProvider wrapping the vendored provider
//! - `logical_codec`   - `BioDistLogicalCodec`: provider serialization (client -> scheduler)
//! - `physical_codec`  - `IntervalJoinPhysicalCodec`: IntervalJoinExec serialization
//! - `result_sink`     - `ResultSinkExec`: result mode A (row count and checksum per partition)
//! - `result_stream`   - `ResultStreamExec`: result mode stream (the result sent to the client over Flight)
//! - `row_range`       - equal split of the probe input into row ranges (`RowRangeParquetSource`)
//! - `dist_udtf`       - registration of the operations as SQL table functions
//! - `flight_stream`   - result mode stream: the Flight sender of the tasks and the client's receiver
//! - `index_file`      - the index file of index mode shared (Arrow IPC, mapped without a copy)
//! - `indexed_probe`   - `IndexedProbeExec`: an indexed operation in one stage, the index built once
//! - `index_lock`      - building an index once per host under a lock file
//! - `index_registry`  - the per-process registry of the current query's indexes
//! - `runner`          - session configuration, SQL, running, proof of distribution
//! - `scenario`        - a benchmark scenario -> SQL in the normalized schema
//! - `streaming_subtract` - subtract streamed over a COITree of df2
//! - `two_phase_merge` - merge of equal parts in parallel, then one streaming pass

pub mod bio_phys_codec;
pub mod checksum;
pub mod cli;
pub mod cluster;
pub mod codec_io;
pub mod dist_options;
pub mod dist_payload;
pub mod dist_provider;
pub mod dist_udtf;
pub mod flight_stream;
pub mod index_file;
pub mod indexed_probe;
pub mod index_lock;
pub mod index_registry;
pub mod logical_codec;
pub mod physical_codec;
pub mod result_sink;
pub mod result_stream;
pub mod row_range;
pub mod runner;
pub mod scenario;
pub mod streaming_subtract;
pub mod two_phase_merge;

pub use dist_payload::{Cols, DistOp, DistPayload, TableRef};

#[cfg(test)]
mod prebuilt_tests;
#[cfg(test)]
mod test_util;
