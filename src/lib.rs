//! polars-bio genomic interval operations in distributed mode (Apache Ballista).
//!
//! The library target exists so that the binaries in `src/bin/` can share code with
//! `main.rs` - files in `src/bin/` are separate crate roots and cannot import
//! anything from `main.rs`.
//!
//! The engine-independent part lives in the `genomics-interval-kernels` crate: the kernels, the
//! index, the planning of an operation, the result nodes and, in its module `distributed` (shared
//! with datafusion-distributed-genomics), the options of a query, the table functions, the split of
//! the probe input, the codecs of the plan nodes and the parts of the benchmark client. They are
//! re-exported here under the paths this crate has always had. This crate adds what is
//! Ballista's: the logical codec, the configuration of the cluster and the binaries.
//!
//! Module map:
//! - `cluster`         - codecs and session state shared by the client and the nodes
//! - `logical_codec`   - `BioDistLogicalCodec`: provider serialization (client -> scheduler)
//! - `runner`          - the client's session, SQL, running, proof of distribution

pub mod cluster;
pub mod logical_codec;
pub mod runner;

pub use genomics_interval_kernels::distributed::{
    bench, bio_phys_codec, cli, codec_io, dist_options, dist_payload, dist_provider, dist_udtf, physical_codec,
    row_range, scenario,
};
pub use genomics_interval_kernels::{flight_stream, result_parquet, result_stream};

pub use dist_payload::{Cols, DistOp, DistPayload, TableRef};
