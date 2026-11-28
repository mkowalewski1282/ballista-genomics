//! Query options: how the result is delivered and where the index comes from.
//!
//! The options are fixed by the client and travel with every query in its payload
//! (`DistQuery`), so the scheduler and all executors act on the same values. The index options
//! are read from the client's environment (`DistOptions::from_env`):
//!
//! | variable | values | default |
//! |---|---|---|
//! | `BIO_INDEX_MODE` | `shared`, `local` | `shared` |
//! | `BIO_OVERLAP_INDEX_SIDE` | `smaller`, `right` | `smaller` |
//! | `BIO_INDEX_DIR` | a directory shared by all cluster processes | `<cwd>/.bio_index` |
//!
//! The result mode is chosen by the caller (`bench_client --result-mode`), not by SQL: in
//! modes `count` and `checksum` the provider's schema is `{rows, checksum}`, so projection
//! pruning cannot drop the result columns the sink needs.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use datafusion::common::{DataFusionError, Result};

use crate::codec_io::*;

pub const INDEX_MODE_ENV: &str = "BIO_INDEX_MODE";
pub const OVERLAP_INDEX_SIDE_ENV: &str = "BIO_OVERLAP_INDEX_SIDE";
pub const INDEX_DIR_ENV: &str = "BIO_INDEX_DIR";
/// `BIO_INDEX_DIR` unset or empty -> this subdirectory of the client's working directory (the
/// working directory of the cluster processes in the benchmark harness).
pub const DEFAULT_INDEX_SUBDIR: &str = ".bio_index";

/// What the last stage hands to the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultMode {
    /// The whole result, as before (correctness tests, `--output`).
    Full,
    /// Result mode A, measured runs: one row per partition with its row count.
    Count,
    /// Result mode A, validation runs: the row count and the additive checksum of the partition.
    Checksum,
}

impl ResultMode {
    pub fn from_cli(s: &str) -> Option<Self> {
        Some(match s {
            "full" => ResultMode::Full,
            "count" => ResultMode::Count,
            "checksum" => ResultMode::Checksum,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ResultMode::Full => "full",
            ResultMode::Count => "count",
            ResultMode::Checksum => "checksum",
        }
    }

    /// Modes `count` and `checksum`: the result stays with the data (`ResultSinkExec`).
    pub fn is_mode_a(self) -> bool {
        self != ResultMode::Full
    }

    pub fn from_tag(tag: u8) -> Result<Self> {
        [ResultMode::Full, ResultMode::Count, ResultMode::Checksum]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("result mode", tag))
    }
}

/// Where the executors get the index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexMode {
    /// Built once per query, written to a file in `index_dir`, mapped by every executor.
    Shared,
    /// Built by every executor process on its own, in memory.
    Local,
}

impl IndexMode {
    pub fn as_str(self) -> &'static str {
        match self {
            IndexMode::Shared => "shared",
            IndexMode::Local => "local",
        }
    }

    pub fn from_tag(tag: u8) -> Result<Self> {
        [IndexMode::Shared, IndexMode::Local]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("index mode", tag))
    }
}

/// The indexed side of overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapSide {
    /// The input with fewer rows (a tie -> df2).
    Smaller,
    /// Always df2, as polars-bio does.
    Right,
}

impl OverlapSide {
    pub fn as_str(self) -> &'static str {
        match self {
            OverlapSide::Smaller => "smaller",
            OverlapSide::Right => "right",
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        [OverlapSide::Smaller, OverlapSide::Right]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("overlap index side", tag))
    }
}

fn bad_tag(what: &str, tag: u8) -> DataFusionError {
    DataFusionError::Internal(format!("query options: invalid {what} tag {tag}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistOptions {
    /// Unique per query: the name of the index directory and the key of the per-process index
    /// registry. Set by `DistTableFunction::call` for every query (0 until then).
    pub query_id: u128,
    pub result_mode: ResultMode,
    pub index_mode: IndexMode,
    pub overlap_side: OverlapSide,
    pub index_dir: PathBuf,
}

impl DistOptions {
    /// The index options from the environment, result mode `full`.
    pub fn from_env() -> std::result::Result<Self, String> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// As `from_env`, with the variables read through `var` (tests).
    pub fn from_lookup(var: impl Fn(&str) -> Option<String>) -> std::result::Result<Self, String> {
        let value = |key: &str| var(key).filter(|v| !v.is_empty());
        let index_mode = match value(INDEX_MODE_ENV).as_deref() {
            None | Some("shared") => IndexMode::Shared,
            Some("local") => IndexMode::Local,
            Some(other) => {
                return Err(format!("{INDEX_MODE_ENV}: expected shared or local, got {other:?}"));
            }
        };
        let overlap_side = match value(OVERLAP_INDEX_SIDE_ENV).as_deref() {
            None | Some("smaller") => OverlapSide::Smaller,
            Some("right") => OverlapSide::Right,
            Some(other) => {
                return Err(format!(
                    "{OVERLAP_INDEX_SIDE_ENV}: expected smaller or right, got {other:?}"
                ));
            }
        };
        // Absolute: the executors and the client's cleanup run in other working directories.
        let cwd = || std::env::current_dir().map_err(|e| format!("{INDEX_DIR_ENV}: no working directory: {e}"));
        let index_dir = match value(INDEX_DIR_ENV) {
            Some(dir) if PathBuf::from(&dir).is_absolute() => PathBuf::from(dir),
            Some(dir) => cwd()?.join(dir),
            None => cwd()?.join(DEFAULT_INDEX_SUBDIR),
        };
        Ok(Self {
            query_id: 0,
            result_mode: ResultMode::Full,
            index_mode,
            overlap_side,
            index_dir,
        })
    }

    pub fn with_result_mode(mut self, result_mode: ResultMode) -> Self {
        self.result_mode = result_mode;
        self
    }

    pub fn with_query_id(mut self, query_id: u128) -> Self {
        self.query_id = query_id;
        self
    }

    pub fn encode(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.query_id.to_le_bytes());
        write_u8(buf, self.result_mode as u8);
        write_u8(buf, self.index_mode as u8);
        write_u8(buf, self.overlap_side as u8);
        write_str(buf, &self.index_dir.to_string_lossy());
    }

    pub fn decode(buf: &[u8], pos: &mut usize) -> Result<Self> {
        let id = buf
            .get(*pos..*pos + 16)
            .ok_or_else(|| DataFusionError::Internal("query options: truncated buffer".into()))?;
        *pos += 16;
        Ok(Self {
            query_id: u128::from_le_bytes(id.try_into().unwrap()),
            result_mode: ResultMode::from_tag(read_u8(buf, pos)?)?,
            index_mode: IndexMode::from_tag(read_u8(buf, pos)?)?,
            overlap_side: OverlapSide::from_tag(read_u8(buf, pos)?)?,
            index_dir: PathBuf::from(read_str(buf, pos)?),
        })
    }
}

/// A fresh query identifier: time in nanoseconds, the process id and a process-wide counter,
/// in separate bit ranges, so two queries of one client or of two clients started in the same
/// nanosecond still differ.
pub fn fresh_query_id() -> u128 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let pid = u128::from(std::process::id());
    let n = u128::from(COUNTER.fetch_add(1, Ordering::Relaxed));
    (nanos & ((1 << 64) - 1)) ^ (pid << 64) ^ (n << 96)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let vars: HashMap<String, String> =
            vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |key| vars.get(key).cloned()
    }

    #[test]
    fn options_from_env_rejects_unknown_values() {
        let err = DistOptions::from_lookup(lookup(&[(INDEX_MODE_ENV, "global")])).unwrap_err();
        assert!(err.contains(INDEX_MODE_ENV) && err.contains("global"), "{err}");
        let err = DistOptions::from_lookup(lookup(&[(OVERLAP_INDEX_SIDE_ENV, "left")])).unwrap_err();
        assert!(err.contains(OVERLAP_INDEX_SIDE_ENV) && err.contains("left"), "{err}");
    }

    #[test]
    fn options_from_env_defaults_and_values() {
        let defaults = DistOptions::from_lookup(lookup(&[(INDEX_DIR_ENV, "")])).unwrap();
        assert_eq!(defaults.result_mode, ResultMode::Full);
        assert_eq!(defaults.index_mode, IndexMode::Shared);
        assert_eq!(defaults.overlap_side, OverlapSide::Smaller);
        assert_eq!(
            defaults.index_dir,
            std::env::current_dir().unwrap().join(DEFAULT_INDEX_SUBDIR)
        );
        let set = DistOptions::from_lookup(lookup(&[
            (INDEX_MODE_ENV, "local"),
            (OVERLAP_INDEX_SIDE_ENV, "right"),
            (INDEX_DIR_ENV, "/tmp/idx"),
        ]))
        .unwrap();
        assert_eq!(set.index_mode, IndexMode::Local);
        assert_eq!(set.overlap_side, OverlapSide::Right);
        assert_eq!(set.index_dir, std::path::PathBuf::from("/tmp/idx"));
    }

    #[test]
    fn relative_index_dir_is_made_absolute() {
        // The executors and the client's cleanup resolve the path in other working directories.
        let options = DistOptions::from_lookup(lookup(&[(INDEX_DIR_ENV, "rel/idx")])).unwrap();
        assert_eq!(options.index_dir, std::env::current_dir().unwrap().join("rel/idx"));
    }

    #[test]
    fn result_mode_from_cli() {
        assert_eq!(ResultMode::from_cli("full"), Some(ResultMode::Full));
        assert_eq!(ResultMode::from_cli("count"), Some(ResultMode::Count));
        assert_eq!(ResultMode::from_cli("checksum"), Some(ResultMode::Checksum));
        assert_eq!(ResultMode::from_cli("rows"), None);
    }

    #[test]
    fn fresh_query_ids_differ() {
        let ids: std::collections::HashSet<u128> = (0..1000).map(|_| fresh_query_id()).collect();
        assert_eq!(ids.len(), 1000);
    }
}
