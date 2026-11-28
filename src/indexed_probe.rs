//! `IndexedProbeExec`: an interval operation in ONE stage, with an index built once.
//!
//! The node has one child - the probe input, read in P equal parts (`row_range.rs`), so the
//! stage has P tasks and Ballista gives each task only its part. The indexed input is not a
//! child: the node carries a *template* of the kernel plan (for overlap: the interval join that
//! `OverlapProvider` plans, with the scan of the indexed input as its build side and an empty
//! stand-in for the probe side), planned once by the scheduler and serialized with the node.
//!
//! In `execute(p)` the task gets the index of the query from the process registry
//! (`index_registry.rs`):
//! - index mode `shared`: the first task of the query on the host builds it from the
//!   template's scan of the indexed input and writes it to `BIO_INDEX_DIR/<query_id>/<kind>`
//!   under the lock-file protocol (`index_lock.rs`); every process maps the file
//!   (`index_file.rs`, no copy) - one build per query;
//! - index mode `local`: the first task in each process builds it in memory - one build per
//!   executor process;
//!
//! and then runs the unchanged kernel of datafusion-bio-function-ranges on its part of the
//! probe input: for overlap, the template's `IntervalJoinExec` rebuilt with the prebuilt build
//! side (`try_new_with_build_side`, vendor/PATCH.md L2) and the real probe as its right child.
//!
//! Metrics: `index_builds`, `index_loads` (a process mapped an index another process built),
//! `index_rows` and `index_build_time`, counted by the task that built or loaded; the task that
//! built the index also logs `index_build_ms=<n> index_rows=<n> index_bytes=<n>` (the benchmark
//! harness reads it from the executor logs).

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, internal_err, not_impl_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions, execute_stream,
};
use datafusion_bio_function_ranges::{IntervalJoinExec, PrebuiltBuildSide, build_prebuilt_build_side};
use futures::{StreamExt, TryStreamExt};

use crate::dist_options::{DistOptions, IndexMode};
use crate::dist_payload::{Cols, TableRef};
use crate::index_file::{IndexData, IndexKind, open_index_file, write_index_file};
use crate::index_lock::{BuildOutcome, DEFAULT_INDEX_WAIT, build_or_wait};
use crate::index_registry::{IndexKey, query_dir, registry_get_or_init};
use crate::physical_codec::{INTERVAL_JOIN_ALGORITHM, INTERVAL_JOIN_LOW_MEMORY};

/// Where the index of a query comes from in an executor process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexSource {
    /// Built once per host into the file in `dir` (`BIO_INDEX_DIR/<query_id>/<kind>`).
    Shared { dir: PathBuf },
    /// Built by the process itself.
    Local,
}

/// The operation and its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeOp {
    /// `swapped`: df1 is the indexed side (the result columns are put back in df1, df2 order).
    Overlap { swapped: bool, strict: bool },
    Nearest { k: u32, include_overlaps: bool, compute_distance: bool, strict: bool },
    Coverage { coverage: bool, strict: bool },
    Subtract { strict: bool },
}

impl ProbeOp {
    pub fn kind(&self) -> IndexKind {
        match self {
            ProbeOp::Overlap { .. } => IndexKind::Overlap,
            ProbeOp::Nearest { .. } => IndexKind::Nearest,
            ProbeOp::Coverage { coverage: true, .. } => IndexKind::Coverage,
            ProbeOp::Coverage { coverage: false, .. } => IndexKind::Count,
            ProbeOp::Subtract { .. } => IndexKind::Subtract,
        }
    }
}

/// See the module documentation.
pub struct IndexedProbeExec {
    pub op: ProbeOp,
    pub query_id: u128,
    pub index_mode: IndexMode,
    /// `BIO_INDEX_DIR` of the query (the root of all query directories).
    pub index_dir: PathBuf,
    pub indexed: TableRef,
    pub indexed_cols: Cols,
    pub probe: Arc<dyn ExecutionPlan>,
    pub probe_cols: Cols,
    pub schema: SchemaRef,
    pub template: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl IndexedProbeExec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        op: ProbeOp,
        query_id: u128,
        index_mode: IndexMode,
        index_dir: PathBuf,
        indexed: TableRef,
        indexed_cols: Cols,
        probe: Arc<dyn ExecutionPlan>,
        probe_cols: Cols,
        schema: SchemaRef,
        template: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        if template.schema().fields() != schema.fields() {
            return internal_err!("IndexedProbeExec: the template's output schema differs from the node's");
        }
        let partitions = probe.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            op,
            query_id,
            index_mode,
            index_dir,
            indexed,
            indexed_cols,
            probe,
            probe_cols,
            schema,
            template,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    /// The node for a query with `options`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_query(
        op: ProbeOp,
        options: &DistOptions,
        indexed: TableRef,
        indexed_cols: Cols,
        probe: Arc<dyn ExecutionPlan>,
        probe_cols: Cols,
        schema: SchemaRef,
        template: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        Self::try_new(
            op,
            options.query_id,
            options.index_mode,
            options.index_dir.clone(),
            indexed,
            indexed_cols,
            probe,
            probe_cols,
            schema,
            template,
        )
    }

    pub fn source(&self) -> IndexSource {
        match self.index_mode {
            IndexMode::Shared => IndexSource::Shared {
                dir: query_dir(&self.index_dir, self.query_id).join(self.op.kind().as_str()),
            },
            IndexMode::Local => IndexSource::Local,
        }
    }
}

impl fmt::Debug for IndexedProbeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IndexedProbeExec({:?}, indexed={})", self.op, self.indexed.name)
    }
}

impl DisplayAs for IndexedProbeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self.op {
            ProbeOp::Overlap { swapped, .. } => format!("overlap, indexed={}", if swapped { "df1" } else { "df2" }),
            ProbeOp::Nearest { .. } => "nearest".to_string(),
            ProbeOp::Coverage { coverage, .. } => if coverage { "coverage" } else { "count" }.to_string(),
            ProbeOp::Subtract { .. } => "subtract".to_string(),
        };
        let mode = match self.index_mode {
            IndexMode::Shared => "shared",
            IndexMode::Local => "local",
        };
        write!(f, "IndexedProbeExec: op={op}, index={mode}, table={}", self.indexed.name)
    }
}

/// The metrics of one task.
#[derive(Clone)]
struct ProbeMetrics {
    builds: Count,
    loads: Count,
    rows: Count,
    build_time: Time,
}

impl ProbeMetrics {
    fn new(set: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            builds: MetricBuilder::new(set).counter("index_builds", partition),
            loads: MetricBuilder::new(set).counter("index_loads", partition),
            rows: MetricBuilder::new(set).counter("index_rows", partition),
            build_time: MetricBuilder::new(set).subset_time("index_build_time", partition),
        }
    }
}

/// Everything a task needs to get the index, detached from the node (moved into the stream).
struct IndexJob {
    op: ProbeOp,
    key: IndexKey,
    index_dir: PathBuf,
    source: IndexSource,
    template: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    metrics: ProbeMetrics,
}

impl IndexJob {
    async fn index(self) -> Result<Arc<IndexData>> {
        let key = self.key;
        let index_dir = self.index_dir.clone();
        let (index, _) = registry_get_or_init(key, &index_dir, || self.init()).await?;
        Ok(index)
    }

    /// The index of this process: built here, or mapped from the file another task built.
    async fn init(self) -> Result<IndexData> {
        let kind = self.op.kind();
        match &self.source {
            IndexSource::Local => {
                let started = Instant::now();
                let data = self.build().await?;
                let bytes = approx_bytes(&data);
                self.built(started, &data, bytes);
                Ok(data)
            }
            IndexSource::Shared { dir } => {
                let started = Instant::now();
                let built = std::sync::Mutex::new(None);
                let (this, built_ref) = (&self, &built);
                let (path, outcome) = build_or_wait(
                    dir,
                    |path| async move {
                        let data = this.build().await?;
                        let bytes = write_index_file(&path, &data)?;
                        *built_ref.lock().unwrap() = Some(bytes);
                        Ok(())
                    },
                    DEFAULT_INDEX_WAIT,
                )
                .await?;
                let data = open_index_file(&path, kind)?;
                match outcome {
                    BuildOutcome::Built => {
                        let bytes = built.lock().unwrap().take().unwrap_or_default();
                        self.built(started, &data, bytes);
                    }
                    BuildOutcome::Loaded => self.metrics.loads.add(1),
                }
                Ok(data)
            }
        }
    }

    fn built(&self, started: Instant, data: &IndexData, bytes: u64) {
        let elapsed = started.elapsed();
        let rows = indexed_rows(data);
        self.metrics.builds.add(1);
        self.metrics.rows.add(rows);
        self.metrics.build_time.add_duration(elapsed);
        tracing::info!("index_build_ms={} index_rows={rows} index_bytes={bytes}", elapsed.as_millis());
    }

    /// The index built from the template's scan of the indexed input.
    async fn build(&self) -> Result<IndexData> {
        match self.op {
            ProbeOp::Overlap { .. } => {
                let join = template_join(&self.template)?;
                let input = execute_stream(Arc::clone(&join.left), Arc::clone(&self.context))?;
                let on_left = join.on.iter().map(|(left, _)| Arc::clone(left)).collect();
                let side = build_prebuilt_build_side(
                    input,
                    on_left,
                    join.intervals.left_interval.clone(),
                    INTERVAL_JOIN_ALGORITHM,
                )
                .await?;
                Ok(IndexData::Overlap(Arc::new(side)))
            }
            other => not_impl_err!("IndexedProbeExec: {other:?} is not supported yet"),
        }
    }
}

/// Rows of the indexed input in an index.
fn indexed_rows(data: &IndexData) -> usize {
    match data {
        IndexData::Overlap(side) => side.num_rows(),
        IndexData::Nearest { batch, .. } => batch.num_rows(),
        IndexData::Coverage(trees) => trees.values().map(|t| coitrees::IntervalTree::len(t)).sum(),
        IndexData::Count(indexes) => indexes.values().map(|i| i.parts().0.len()).sum(),
        IndexData::Subtract(index) => {
            index.trees.values().map(|t| coitrees::IntervalTree::len(t)).sum::<usize>()
                + index.empty.values().map(|e| e.len()).sum::<usize>()
        }
    }
}

/// Approximate size in memory of an index built in a process (mode `local`).
fn approx_bytes(data: &IndexData) -> u64 {
    match data {
        IndexData::Overlap(side) => side.parts().map_or(0, |(trees, batch)| {
            let nodes: usize = trees.iter().map(|(_, t)| t.raw_parts().node_count).sum();
            (nodes * coitrees::node_size::<usize, u32>() + batch.get_array_memory_size()) as u64
        }),
        _ => 0,
    }
}

/// The interval join of an overlap template.
fn template_join(plan: &Arc<dyn ExecutionPlan>) -> Result<&IntervalJoinExec> {
    if let Some(join) = plan.downcast_ref::<IntervalJoinExec>() {
        return Ok(join);
    }
    plan.children()
        .into_iter()
        .find_map(|child| template_join(child).ok())
        .ok_or_else(|| DataFusionError::Internal("overlap template without IntervalJoinExec".into()))
}

/// The overlap plan of a task: the template with its join rebuilt over the prebuilt build side
/// and the task's probe input.
fn overlap_plan(
    template: &Arc<dyn ExecutionPlan>,
    side: Arc<PrebuiltBuildSide>,
    probe: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(template)
        .transform_up(|node| {
            let Some(join) = node.downcast_ref::<IntervalJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            let rebuilt = IntervalJoinExec::try_new_with_build_side(
                Arc::new(EmptyExec::new(join.left.schema())),
                Arc::clone(&probe),
                join.on.clone(),
                join.filter.clone(),
                join.intervals.clone(),
                &join.join_type,
                join.projection.clone(),
                join.null_equals_null,
                INTERVAL_JOIN_ALGORITHM,
                INTERVAL_JOIN_LOW_MEMORY,
                Arc::clone(&side),
            )?;
            Ok(Transformed::yes(Arc::new(rebuilt) as _))
        })
        .data()
}

impl ExecutionPlan for IndexedProbeExec {
    fn name(&self) -> &str {
        "IndexedProbeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.probe]
    }

    // The template's expressions are evaluated inside the kernel plan built in `execute`.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("IndexedProbeExec: expected one child");
        }
        Ok(Arc::new(Self::try_new(
            self.op,
            self.query_id,
            self.index_mode,
            self.index_dir.clone(),
            self.indexed.clone(),
            self.indexed_cols.clone(),
            children.swap_remove(0),
            self.probe_cols.clone(),
            Arc::clone(&self.schema),
            Arc::clone(&self.template),
        )?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let job = IndexJob {
            op: self.op,
            key: IndexKey { query_id: self.query_id, kind: self.op.kind() },
            index_dir: self.index_dir.clone(),
            source: self.source(),
            template: Arc::clone(&self.template),
            context: Arc::clone(&context),
            metrics: ProbeMetrics::new(&self.metrics, partition),
        };
        let (template, probe, op) = (Arc::clone(&self.template), Arc::clone(&self.probe), self.op);
        let stream = futures::stream::once(async move {
            let index = job.index().await?;
            let plan = match (op, index.as_ref()) {
                (ProbeOp::Overlap { .. }, IndexData::Overlap(side)) => {
                    overlap_plan(&template, Arc::clone(side), probe)?
                }
                (op, data) => return internal_err!("IndexedProbeExec: {op:?} got an index of kind {data:?}"),
            };
            plan.execute(partition, context)
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&self.schema), stream.boxed())))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bio_phys_codec::BioRangesPhysicalCodec;
    use crate::dist_options::{OverlapSide, ResultMode};
    use crate::dist_payload::{DistPayload, DistQuery};
    use crate::dist_provider::DistBioProvider;
    use crate::test_util::interval_batch;
    use datafusion::catalog::TableProvider;
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::prelude::SessionContext;
    use datafusion_bio_function_ranges::BioSessionExt;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;

    fn parquet_dir(dir: &std::path::Path, rows: usize, seed: u64) -> String {
        std::fs::create_dir_all(dir).unwrap();
        for part in 0..4u64 {
            let batch = interval_batch(rows / 4, seed + part);
            let file = std::fs::File::create(dir.join(format!("part-{part:05}.parquet"))).unwrap();
            let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        dir.to_string_lossy().into_owned()
    }

    /// The plan of an overlap task carries no data: its size does not depend on the inputs
    /// (only file paths, schemas and the kernel template travel).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn task_plan_is_small() {
        let tmp = tempfile::tempdir().unwrap();
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let mut sizes = Vec::new();
        for (scale, side) in [(1, OverlapSide::Smaller), (1, OverlapSide::Right), (10, OverlapSide::Smaller)] {
            let df1 = parquet_dir(&tmp.path().join(format!("a{scale}")), 4_000 * scale, 1);
            let df2 = parquet_dir(&tmp.path().join(format!("b{scale}")), 2_000 * scale, 9);
            let mut options = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Count);
            options.overlap_side = side;
            options.index_dir = tmp.path().join("index");
            let query = DistQuery {
                payload: DistPayload::Overlap {
                    left: TableRef::new("df1", &df1),
                    right: TableRef::new("df2", &df2),
                    cols: cols.clone(),
                    strict: true,
                },
                options,
            };
            let provider = DistBioProvider::build(query).await.unwrap();
            let ctx = SessionContext::new_with_bio(crate::runner::bio_session_config());
            let plan = provider.scan(&ctx.state(), None, &[], None).await.unwrap();
            let mut bytes = Vec::new();
            PhysicalPlanNode::try_from_physical_plan(plan, &BioRangesPhysicalCodec::default())
                .unwrap()
                .try_encode(&mut bytes)
                .unwrap();
            assert!(bytes.len() < 64 * 1024, "{side:?}: task plan of {} bytes", bytes.len());
            sizes.push(bytes.len());
        }
        // Ten times the rows, the same plan (up to the digits of the paths and statistics).
        let (small, large) = (sizes[0] as f64, sizes[2] as f64);
        assert!((large - small).abs() / small < 0.05, "{sizes:?}");
    }
}
