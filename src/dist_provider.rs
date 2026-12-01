//! `DistBioProvider` - a single, generic `TableProvider` wrapping the actual
//! provider from datafusion-bio-function-ranges.
//!
//! Why wrap: the fields of the vendored providers are private, so they cannot be
//! read during serialization. `DistBioProvider` keeps next to them an explicit
//! `DistQuery` (the constructor parameters and the query options). The vendored provider gives
//! the schema and, for overlap, the kernel template; `scan()` builds the plan for a cluster
//! (`IndexedProbeExec` over equal parts of the probe input, the two-phase merge), and every
//! task runs the vendored kernels - the algorithms (COITrees) are not reimplemented.
//!
//! One type instead of one type per operation. Adding another operation = one enum
//! variant + one `match` arm in `build()`.

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::Expr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::prelude::{CsvReadOptions, ParquetReadOptions, SessionContext as DFSessionContext};
use datafusion_bio_function_ranges::{
    BioSessionExt, CountOverlapsProvider, FilterOp, IntervalJoinExec, MergeProvider, NearestProvider,
    OverlapProvider, SubtractProvider,
};

use crate::bio_phys_codec::recompute_with_children;
use crate::dist_options::{OverlapSide, ResultMode};
use crate::indexed_probe::{IndexedProbeExec, ProbeOp};
use crate::row_range::{row_range_scan, table_rows};
use crate::two_phase_merge::two_phase_merge;

use crate::dist_payload::{Cols, DistPayload, DistQuery, TableRef};
use crate::result_sink::{normalized_columns, result_mode_schema, ResultSinkExec};
use crate::result_stream::ResultStreamExec;
use crate::runner::bio_session_config;

pub struct DistBioProvider {
    inner: Arc<dyn TableProvider>,
    query: DistQuery,
    /// The provider's own session with the tables of the query registered.
    session: Arc<DFSessionContext>,
}

impl fmt::Debug for DistBioProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DistBioProvider({:?})", self.query)
    }
}

impl DistBioProvider {
    pub fn payload(&self) -> &DistPayload {
        &self.query.payload
    }

    pub fn query(&self) -> &DistQuery {
        &self.query
    }

    /// nearest or coverage in one stage (`indexed_probe.rs`): `indexed` (df2 of the scenario) is
    /// the index, its scan the node's template (only the interval columns when `intervals_only`:
    /// coverage keeps no rows); `probe` is read in P equal parts.
    #[allow(clippy::too_many_arguments)]
    async fn scan_indexed(
        &self,
        state: &dyn Session,
        op: ProbeOp,
        indexed: &TableRef,
        indexed_cols: &Cols,
        probe: &TableRef,
        probe_cols: &Cols,
        intervals_only: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let table = self.session.table(&indexed.name).await?;
        let table = if intervals_only {
            table.select_columns(&[&indexed_cols.0, &indexed_cols.1, &indexed_cols.2])?
        } else {
            table
        };
        let template = table.create_physical_plan().await?;
        let probe_scan = row_range_scan(probe, state.config().target_partitions(), None).await?;
        Ok(Arc::new(IndexedProbeExec::for_query(
            op,
            &self.query.options,
            indexed.clone(),
            indexed_cols.clone(),
            probe_scan,
            probe_cols.clone(),
            self.inner.schema(),
            template,
        )?))
    }

    /// Overlap in one stage (`indexed_probe.rs`): the indexed side chosen by
    /// `BIO_OVERLAP_INDEX_SIDE`, the other side read in P equal parts.
    async fn scan_overlap(
        &self,
        state: &dyn Session,
        df1: &TableRef,
        df2: &TableRef,
        cols: &Cols,
        strict: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let options = &self.query.options;
        let swapped = overlap_indexes_df1(options.overlap_side, df1, df2).await?;
        let (indexed, probe) = if swapped { (df1, df2) } else { (df2, df1) };
        let filter_op = if strict { FilterOp::Strict } else { FilterOp::Weak };
        let schema = self.inner.schema();
        let probe_scan = row_range_scan(probe, state.config().target_partitions(), None).await?;
        let template = overlap_template(
            &self.session, state, indexed, probe, cols, filter_op, swapped, &schema, &probe_scan.schema(),
        )
        .await?;
        Ok(Arc::new(IndexedProbeExec::for_query(
            ProbeOp::Overlap { swapped, strict },
            options,
            indexed.clone(),
            cols.clone(),
            probe_scan,
            cols.clone(),
            schema,
            template,
        )?))
    }

    /// Builds its own, one-off bio session (it does not share state with the query's
    /// session) - registers the data sources (Parquet or CSV, see
    /// `register_source`) and constructs the actual vendored provider.
    ///
    /// Building the session ourselves on every reconstruction is DELIBERATE: it is
    /// exactly what a real executor in a separate process would have to do
    /// (it has no access to the client's memory) - so the same code works both in
    /// in-process standalone mode and in a multi-process deployment.
    ///
    /// The session uses THE SAME `bio_session_config()` as the client/scheduler session.
    /// This matters: this session builds the physical plans of the children, so it decides
    /// the number of partitions on which the scheduler's `EnsureRequirements` rule later bases
    /// its decision to insert a shuffle. A configuration mismatch between these two places
    /// silently broke the distribution.
    pub async fn build(query: DistQuery) -> Result<Self> {
        let payload = &query.payload;
        let session = Arc::new(DFSessionContext::new_with_bio(bio_session_config()));

        for t in payload.tables() {
            register_source(&session, t).await?;
        }

        let inner: Arc<dyn TableProvider> = match payload {
            DistPayload::Overlap {
                left,
                right,
                cols,
                strict,
            } => {
                let left_schema = session.table(&left.name).await?.schema().as_arrow().clone();
                let right_schema = session.table(&right.name).await?.schema().as_arrow().clone();
                let filter_op = if *strict {
                    FilterOp::Strict
                } else {
                    FilterOp::Weak
                };
                Arc::new(OverlapProvider::new(
                    Arc::clone(&session),
                    left.name.clone(),
                    right.name.clone(),
                    left_schema,
                    right_schema,
                    cols.as_vec(),
                    cols.as_vec(),
                    filter_op,
                ))
            }
            DistPayload::Merge {
                table,
                cols,
                min_dist,
                strict,
            } => Arc::new(MergeProvider::new(
                Arc::clone(&session),
                table.name.clone(),
                cols.as_tuple(),
                *min_dist,
                if *strict { FilterOp::Strict } else { FilterOp::Weak },
            )),
            DistPayload::Subtract {
                left,
                right,
                lcols,
                rcols,
                strict,
            } => {
                let left_schema = session.table(&left.name).await?.schema().as_arrow().clone();
                Arc::new(SubtractProvider::new(
                    Arc::clone(&session),
                    left.name.clone(),
                    right.name.clone(),
                    lcols.as_tuple(),
                    rcols.as_tuple(),
                    if *strict { FilterOp::Strict } else { FilterOp::Weak },
                    left_schema,
                ))
            }
            DistPayload::Nearest {
                left,
                right,
                lcols,
                rcols,
                strict,
                k,
                include_overlaps,
                compute_distance,
            } => {
                let left_schema = session.table(&left.name).await?.schema().as_arrow().clone();
                let right_schema = session.table(&right.name).await?.schema().as_arrow().clone();
                Arc::new(NearestProvider::new(
                    Arc::clone(&session),
                    left.name.clone(),
                    right.name.clone(),
                    left_schema,
                    right_schema,
                    lcols.as_vec(),
                    rcols.as_vec(),
                    if *strict { FilterOp::Strict } else { FilterOp::Weak },
                    *include_overlaps,
                    *k as usize,
                    *compute_distance,
                ))
            }
            DistPayload::Coverage {
                left,
                right,
                lcols,
                rcols,
                strict,
                coverage,
            } => {
                // Only its schema is used (the plan is `IndexedProbeExec`, see `scan`): the right
                // table's columns and the coverage/count column.
                let right_schema = session.table(&right.name).await?.schema().as_arrow().clone();
                Arc::new(CountOverlapsProvider::new(
                    Arc::clone(&session),
                    left.name.clone(),
                    right.name.clone(),
                    right_schema,
                    lcols.as_vec(),
                    rcols.as_vec(),
                    if *strict { FilterOp::Strict } else { FilterOp::Weak },
                    *coverage,
                ))
            }
        };

        Ok(Self { inner, query, session })
    }
}

/// `plan` restricted to the columns `projection` selects (`TableProvider::scan` must return
/// the projected schema). Selecting columns does not copy data.
pub(crate) fn project_columns(
    plan: Arc<dyn ExecutionPlan>,
    projection: Option<&Vec<usize>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let Some(indices) = projection else {
        return Ok(plan);
    };
    let schema = plan.schema();
    if indices.iter().copied().eq(0..schema.fields().len()) {
        return Ok(plan);
    }
    let exprs = indices.iter().map(|&i| {
        let name = schema.field(i).name();
        ProjectionExpr::new(Arc::new(Column::new(name, i)), name.clone())
    });
    Ok(Arc::new(ProjectionExec::try_new(exprs, plan)?))
}

/// Registers a table's data source in the receiver's session. The format is recognized from
/// the path: a `*.parquet` file or a directory containing `*.parquet` files ->
/// Parquet (the databio-8p datasets), anything else -> CSV (the small test data).
/// A path that does not exist is an error naming it - previously the registration
/// error was swallowed and the query failed later with a misleading "table not
/// found". A name that is already registered (the same table twice in one payload) is
/// skipped.
pub(crate) async fn register_source(session: &DFSessionContext, t: &TableRef) -> Result<()> {
    if session.table_exist(t.name.as_str())? {
        return Ok(());
    }
    let path = Path::new(&t.path);
    if !path.exists() {
        return Err(DataFusionError::Plan(format!(
            "no data for table {}: {}",
            t.name, t.path
        )));
    }
    if is_parquet_source(path) {
        session
            .register_parquet(&t.name, &t.path, ParquetReadOptions::default())
            .await
    } else {
        session
            .register_csv(&t.name, &t.path, CsvReadOptions::new())
            .await
    }
}

fn is_parquet_source(path: &Path) -> bool {
    let is_parquet = |p: &Path| p.extension().is_some_and(|ext| ext == "parquet");
    if path.is_dir() {
        std::fs::read_dir(path)
            .map(|entries| entries.flatten().any(|entry| is_parquet(&entry.path())))
            .unwrap_or(false)
    } else {
        is_parquet(path)
    }
}

/// Overlap with the indexed side chosen by `side`: the smaller input (by the row counts in the
/// Parquet footers; a tie or an input without footers, e.g. CSV, -> df2) or always df2.
async fn overlap_indexes_df1(side: OverlapSide, df1: &TableRef, df2: &TableRef) -> Result<bool> {
    if side == OverlapSide::Right {
        return Ok(false);
    }
    Ok(match (table_rows(df1).await?, table_rows(df2).await?) {
        (Some(rows1), Some(rows2)) => rows1 < rows2,
        _ => false,
    })
}

/// A kernel template runs per task on the task's part of the probe input, so it may only
/// project columns above the kernel, and the kernel's probe input must be the empty stand-in
/// with exactly the schema of the probe scan (the kernel's expressions refer to its columns by
/// position). A repartition, coalesce or merge on that path would remix or merge the parts.
fn check_template(template: &Arc<dyn ExecutionPlan>, probe_schema: &SchemaRef) -> Result<()> {
    let mut node = template;
    while node.downcast_ref::<ProjectionExec>().is_some() {
        node = node.children()[0];
    }
    let join = node.downcast_ref::<IntervalJoinExec>().ok_or_else(|| {
        DataFusionError::Internal(format!("kernel template: {} above the kernel", node.name()))
    })?;
    check_probe_path(&join.right, probe_schema)
}

pub(crate) fn check_probe_path(plan: &Arc<dyn ExecutionPlan>, probe_schema: &SchemaRef) -> Result<()> {
    if plan.downcast_ref::<EmptyExec>().is_none() {
        return Err(DataFusionError::Internal(format!(
            "kernel template: {} between the kernel and the probe input",
            plan.name()
        )));
    }
    if plan.schema().fields() != probe_schema.fields() {
        return Err(DataFusionError::Internal(format!(
            "kernel template: the probe stand-in has schema {:?}, the probe scan {:?}",
            plan.schema(),
            probe_schema
        )));
    }
    Ok(())
}

/// The template of the overlap kernel (see `indexed_probe.rs`): the plan `OverlapProvider`
/// makes with `indexed` as the build side of the interval join, the probe side replaced by an
/// empty stand-in, and - when df1 is indexed - a projection that puts the columns back in the
/// order and under the names of the result (`left_*` = df1, `right_*` = df2). Selecting and
/// renaming columns does not copy data.
#[allow(clippy::too_many_arguments)]
async fn overlap_template(
    session: &Arc<DFSessionContext>,
    state: &dyn Session,
    indexed: &TableRef,
    probe: &TableRef,
    cols: &Cols,
    filter_op: FilterOp,
    swapped: bool,
    result_schema: &SchemaRef,
    probe_schema: &SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema_of = |name: &str| {
        let session = Arc::clone(session);
        let name = name.to_string();
        async move { Ok::<_, DataFusionError>(session.table(&name).await?.schema().as_arrow().clone()) }
    };
    // OverlapProvider(left = a, right = b) builds on b (its SQL reads `FROM b, a`).
    let provider = OverlapProvider::new(
        Arc::clone(session),
        probe.name.clone(),
        indexed.name.clone(),
        schema_of(&probe.name).await?,
        schema_of(&indexed.name).await?,
        cols.as_vec(),
        cols.as_vec(),
        filter_op,
    );
    let plan = provider.scan(state, None, &[], None).await?;
    let template = plan
        .transform_up(|node| {
            let Some(join) = node.downcast_ref::<IntervalJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            let stand_in: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(join.right.schema()));
            let left = Arc::clone(&join.left);
            Ok(Transformed::yes(recompute_with_children(node, vec![left, stand_in])?))
        })
        .data()?;
    let template = if swapped {
        // The provider named the probe side (df2) `left_*` and the indexed side (df1) `right_*`.
        let from = template.schema();
        let exprs = result_schema
            .fields()
            .iter()
            .map(|field| {
                let name = field.name();
                let source = match name.strip_prefix("left_") {
                    Some(rest) => format!("right_{rest}"),
                    None => format!("left_{}", name.strip_prefix("right_").unwrap_or(name)),
                };
                let index = from.index_of(&source)?;
                Ok(ProjectionExpr::new(Arc::new(Column::new(&source, index)), name.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Arc::new(ProjectionExec::try_new(exprs, template)?) as Arc<dyn ExecutionPlan>
    } else {
        template
    };
    check_template(&template, probe_schema)?;
    if template.schema().fields() != result_schema.fields() {
        return Err(DataFusionError::Internal(format!(
            "overlap template schema {:?} differs from the result schema {:?}",
            template.schema(),
            result_schema
        )));
    }
    Ok(template)
}

#[async_trait]
impl TableProvider for DistBioProvider {
    /// In result mode A and in mode `stream` the table is the sink's rows `{rows, checksum}`.
    fn schema(&self) -> SchemaRef {
        if self.query.options.result_mode.returns_summary() {
            result_mode_schema()
        } else {
            self.inner.schema()
        }
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Mode stream without an endpoint (or an endpoint outside mode stream) is a plan error.
        self.query.options.validate()?;
        let mode = self.query.options.result_mode;
        // In result mode A and in mode stream the projection refers to the sink's rows: the
        // operation is planned whole and the sink (`ResultSinkExec`, `ResultStreamExec`) goes on
        // top.
        let plan = match &self.query.payload {
            DistPayload::Overlap { left, right, cols, strict } => {
                self.scan_overlap(state, left, right, cols, *strict).await?
            }
            // The provider's convention: `left` is indexed (df2 of the scenario), `right` probed.
            DistPayload::Nearest { left, right, lcols, rcols, strict, k, include_overlaps, compute_distance } => {
                let op = ProbeOp::Nearest {
                    k: *k,
                    include_overlaps: *include_overlaps,
                    compute_distance: *compute_distance,
                    strict: *strict,
                };
                self.scan_indexed(state, op, left, lcols, right, rcols, false).await?
            }
            DistPayload::Coverage { left, right, lcols, rcols, strict, coverage } => {
                let op = ProbeOp::Coverage { coverage: *coverage, strict: *strict };
                self.scan_indexed(state, op, left, lcols, right, rcols, true).await?
            }
            DistPayload::Merge { table, cols, min_dist, strict } => {
                let input = row_range_scan(table, state.config().target_partitions(), None).await?;
                two_phase_merge(input, cols.clone(), *min_dist, *strict)?
            }
            // Here `left` is df1 (probed, streamed) and `right` df2 (indexed).
            DistPayload::Subtract { left, right, lcols, rcols, strict } => {
                let op = ProbeOp::Subtract { strict: *strict };
                self.scan_indexed(state, op, right, rcols, left, lcols, true).await?
            }
        };
        if mode == ResultMode::Full {
            return project_columns(plan, projection);
        }
        let payload = &self.query.payload;
        let columns = normalized_columns(payload.op(), payload.cols());
        let sink: Arc<dyn ExecutionPlan> = match &self.query.options.stream_endpoint {
            Some(endpoint) if mode == ResultMode::Stream => {
                Arc::new(ResultStreamExec::try_new(plan, payload.op(), columns, endpoint.clone())?)
            }
            _ => Arc::new(ResultSinkExec::try_new(plan, payload.op(), mode, columns)?),
        };
        project_columns(sink, projection)
    }
}

#[cfg(test)]
mod template_tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::Partitioning;
    use datafusion::physical_plan::repartition::RepartitionExec;

    fn schema(names: &[&str]) -> SchemaRef {
        Arc::new(Schema::new(names.iter().map(|n| Field::new(*n, DataType::Int32, true)).collect::<Vec<_>>()))
    }

    #[test]
    fn template_must_probe_a_stand_in_of_the_probe_schema() {
        let probe = schema(&["a", "b"]);
        let ok: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&probe)));
        check_probe_path(&ok, &probe).unwrap();
        let other: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema(&["b", "a"])));
        assert!(check_probe_path(&other, &probe).is_err());
        // A repartition between the kernel and the probe would remix the task's part.
        let mixed: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(Arc::clone(&ok), Partitioning::RoundRobinBatch(4)).unwrap());
        let err = check_probe_path(&mixed, &probe).unwrap_err().to_string();
        assert!(err.contains("RepartitionExec"), "{err}");
    }
}
