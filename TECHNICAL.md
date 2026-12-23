# Technical description

`ballista_genomics` runs the polars-bio interval operations (overlap, nearest, coverage, merge,
subtract) on Apache Ballista **55.0.0** with DataFusion **55.2.0**. The operations themselves
come from `datafusion-bio-function-ranges` **v0.25.0**, the algorithm crate polars-bio is built on
(polars-bio 0.37 uses v0.24.0 with the same interval algorithms; v0.25.0 ports it to
DataFusion 55). The engine-independent code - the nodes, the index, the planning of an operation,
the result nodes, the checksum - is in [genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels), a git
dependency at a pinned commit that sail-genomics uses too, and so is the layer shared with
datafusion-distributed-genomics (`kernels/distributed/`: the options of a query, the table
functions, the split of the probe input, the codecs of the nodes, the parts of the benchmark
client); there the crate is vendored with
visibility patches and four marked logic patches, as is `coitrees` 0.4.0 (its `vendor/PATCH.md`,
[section 9](#9-the-vendored-algorithm-crate)). In this document `kernels/` = `src/` of
genomics-interval-kernels and `vendor/` = its `vendor/`. Neither Ballista nor DataFusion is
patched.

This document describes how the integration works: the processes and what each of them builds,
what is serialized where, why a task plan carries no table, how each operation executes, the
Ballista settings the plans depend on, the known limitations, how an index is built once per
query, and where data is copied on its way from the input files to the result. The README has the query
flow and component diagrams, build instructions and examples.

Contents:

1. [Processes and session state](#1-processes-and-session-state)
2. [From SQL to the logical plan](#2-from-sql-to-the-logical-plan)
3. [Serialization](#3-serialization)
4. [Physical planning and stages](#4-physical-planning-and-stages)
5. [No table in the plan](#5-no-table-in-the-plan)
6. [Per-operation execution](#6-per-operation-execution)
7. [Ballista 55 configuration](#7-ballista-55-configuration)
8. [Known limitations](#8-known-limitations)
9. [The vendored algorithm crate](#9-the-vendored-algorithm-crate)
10. [Building](#10-building)
11. [Reproducing the plans](#11-reproducing-the-plans)
12. [Index once](#index-once)
13. [Result delivery (mode stream)](#result-delivery-mode-stream)
14. [Copy audit](#copy-audit)

## 1. Processes and session state

A query involves three kinds of processes:

| Process | Binary | Builds | Receives |
|---|---|---|---|
| client | `bench_client`, `dist_ops`, `ballista_genomics` | the logical plan | the result (Arrow Flight) |
| scheduler | `ballista_node scheduler` | the physical plan, its stages and the tasks | the logical plan (gRPC) |
| executor | `ballista_node executor` | nothing; runs the tasks it receives | the physical plan of each task (gRPC), shuffle partitions of earlier stages written by other executors (Arrow Flight) |

In standalone mode (`BALLISTA_SCHEDULER_URL` unset) `SessionContext::standalone_with_state`
starts a scheduler and one executor inside the client process and hands them the client's
session state. Separate processes have no access to that state, so every process builds the same
state itself from one place, `src/cluster.rs`:

- `bio_session_config()` (`kernels/distributed/config.rs`): a DataFusion `SessionConfig` with
  `BioConfig::default()` registered explicitly (`interval_join_algorithm = Coitrees`,
  `interval_join_low_memory = false`) and `target_partitions` from `BIO_TARGET_PARTITIONS`;
- `bio_ballista_config()`: the same configuration upgraded for Ballista
  (`upgrade_for_ballista()`), with both codecs (`with_ballista_logical_extension_codec`,
  `with_ballista_physical_extension_codec`), the client gRPC message limit and the explicit
  Ballista settings of [section 7](#7-ballista-55-configuration);
- `bio_session_state(config)`: `SessionContext::new_with_bio(config).state()`, a session with the
  vendored bio planner and `IntervalJoinPhysicalOptimizationRule`.

Where each process gets it:

- client: `runner::connect_from_env()` builds `bio_session_state(bio_ballista_config())` and
  passes it to `SessionContext::remote_with_state` (or `standalone_with_state`). Ballista
  replaces the query planner with `BallistaQueryPlanner`, so the client only builds logical plans;
  `connect_from_env` then registers the five `dist_*` table functions.
- scheduler (`run_scheduler` in `src/bin/ballista_node.rs`): `SchedulerConfig` with
  `override_config_producer` = `bio_ballista_config().upgrade_for_ballista()`,
  `override_session_builder` = `bio_session_state` (the scheduler must plan on a bio session),
  `override_logical_codec` and `override_physical_codec`, push scheduling
  (`TaskSchedulingPolicy::PushStaged`) with round-robin task distribution
  (`TaskDistributionPolicy::RoundRobin`), and the gRPC server limits.
- executor (`run_executor`): `ExecutorProcessConfig` with the same config producer and codecs,
  `vcores` = `--concurrent-tasks` (task slots), push scheduling, the gRPC server limits, an
  unbounded memory pool and no session runtime cache ([section 7](#7-ballista-55-configuration)).
  `--no-codecs` removes the codecs from both places: a negative control that cannot decode any
  plan containing our nodes.

The `ballista` extension namespace has to be present on the scheduler side
(`upgrade_for_ballista()` in the config producer); without it the scheduler silently drops every
`ballista.*` key the client sends with the query.

Module map:

| Module | Contents |
|---|---|
| `dist_udtf` | `DistTableFunction`: the `dist_*` SQL table functions, argument parsing |
| `dist_payload` | `DistOp` (operation tag), `DistPayload` (constructor arguments), `DistQuery` (payload and options, what the logical codec writes), `TableRef`, `Cols` |
| `dist_provider` | `DistBioProvider` (wrapper `TableProvider`); the overlap plan (indexed side, kernel template) |
| `dist_options` | `DistOptions`: result mode, index mode, overlap index side, index directory, `query_id` |
| `indexed_probe` | `IndexedProbeExec`: an indexed operation in one stage, the index built once |
| `index_file`, `index_lock`, `index_registry` | the index file (mapped, no copy), the build-once lock protocol, the per-process registry |
| `row_range` | `RowRangeParquetSource`, `row_range_scan`: the probe input in P equal parts of rows |
| `result_sink` | `ResultSinkExec`: result mode A; `NormalizedColumns`, `RenamedColumns` |
| `result_parquet` | re-export of the kernels' `ResultParquetExec` (result mode parquet) and the tests that need this crate's codec and planning |
| `result_stream` | re-export of the kernels' `ResultStreamExec` (result mode stream) and the tests that need this crate's codec and planning |
| `flight_stream` | re-export of the kernels' Flight transport of mode stream (`send_stream`, `StreamReceiver`) |
| `two_phase_merge` | `PartialMergeExec`, `FinalMergeExec`: merge in two phases |
| `streaming_subtract` | subtract as a stream of df1 over the index of df2 |
| `logical_codec` | `BioDistLogicalCodec` |
| `bio_phys_codec` | `BioRangesPhysicalCodec`, `placeholder_props`, `recompute_with_children` |
| `physical_codec` | `IntervalJoinPhysicalCodec`, `INTERVAL_JOIN_ALGORITHM`, `INTERVAL_JOIN_LOW_MEMORY` |
| `codec_io` | binary encoding primitives, schemas as protobuf bytes |
| `cluster` | session configuration and state shared by all processes, explicit Ballista settings |
| `runner` | `connect_from_env`, environment variables, the `dist_ops` queries and output |
| `scenario` | `bench_client` scenario → SQL in a normalized output schema |
| `checksum` | row-order-independent checksum of a result (`bench_client`) |
| `cli` | strict flag parsing of the binaries |

## 2. From SQL to the logical plan

The client registers one `DistTableFunction` per operation. Calling it in SQL parses literal
arguments into a `DistPayload` and builds a `DistBioProvider` (`DistBioProvider::build`):

1. a new, private bio session with the same `bio_session_config()` as the query session;
2. every input table registered in it: a `*.parquet` file or a directory containing `*.parquet`
   files is Parquet, anything else is CSV; a missing path is a planning error naming it;
3. the vendored provider constructed with these tables (`OverlapProvider`, `MergeProvider`,
   `SubtractProvider`, `NearestProvider`, `CountOverlapsProvider` - for coverage only its schema).

`DistBioProvider` exposes the inner provider's schema and keeps the `DistPayload` beside it. The
private session must use the same configuration as the scheduler's session: it builds the
physical plans of the inputs, so its `target_partitions` decides how many partitions the scans
have, and the scheduler's distribution rules work from that number.

SQL signatures (`'strict'` = 0-based, half-open coordinates, as in polars-bio and databio-8p;
`'weak'` = 1-based, closed; the argument is mandatory):

```sql
dist_overlap (left_table, left_path, right_table, right_path, col_chrom, col_start, col_end, 'strict'|'weak')
dist_merge   (table, path, col_chrom, col_start, col_end, min_dist, 'strict'|'weak')
dist_subtract(left_table, left_path, right_table, right_path, col_chrom, col_start, col_end, 'strict'|'weak')
dist_nearest (left_table, left_path, right_table, right_path, k, include_overlaps, compute_distance,
              col_chrom, col_start, col_end, 'strict'|'weak')
dist_coverage(reads_table, reads_path, targets_table, targets_path, col_chrom, col_start, col_end, 'strict'|'weak')
```

The table names only name the tables inside the provider's private session; the paths are what
the other processes use. `bench_client` builds these calls from `--op/--left/--right/--cols`
(`kernels/distributed/scenario.rs`) and renames the output to a normalized schema (`chrom_1, start_1, end_1,
chrom_2, ...`).

## 3. Serialization

### 3.1 Logical plan: client → scheduler

On execution the client's `BallistaQueryPlanner` wraps the logical plan in
`DistributedQueryExec`, which serializes it as a datafusion-proto `LogicalPlanNode` and sends it in
`ExecuteQueryParams` (gRPC `execute_query_push`), together with the client's session settings. A
custom `TableProvider` becomes a `CustomTableScanNode` whose bytes come from the session's
`LogicalExtensionCodec`; without one the client fails with "LogicalExtensionCodec is not
provided".

`BioDistLogicalCodec::try_encode_table_provider` writes `DistQuery::encode()` (magic
`0xD1570005`: the operation's `DistPayload` and the query options of `kernels/distributed/dist_options.rs`) for a
`DistBioProvider` and delegates anything else to Ballista's default codec. On the scheduler
`SchedulerServer::parse_plan` decodes the plan, and `try_decode_table_provider` calls
`DistQuery::decode()` and rebuilds the provider with `DistBioProvider::build`, which registers
the input files again in the scheduler. Nothing of the provider's state is serialized, only the
recipe for rebuilding it:

| Operation | `DistPayload` fields (after the magic `0xD1570004` and the operation tag) |
|---|---|
| overlap | left (name, path), right (name, path), columns, `strict` |
| merge | table (name, path), columns, `min_dist`, `strict` |
| subtract | left, right, left columns, right columns, `strict` |
| nearest | left, right, left columns, right columns, `strict`, `k`, `include_overlaps`, `compute_distance` |
| coverage | left (reads), right (targets), left columns, right columns, `strict`, `coverage` |

One codec serves all operations through the tag because a `SessionConfig` accepts exactly one
`LogicalExtensionCodec`.

### 3.2 Physical plan: scheduler → executors

The scheduler encodes the plan of every task separately (Ballista 55:
`TaskManager::prepare_multi_task_definition`, one `MultiTaskDefinition` per task, after
`restrict_plan_to_partitions` narrowed it to the task's partitions) with
`PhysicalPlanNode::try_from_physical_plan` and the session's physical codec, and sends the tasks
bound to an executor in one scheduling round as one `launch_multi_task` gRPC message
(`LaunchMultiTaskParams`). The executor decodes each task's plan in `get_task_definition_vec`
with `PhysicalPlanNode::try_into_physical_plan` and the same codec. Standard DataFusion nodes
(`DataSourceExec`, `ProjectionExec`, `SortExec`, ...) are protobuf messages of datafusion-proto;
Ballista's own nodes (`ShuffleWriterExec`, `ShuffleReaderExec`, ...) go through Ballista's default
physical codec; our nodes go through the chain

```text
BioRangesPhysicalCodec        magic 0xD1570003 + tag: DataSourceExec with RowRangeParquetSource (5),
                                ResultSinkExec (6), IndexedProbeExec (7), PartialMergeExec (8), FinalMergeExec (9),
                                ResultStreamExec (10), ResultParquetExec (11)
  -> IntervalJoinPhysicalCodec   magic 0xD1570002: IntervalJoinExec (in the overlap template)
       -> BallistaPhysicalExtensionCodec (Ballista's default)
```

A node's children are serialized by datafusion-proto itself (`PhysicalExtensionNode { node,
inputs }`), so each codec writes only the node's own parameters:

| Node | Serialized | Rebuilt on the executor |
|---|---|---|
| `IndexedProbeExec` | the operation and its flags, `query_id`, index mode and `BIO_INDEX_DIR`, the indexed table (name, path) and columns, the probe columns, the result schema, **the kernel template as a nested plan** (encoded with this codec: no data, the indexed input only as a file scan) | `IndexedProbeExec::try_new` with the probe input (the node's child) |
| `DataSourceExec` with `RowRangeParquetSource` | the same scan with the plain `ParquetSource` (datafusion-proto), the planned rows per partition, the row range of every file | the scan with `RowRangeParquetSource` and the files' row ranges (`ParquetRowSelection`) |
| `ResultSinkExec` | operation, result mode, the normalized column mapping | `ResultSinkExec::try_new` |
| `ResultStreamExec` | operation, the normalized column mapping, the receiver's URL and the run's token | `ResultStreamExec::try_new` |
| `ResultParquetExec` | operation, the normalized column mapping, the directory of the result files | `ResultParquetExec::try_new` |
| `IntervalJoinExec` | `on` pairs and the filter expression as `PhysicalExprNode` (`serialize_physical_expr`), the filter's column indices and sides, `join_type`, `partition_mode`, `null_equals_null`, algorithm, low-memory flag | the filter's intermediate schema from the column indices and the input schemas; `ColIntervals` with `parse_intervals` (the function the optimizer rule uses); the node with `IntervalJoinExec::try_new` |
| `PartialMergeExec`, `FinalMergeExec` | columns, `min_dist`, `strict` | `try_new` with the node's child (the output schema follows from the columns) |

Details that matter:

- `IntervalJoinExec` has no getters for its algorithm and low-memory mode. The codec writes the
  constants `INTERVAL_JOIN_ALGORITHM` (`Algorithm::Coitrees`) and `INTERVAL_JOIN_LOW_MEMORY`
  (`false`), the values of `BioConfig::default()` that `bio_session_config()` registers in every
  session. The partition mode is restored exactly as planned: in the overlap template it stays
  `Auto` - the join is never executed as such; each task rebuilds it in mode `CollectLeft` with a
  prebuilt build side ([section 6.1](#61-overlap)). The node's embedded projection is not
  serialized (the plans here never have one; projections are separate `ProjectionExec` nodes).
- `PlanProperties` (`cache`) is not serialized. The decoder builds the node with a placeholder
  (`placeholder_props`) and immediately calls `recompute_with_children`
  (`replace_children(..., ChildrenPropertiesMode::Recompute)`), which ends in the vendored node's
  own `with_new_children` and recomputes partitioning and emission type exactly as the vendored
  code does.
- The output schema is always serialized (as a datafusion-proto `Schema`) rather than derived
  from the parameters, so the decoder does not duplicate each provider's schema logic.

### 3.3 Encoding format

`kernels/distributed/codec_io.rs`: little-endian integers, byte strings and strings prefixed with a `u32`
length, booleans as one byte, schemas as protobuf bytes. No record batch is encoded: a plan
carries no data ([section 5](#5-no-table-in-the-plan)). Each payload starts
with a `u32` magic number, which is how a codec recognizes its own nodes and delegates everything
else. The format is not versioned: the client, the scheduler and the executors must run binaries
built from the same source.

## 4. Physical planning and stages

With the adaptive planner on, the scheduler plans a job in `TaskManager::submit_plan` →
`AdaptiveExecutionGraph::try_new` → `AdaptivePlanner::try_new`, which calls
`create_physical_plan` on the scheduler's bio session. For our table scan that is
`DistBioProvider::scan`:

1. overlap, nearest, coverage and subtract: `IndexedProbeExec` over the probe input in P equal
   row ranges (`kernels/distributed/row_range.rs`), with the indexed input and, for overlap, the kernel template
   planned by the vendored provider ([section 6.1](#61-overlap), sections 6.3-6.5); merge:
   `PartialMergeExec` over the input in P equal row ranges, then `SortPreservingMergeExec` and
   `FinalMergeExec` ([section 6.2](#62-merge));
2. in result mode A, `ResultSinkExec` on top (one row `{rows, checksum}` per partition); in mode
   stream, `ResultStreamExec` (the result sent to the client, one row `{rows, checksum = null}`
   per partition, [Result delivery](#result-delivery-mode-stream)).

The scheduler session's physical optimizer then enforces the input distributions the nodes
declare (in DataFusion 55.2 the `EnsureRequirements` rule). None of the nodes in these plans
requires a hash distribution, so no hash `RepartitionExec` is inserted: the vendored `MergeExec`
and `SubtractExec`, which require `KeyPartitioned` on the chromosome, are not in the plan
(`PartialMergeExec` builds `MergeExec` inside `execute`, subtract streams over the index), and
`FinalMergeExec` requires `SinglePartition` with its input sorted. Ballista's adaptive planner
(`DistributedExchangeRule`) turns the remaining exchanges - the merge of sorted partitions in
front of `FinalMergeExec` and of the sorted results of `dist_ops` - into stage boundaries: the
producing stage ends in a `ShuffleWriterExec`, the consuming stage starts with a shuffle reader
(`RangeShuffleReaderExec` for sorted input). A `ShuffleReaderExec` reads the partitions its
own executor wrote straight from the work directory (`fetch_partition_local`) and fetches the
others from the executors that wrote them (`fetch_partition_remote`) through their Arrow Flight
service: by default as an Arrow IPC block transfer, `do_action` with the `IO_BLOCK_TRANSPORT`
action (`ballista.shuffle.remote_read_prefer_flight` is false).
The final stage's output partitions are fetched by the client with Arrow Flight `do_get`
(`fetch_partition`).

A stage has one task per input partition (`ballista.scheduler.max_partitions_per_task`, section 7).
Before sending a task, Ballista 55 narrows the leaves of its plan to the task's partitions
(`restrict_plan_to_partitions` in `ballista-scheduler/src/state/task_builder.rs`): a file scan
keeps only the task's file group, a shuffle reader only the task's partition. Leaves below a node
that collapses its input (`CoalescePartitionsExec`, `SortPreservingMergeExec`, an input that
requires `SinglePartition`) keep the full upstream. The probe scans carry their row range per
file (`FileRowRange`), so a narrowed file group keeps each file's range. The indexed input is not
a child of `IndexedProbeExec` (it is planned inside the node and executed only by the task that
builds the index), so it is not narrowed: the index always covers the whole indexed input.

## 5. No table in the plan

Earlier versions sent the indexed table of nearest and coverage inside the plan of every task
(Arrow IPC in the node's codec payload, with a guard against the gRPC message limit). That path
is removed: nearest and coverage run on `IndexedProbeExec` like overlap
([section 6.1](#61-overlap)), and a task plan carries only file paths, schemas, row ranges and the
kernel template - about 7 KB with ex-rna (9.9 M rows) as df2
(`task_plan_is_small_on_real_data`).

## 6. Per-operation execution

The plans below are shortened `EXPLAIN ANALYZE` output on the small data of the tests: overlap
of `bench_client --explain-analyze` on the generated Parquet fixture (`tests/parquet_fixture.py`,
12 and 7 rows, `BIO_TARGET_PARTITIONS=3`), merge of `dist_ops merge` on the CSV data in `data/`
(`BIO_TARGET_PARTITIONS=2`). The README has the plans' numbers on databio-8p pair 2-7. Stage ids
start at 0 (adaptive planner). The metrics of a stage are summed over its tasks.

### 6.1 overlap

Overlap runs in ONE stage of P tasks (`kernels/indexed_probe.rs`, planned by `plan_operation` in `kernels/plan.rs`):

```text
=========SuccessfulStage[stage_id=0, partitions=3]=========
ShuffleWriterExec: partitioning: UnknownPartitioning(3), metrics=[output_rows=3, ...]
  ResultSinkExec: op=overlap, mode=count, metrics=[input_rows=10]
    IndexedProbeExec: op=overlap, indexed=df2, index=shared, table=df2,
        metrics=[index_builds=1, index_loads=0, index_rows=7, index_build_time=8.74ms]
      DataSourceExec: file_groups={3 groups: ...}, file_type=parquet, rows_per_partition=[4, 4, 4]
```

**The indexed side.** `BIO_OVERLAP_INDEX_SIDE=smaller` (the default) indexes the input with fewer
rows (from the Parquet footers; a tie or a CSV input -> df2), `right` always df2, as polars-bio
does. The other input is the probe: read in P equal parts of rows (`kernels/distributed/row_range.rs`),
one part per task. The result columns are always `left_*` = df1, `right_*` = df2.

**The kernel template.** The scheduler plans the same SQL join as before through the vendored
`OverlapProvider`, with the indexed input as the join's build side (the provider's join query
reads `FROM <right table> AS b, <left table> AS a` and builds on `b`). The resulting
`ProjectionExec` over `IntervalJoinExec` (COITrees) is kept as the node's *template*: the join's
build input stays the scan of the indexed input, its probe input is replaced by an empty
stand-in, and when df1 is indexed a projection puts the columns back in the result order and
names. The template is not a child of the node, so Ballista neither restricts nor schedules it;
it travels with the node (a few KB: expressions and the file list of the indexed input).

**The index.** In `execute(p)` a task gets the index from the process registry
(`kernels/index_registry.rs`). Index mode `shared` (the default): the first task on the host builds the
build side from the template's scan with the kernel's own code (`build_prebuilt_build_side`,
vendor/PATCH.md L2), writes it to `BIO_INDEX_DIR/<query_id>/overlap/index.arrow` under a lock
file (`kernels/index_lock.rs`), and every process maps that file without a copy (`kernels/index_file.rs`): one
build per query. Mode `local`: the first task of every process builds it in memory: one build per
executor process. Either way the tasks of a process share the index through an `Arc`.

**Probing.** The task rebuilds the template's join with `IntervalJoinExec::try_new_with_build_side`
(mode `CollectLeft`, the prebuilt build side, its own part of the probe input as the right child)
and runs it: the unchanged `IntervalJoinStream` of the kernel probes batch by batch.

Metrics of `IndexedProbeExec`, summed over the tasks of the stage: `index_builds` (1 in mode
shared, one per executor process in mode local), `index_loads` (processes that mapped an index
another process built), `index_rows` (rows of the indexed input - for subtract the union intervals - counted by the building task) and
`index_build_time`; the building task also logs `index_build_ms=<n> index_rows=<n>
index_bytes=<n>`. The tests `test_overlap_single_stage_one_build`,
`test_overlap_local_builds_per_executor` and `test_no_shuffle_of_input_data` check this plan.

### 6.2 merge

Merge runs in two phases without a shuffle of its input (`kernels/two_phase_merge.rs`). Phase 1:
`PartialMergeExec`, one task per equal row range of the input, builds the vendored `MergeExec`
over its part inside `execute` (in the plan, its `KeyPartitioned` requirement would force a hash
shuffle by chromosome) and emits the merged intervals of the part sorted by chromosome,
start and end (the order in which the kernel's single pass meets them; with start alone a tie
between parts - a zero-length interval of one part and a longer one of another - would reach the
seam pass in the wrong order). Phase 2: `FinalMergeExec`, one task, reads the sorted partial
results through `SortPreservingMergeExec` and glues the intervals that meet at the seams between the parts with
the kernel's condition (`start < end + min_dist`, `<=` when not strict), adding up their
`n_intervals`. For `min_dist >= 0` (a negative value is a planning error, `kernels/distributed/dist_udtf.rs`) this
equals merging the whole input in one pass. Only the partial results are exchanged. `dist_ops
merge` on the CSV data in `data/`, `BIO_TARGET_PARTITIONS=2`:

```text
=========SuccessfulStage[stage_id=0, partitions=2]=========
ShuffleWriterExec: partitioning: UnknownPartitioning(2), metrics=[output_rows=5, ...]
  PartialMergeExec: min_dist=0, strict=true
    DataSourceExec: file_groups={2 groups: [[.../data/parts_a/a_part1.csv], ...]}, ...

=========SuccessfulStage[stage_id=1, partitions=1]=========
ShuffleWriterExec: partitioning: UnknownPartitioning(1), metrics=[output_rows=4, ...]
  FinalMergeExec: min_dist=0, strict=true
    SortPreservingMergeExec: [chrom@0 ASC, start@1 ASC, end@2 ASC], metrics=[output_rows=5, ...]
      RangeShuffleReaderExec: upstream_stage: 0, partitions: 2, ordering: chrom@0 ASC, start@1 ASC, end@2 ASC, ...
```

### 6.3 subtract

One stage of the indexed probe: df2 is indexed - per chromosome, the union of its intervals,
sorted and merged with the touching rule of `strict` (`SubtractIndex::from_batches`, kernels
c50977d; a chromosome with an inverted interval keeps a COITree of its raw bounds) - and df1 is
streamed in P equal parts (`kernels/streaming_subtract.rs`). For every df1 interval the union
intervals in its range (two binary searches, the range narrowed by one under `strict`, as the
coverage kernel does) are walked in order, and the uncovered fragments are cut with the
arithmetic of polars-bio's subtract
(`strict`: fragments end at `rs`, the cursor resumes at `re`; weak: `rs - 1` and `re + 1`).
Empty df2 intervals split df1 as in polars-bio, df2 intervals may overlap each other (the union
gives the same fragments as the previous per-row tree query and sort of the raw intervals), extra df1 columns follow their row (`take`), start and end are `Int64`. Coordinates are
`i32`: a df1 coordinate outside `i32` is a query error (polars-bio's subtract works on `i64`).
This replaces the vendored `SubtractExec`, whose `KeyPartitioned` inputs forced a hash shuffle of
both inputs by chromosome and collected each chromosome whole; it is our own code, checked
against polars-bio by the oracles (`test_subtract_matches_polars_bio`,
`test_coverage_subtract_correctness.py`).

### 6.4 nearest

One stage of the indexed probe: df2 of the scenario (the provider's left table) is indexed - its
rows as one batch and `NearestIntervalIndex` per chromosome (`build_nearest_indexes`, the function
`NearestProvider::scan` uses), in mode shared written to the index file and mapped (vendor/PATCH.md
L3); each task runs the unchanged `NearestExec` (`get_nearest_stream`) over its part of df1 with the
shared index. The side convention and `strict` are those of `kernels/distributed/scenario.rs`.

### 6.5 coverage

One stage of the indexed probe: df2 is indexed - only its interval columns, as COITrees
(`build_coitree_from_batches`, coverage) or `CountOverlapIndex` (count) per chromosome
(L1, L4 when mapped); each task runs the unchanged `CountOverlapsExec` (`get_stream` /
`get_count_stream`) over its part of df1.

### 6.6 Sorted results (`dist_ops`)

The `dist_ops` queries end with `ORDER BY`. Each partition is sorted in the operation's stage
(`SortExec ... preserve_partitioning=[true]`), and a final single-partition stage merges them
(`SortPreservingMergeExec` ← `RangeShuffleReaderExec`). On the CSV data in `data/`, with
`BIO_TARGET_PARTITIONS=2`, the stage counts are: overlap 1, merge 2, subtract 2, nearest 2,
coverage 2.

## 7. Ballista 55 configuration

The settings below are set explicitly (`src/cluster.rs`, `src/bin/ballista_node.rs`) because the
plan shapes and the work distribution described above depend on them and their Ballista defaults
differ. `bench_client --version-info` prints the values read from the cluster configuration;
`test_aqe_setting_is_explicit`, `test_scheduling_settings_are_explicit`,
`test_aqe_partition_coalescing_is_off` and `test_shuffle_codec_is_none`
(`tests/test_ballista_distribution_evidence.py`) compare them with the declarations below.

- `ballista.planner.adaptive.enabled` = `true` — the adaptive query planner (AQE) is on (also the
  Ballista 55 default; set explicitly so that a change of the default cannot change the plans
  silently). With AQE stages are numbered from 0 and the final ordered merge reads through
  `RangeShuffleReaderExec`; the strategies of section 6 are the same with the static planner
  (stages numbered from 1, `ShuffleReaderExec` in the final merge).
- `ballista.planner.coalesce.enabled` = `false` — the AQE rule that coalesces small shuffle
  partitions stays off (also the Ballista 55 default): the stage boundaries and partition counts
  of section 6 (the two-phase merge, the one-stage indexed operations) are part of their design.
- `ballista.shuffle.compression.codec` = `none` — the shuffle writer does not compress (LZ4 by
  default). The only exchanges left are the rows of result mode A (one per task), the partial
  results of merge and the results of mode `full`; on one host compressing them costs CPU and
  saves no transfer. Ballista's Flight `do_get`, through which the client fetches the final
  results, re-encodes them with LZ4 on its own (`ballista-executor` `flight_service.rs`, not
  configurable); the block transfer between executors sends the files as written.
- `ballista.scheduler.max_partitions_per_task` = `1` — one input partition per task. The default
  (0, no limit) packs as many partitions into one task as the executor has free slots, so with
  two slots a two-partition stage ran as a single task on a single executor. With 1, a stage with
  P partitions becomes P tasks spread round-robin over the executors.
- `ballista.scheduler.share_file_statistics_cache` = `false` — the scheduler's file-statistics
  cache shared across sessions is off, so every session starts cold and a query is not sped up by
  the statistics an earlier one read. (The scans of our operations are planned by the providers'
  private sessions, which this cache does not cover anyway.)
- Ballista's DataFusion settings (`ballista_restricted_configuration`, among them
  `datafusion.optimizer.enable_round_robin_repartition = false`) are applied only by the first
  `upgrade_for_ballista()` call on a configuration without the `ballista` extension. Our Ballista
  setters add that extension, so `bio_ballista_config` calls `upgrade_for_ballista()` before them.
  Without it, standalone mode inserted `RepartitionExec: partitioning=RoundRobinBatch(4)` in front
  of the operation nodes.
- Executors (`ballista_node`): an unbounded memory pool (`memory_pool_size: Some(0)`; in Ballista
  55 `None` means an automatic `FairSpillPool` of 70% of the host memory divided among the slots)
  and no session runtime cache (`session_runtime_cache_capacity: 0`, a fresh `RuntimeEnv` per
  task), so tasks and queries do not share object-store clients or Parquet footer caches.
- Push-based scheduling (`TaskSchedulingPolicy::PushStaged`) with round-robin task distribution
  (`TaskDistributionPolicy::RoundRobin`): the scheduler hands tasks to all executors in turn. With
  pull scheduling and millisecond tasks one executor can take all the work.
- `with_finished_job_data_clean_up_interval_seconds(0)` on the scheduler: the delayed clean-up of
  a finished job's data is off, so the stage files stay in the executors' work directories
  (`work_dir/job_id/stage_id/...`); the multi-process tests read them to see which executor
  computed which stage. Long-running clusters need their work directories cleaned by hand.
- The gRPC message limit of 512 MiB on the client, the scheduler and the executors
  (`BALLISTA_GRPC_MAX_MESSAGE_BYTES`). Task plans carry no data (a few KB,
  [section 5](#5-no-table-in-the-plan)); the limit is kept so that all processes agree on it.
- `target_partitions` = `BIO_TARGET_PARTITIONS` (an integer ≥ 2, default 4) in every session of
  every process, including the providers' private sessions.

## 8. Known limitations

- **The whole index in every executor.** Every task probes the index of the whole indexed input.
  In mode `shared` all executors map the same file (one copy in the page cache, shared by the
  processes); in mode `local` every executor process builds and holds its own copy. The index
  must fit in memory - in mode `local` once per executor.
- **Mode `shared` needs one host.** The lock protocol relies on an atomic `create_new` and
  `rename` in a local file system ([Index once](#index-once)).
- **A killed builder.** A builder process killed before it writes the index or the error file
  leaves only the lock; the tasks waiting for it fail after `DEFAULT_INDEX_WAIT` (600 s) instead
  of at once (`kernels/index_lock.rs`).
- **Index directories of a dead client.** The client that issued a query removes its index
  directory when the query ends (`remove_issued_index_dirs`); a client that dies leaves
  `BIO_INDEX_DIR/<query id>` behind.
- **Row ranges decode whole row groups.** DataFusion 55 applies a Parquet row selection after
  decoding a row group (no page skipping), so a part that starts or ends inside a row group
  decodes the whole group and drops the rows outside its range. When the number of parts divides
  the number of equally sized files, every part is a set of whole files and nothing is decoded
  twice.
- **`target_partitions` ≥ 2.** `ballista_node` and `bench_client` reject
  `BIO_TARGET_PARTITIONS` < 2 at start-up with exit code 2; `dist_ops` and `ballista_genomics`
  stop with a panic in `bio_session_config` (exit code 101). The check comes from the plans with
  a hash shuffle by chromosome, which ran in one stage at 1 partition; the plans here have no
  hash shuffle and would be correct at 1, but the check and the benchmark's mapping (parallelism
  1 runs one executor with 2 partitions) are kept. All processes get the same value.
- **Shared file system.** The logical payload carries the input paths as given; the client and
  the scheduler resolve them in their working directories when they register the tables, and the
  physical plan carries absolute file paths that every executor opens itself. All processes must
  see the same files at the same paths, and the client and the scheduler must run in the same
  directory when relative paths are used.
- **One machine.** `ballista_node` binds the scheduler and the executors to 127.0.0.1 and the
  executors announce themselves (and find the scheduler) as `localhost` (`run_scheduler`,
  `run_executor` in `src/bin/ballista_node.rs`), so a cluster of these processes runs on a single
  host. Several machines would need configurable addresses in `ballista_node` and storage that
  every machine sees under the same paths.
- **Same build everywhere.** The codec payloads are not versioned, and the codecs assume the
  algorithm and memory mode of `BioConfig::default()`; the client, the scheduler and the executors
  must run binaries built from the same source.
- **Executor start-up.** An executor connects to the scheduler once, at start-up
  (`scheduler_connect_timeout_seconds` = 0, the Ballista default): start the scheduler first.
- **Operations.** Only the five operations are exposed. The vendored `cluster` operation cannot
  be distributed: its `ClusterIdCoordinator` is an in-process barrier (`vendor/PATCH.md`).

## 9. The vendored algorithm crate

**Logic patches.** Besides the visibility patches below, the vendored crates carry logic
patches, listed first in `vendor/PATCH.md` ("LOGIC PATCHES (not visibility-only)") and marked
in the code with `// LOGIC PATCH (ballista-genomics)` (the marker predates the move to
genomics-interval-kernels): L1 - `coitrees` 0.4.0 vendored with a
fixed node layout, node storage that may be borrowed from a mapped index file and an export of
the nodes; L2 - `IntervalJoinExec` accepts a prebuilt build side; L3, L4 - the arrays of
`NearestIntervalIndex` and `CountOverlapIndex` may be borrowed. None changes an algorithm;
each has tests comparing the results with and without it.

`vendor/datafusion-bio-function-ranges/` is `datafusion/bio-function-ranges` from tag v0.25.0 of
[biodatageeks/datafusion-bio-functions](https://github.com/biodatageeks/datafusion-bio-functions)
(Apache-2.0, BiodataGeeks Team) with two patches that change visibility only:

- **patch 1:** `pub mod intervals` and a re-export of `ColInterval`, `ColIntervals` and
  `parse_intervals`: `IntervalJoinExec::try_new` takes a `ColIntervals`, which could not be named
  from outside the crate;
- **patch 2:** `pub` on `MergeExec`, `SubtractExec`, `NearestExec`, `CountOverlapsExec` and their
  fields, on `CountOverlapsIndex` and `build_nearest_indexes`, and re-exports including
  `build_coitree_from_batches` and `build_count_index_from_batches`: these nodes have no
  constructors or getters, so a codec could neither read nor build them.

`vendor/PATCH.md` lists every change, the origin and licence of the copy, the command that checks
the copy against the clean upstream tag (only `pub`, re-exports, comments and the marked logic
patches may differ), and how
to move the patches to a new upstream version. Both patches are candidates for upstream; once
they are released, the dependency can go back to the published crate. All construction of the
patched nodes is confined to the `build_*_exec` functions (`kernels/distributed/bio_phys_codec.rs`,
`kernels/indexed_probe.rs`), so a different upstream API shape (constructors and getters instead of
public fields) changes only those functions.

## 10. Building

- Rust from `rust-toolchain.toml` and a C toolchain for linking. `protoc` is not needed: no build
  script in the dependency tree runs it with the features used here (`ballista-core` ships its
  generated protobuf code and compiles `.proto` files only when its `proto/` directory is present,
  which the published crate does not include; `ballista-scheduler` compiles protobuf only with its
  `keda-scaler` feature, which is not enabled).
- `cargo build --bins` builds the debug binaries the tests use;
  `cargo build --release --bins` builds the binaries for measurements.
- **Memory limits.** Every binary links the Ballista scheduler and executor with all of
  DataFusion. On a machine with little memory build with `CARGO_BUILD_JOBS=1`, so that only one
  binary is linked at a time; the `dev` profile has no debug info for the same reason (with full
  debug info the linker exhausted RAM and swap on the development laptop, whose Linux VM had
  3.5 GB of RAM at the time; see the comment in `Cargo.toml`). With one job a cold release build
  takes on the order of an hour on a 6-core laptop.
- **The kernels.** `genomics-interval-kernels` is a git dependency with a pinned `rev`
  (`Cargo.toml`); `Cargo.lock` records the same commit and CI builds with `--locked`.
  `bench_client --version-info` reports `kernels_source`: `git:<rev>` for a build from cargo's
  checkout of the pinned commit, `path:<dir>` for a build from a local copy (the benchmark harness
  rejects such builds). A local copy is used only through an explicit config file, never through a
  committed one: `cargo --config <file>` with
  `[patch."https://github.com/mkowalewski1282/genomics-interval-kernels"]`
  `genomics-interval-kernels = { path = "<dir>" }` (cargo then rewrites `Cargo.lock`; restore it
  before committing).
- **COITree variant.** `coitrees` picks its tree implementation at compile time: `AVXCOITree`
  with AVX2, `NeonCOITree` with NEON, `BasicCOITree` otherwise. polars-bio 0.37.0 builds its Linux
  x86_64 wheel with `-Ctarget-cpu=skylake` (its `publish_to_pypi.yml`), so its kernels use the AVX
  variant. `.cargo/config.toml` sets the same target CPU for `x86_64-unknown-linux-gnu`, so both
  engines run the same variant (COITree variant: avx, matching the polars-bio wheel). Builds
  before this setting used `BasicCOITree` on x86_64.

## 11. Reproducing the plans

The plans of section 6 come from a cluster started as below (release binaries, repository root;
`$D` is the databio-8p directory). Every process gets the same `BIO_TARGET_PARTITIONS`:

```bash
export BIO_TARGET_PARTITIONS=2
# The scheduler's REST API listens on the same port as its gRPC service.
executors() { curl -sf http://127.0.0.1:50050/api/executors | python3 -c 'import json, sys; print(len(json.load(sys.stdin)))'; }
./target/release/ballista_node scheduler --port 50050 &
# An executor connects to the scheduler only once, at start-up: wait until the scheduler answers.
until curl -sf http://127.0.0.1:50050/api/executors > /dev/null; do sleep 0.5; done
mkdir -p /tmp/ex1 /tmp/ex2
./target/release/ballista_node executor --scheduler-port 50050 --port 50051 --grpc-port 50052 \
    --work-dir /tmp/ex1 --concurrent-tasks 1 &
./target/release/ballista_node executor --scheduler-port 50050 --port 50061 --grpc-port 50062 \
    --work-dir /tmp/ex2 --concurrent-tasks 1 &
until [ "$(executors)" = 2 ]; do sleep 0.5; done
export BALLISTA_SCHEDULER_URL=df://localhost:50050
./target/release/bench_client --op overlap --left $D/exons --right $D/ex-anno --explain-analyze overlap_2-7.txt
./target/release/bench_client --op merge --left $D/ex-anno --explain-analyze merge_7.txt
```

`dist_ops <operation>` writes the plan of its CSV query to `output/dist_<operation>_explain.txt`
(or to `$DIST_OUTPUT_DIR`); `tests/test_ballista_distribution_evidence.py` parses these files.
With `RUST_LOG=info` the executors log every task they run and every index they build
(`index_build_ms=... index_rows=... index_bytes=...`).

## Index once

Overlap, nearest, coverage and subtract run in one stage of P tasks (`IndexedProbeExec`,
`kernels/indexed_probe.rs`). Every task streams its equal row range of the probe input through the
unchanged kernel of the vendored crate against an index of the whole other input; the index is
built once per query, not once per task. The options travel with the query in its payload
(`DistQuery`, `kernels/distributed/dist_options.rs`), so the scheduler and every executor act on the client's
values:

| variable | values | default | meaning |
|---|---|---|---|
| `BIO_INDEX_MODE` | `shared`, `local` | `shared` | `shared`: one task of the query builds the index into a file, every executor maps it; `local`: the first task in each executor process builds the index in memory |
| `BIO_OVERLAP_INDEX_SIDE` | `smaller`, `right` | `smaller` | overlap indexes the input with fewer rows (Parquet footers) or always df2, as polars-bio does; nearest and coverage index df2, subtract indexes df2 and streams df1 |
| `BIO_INDEX_DIR` | a directory every cluster process sees | `<cwd>/.bio_index` | index files of mode `shared`, one subdirectory per query |

**Mode `shared`.** Every task that needs the index calls `build_or_wait`
(`kernels/index_lock.rs`) on `BIO_INDEX_DIR/<query id>/<kind>`:

1. `index.arrow` exists → it is loaded;
2. otherwise the task tries to create `index.lock` with `create_new`; the one that succeeds builds
   the index into `index.arrow.building` and renames it to `index.arrow`, or writes the error to
   `index.error` (also when the task is cancelled before it finishes);
3. the others poll for `index.arrow` or `index.error`, at most `DEFAULT_INDEX_WAIT` (600 s).

`create_new` and `rename` are atomic in a local file system, so the protocol holds for the
processes of one host. Several hosts would need an atomic create on shared storage (for example a
conditional write to object storage); that is not supported. The file is Arrow IPC with one
section per tree or array (`kernels/index_file.rs`: header `BGIDX001` version 2 with the index kind,
the COITree variant and its node size; buffers aligned to 64 bytes). It is loaded with `mmap`
and used where it lies: the COITree nodes and the index arrays are borrowed from the mapping
(`COITree::from_borrowed`, `SliceStorage::borrow`), and the rows of the indexed input are decoded
from it by `StreamDecoder` with `require_alignment`, so their arrays point into the mapping too.

**Mode `local`.** No file and no lock: the first task of the query in each executor process
builds the index from the whole indexed input, the other tasks of that process wait for it.

**Per-process registry.** In both modes the tasks of one executor process share one index per
kind through `kernels/index_registry.rs` (a `OnceCell` per kind of the current query). When a task of
another query arrives, the entries of the previous query are dropped; its memory is freed when
its last task ends. Index files are never removed by an executor: the client that issued the
query removes its directory when the query ends (`dist_udtf::remove_issued_index_dirs`).

**What is logged and measured.** The task that builds an index logs
`index_build_ms=... index_rows=... index_bytes=...` (in mode `shared` the time includes writing
and mapping the file) and adds to the node's metrics `index_builds`, `index_loads`, `index_rows`
and `index_build_time`, visible in `EXPLAIN ANALYZE`.

## Result delivery (mode stream)

The transport and the node that sends a task's result are in genomics-interval-kernels
(`flight_stream`, `result_stream`, feature `flight`; paths `kernels/...` below), shared with
sail-genomics, whose `mapInArrow` tasks send their results with the same code; this crate puts
`ResultStreamExec` at the top of the last stage and encodes it in its plans.

In mode `full` the last stage ends in Ballista's `ShuffleWriterExec`: the result is written to
Arrow IPC files on the executors' disks, and the client fetches the partitions one after another
over Flight `do_get` (LZ4, [section 7](#7-ballista-55-configuration)) once the job is
`Successful`. Mode A (`ResultSinkExec`) does not deliver the rows at all. Mode `stream`
(`bench_client --result-mode stream-count|stream-checksum`) delivers every row to the client
while it is computed, with Ballista unchanged:

```text
kernel → ResultStreamExec (rename, no copy; view columns as offsets and bytes) → channel (2 batches) → Flight do_put (IPC, no compression)
       → receiver: count (stream-count) or count + checksum (stream-checksum), batch dropped
ResultStreamExec → {rows, checksum = null} → ShuffleWriterExec → client (P summary rows)
```

- **Endpoint and token.** The client starts the receiver (or is given one, `--stream-to URL
  --stream-token HEX`) and puts its address and a 64-bit token (from the time, the process id and a counter, unique per
  run) into the query options
  (`DistOptions.stream_endpoint`, `kernels/distributed/dist_options.rs`). They travel with the query to the
  scheduler and every executor, and `ResultStreamExec` carries them through the physical codec
  (`kernels/distributed/bio_phys_codec.rs`, tag 10). Mode `stream` without an endpoint is a plan error.
- **One stream per partition of a task** (`kernels/result_stream.rs`). Each partition of
  `ResultStreamExec` opens one `do_put` with the descriptor path `[token as 16 hex digits,
  stream id]`. Ballista hands every task a plan restricted to its own partitions (the task sees
  partition 0 of 1 with `MAX_PARTITIONS_PER_TASK = 1`), and only the shuffle writer above knows
  the stage-wide partition; the stream id is therefore the task attempt from the task context
  (`TID job/stage.attempt/task.attempt`) and the partition within the task's plan. A task
  returns its summary row only after the receiver has answered the `do_put`, which it does after
  consuming the whole stream: when the query ends, every row is counted.
- **End marker.** A complete stream ends with a message that carries only
  `STREAM_END_MARKER` in its `app_metadata` (`kernels/flight_stream.rs`). A stream that ends
  without it - the operation failed, the task was cancelled - is not a complete partition.
- **No silent loss or duplication.** The receiver rejects a stream with a foreign token (a stream
  of another run), a second stream with the same id, and a stream without its end marker, and
  `finish` fails with the reason. Then it compares the rows it received with the sum of the rows
  the tasks report: a missing stream, or a task that Ballista retried after its first attempt
  had sent its rows (the retry sends them again under a new id), makes them differ, and the run
  fails.
- **Bounded memory.** Per stream, the sender holds one batch taken from the operation, at most
  `STREAM_CHANNEL_CAPACITY` (2) batches in the channel, the messages of one batch in the encoder
  (it splits batches into messages of about 2 MiB), one encoded message in tonic and at most the
  receiver's HTTP/2 window in flight; flow control holds the task back when the receiver does
  not keep up. The receiver holds its window, one message in tonic's buffer and one decoded
  batch, dropped after counting. Neither side buffers the result.
- **HTTP/2 windows of the built-in receiver** (`ReceiverWindows::TUNED`,
  `kernels/flight_stream.rs`): 8 MiB per stream and per connection (every stream has its own
  connection) and 1 MiB frames. With hyper's server defaults (1 MiB windows, 16 KiB frames) a
  sender stalls after 1 MiB while the receiver decodes a message of about 2 MiB, because tonic
  reads the body only when it needs the next message. The window also bounds what the receiver
  holds per stream. `stream_throughput` (an ignored unit test in `kernels/flight_stream.rs`, run in
  release) compares both settings; on the development laptop (8 GB of overlap-like batches,
  senders and receiver in one process) the tuned settings raised P = 1 from 0.7 to 0.9 GB/s and
  left P = 4 and 8 at about 0.7 GB/s. `STREAM_BENCH_URL` points the same senders at an external
  receiver: into a pyarrow Flight server pinned to two CPUs they reached 0.8 GB/s at P = 1 and
  1.0 GB/s at P = 4 and 8.
- **Where the time goes** (overlap 7-8 on the development laptop, release binaries, the cluster
  of the benchmark; diagnostics, not the series): delivering the 307 M rows (10.18 GB on the
  wire) costs the executors about 1.9 s of CPU per GB at P = 1 (stack samples: IPC encoding,
  prost's copy into tonic's buffer, the cast of view columns, socket writes) and the client's
  receiver about 3.5 s of CPU per GB, a third of it in the kernel's TCP receive. On the two CPUs
  of the system core either receiver - Rust or pyarrow - takes about 0.6-0.7 GB/s. At P = 8 the
  machine is saturated: result mode A alone uses 4.5 times the CPU time of P = 1 (SMT siblings,
  memory bandwidth), and the stream's share grows in the same proportion. Allocator settings
  (glibc mmap and trim thresholds) and more CPUs for the receiver changed nothing measurable.
- **Time limits.** A sender that cannot connect within `STREAM_CONNECT_TIMEOUT` (5 s) fails its
  task; a broken connection fails the task at once, and so the query. After the query the
  receiver waits at most `STREAM_FINISH_TIMEOUT` (30 s) for streams that are still open, then
  fails.
- **Merge.** The last stage of merge (`FinalMergeExec`) has one partition: one stream.
- **Receivers.** The built-in receiver (`StreamReceiver`, a tonic Flight server on
  `127.0.0.1:0`, only `do_put`) runs inside `bench_client`, on the client's CPUs. An external
  receiver - the Python runner of the benchmark - follows the same protocol;
  `tests/support/flight_receivers.py` is a minimal one.
- **Timing.** With the built-in receiver `t_total_s` runs from sending the query to the later of
  the query's end and the last received batch, and `phases.first_batch_s` and
  `phases.last_batch_s` are the first and the last received batch. The query ends after its
  last stream (the client polls Ballista's job status, then fetches the summary rows), so
  `t_total_s - phases.last_batch_s` is what completing the query adds. With an external receiver `bench_client` reports the query's time and the wall-clock
  instants `extra.t_submit_unix` and `extra.t_done_unix`, from which the receiver measures to its
  own last batch.
- **Metrics** of `ResultStreamExec` in `EXPLAIN ANALYZE`: `output_rows` (the rows sent; the node
  itself emits one summary row per partition), `bytes_sent` (the Arrow memory size of the batches
  sent, `get_array_memory_size`: buffers shared by several batches are counted with each; not
  the bytes on the wire) and `send_time` (the time between handing a batch to the sender and
  asking the operation for the next one: waiting for room in the channel, i.e. for the
  receiver).
- **Shutdown.** `finish` stops the receiver's accept loop gracefully (at most 5 s, then it is
  aborted); dropping a `StreamReceiver` aborts it. Connections tonic has already accepted run
  in tasks of their own until their streams end; `bench_client` exits right after `finish`.

## Result files (mode parquet)

Mode `parquet` (`bench_client --result-mode parquet --parquet-dir DIR`) puts
`ResultParquetExec` of genomics-interval-kernels (`result_parquet`) at the top of the last stage,
where mode A has `ResultSinkExec` and mode stream `ResultStreamExec`; the codec carries the
operation, the normalized columns and the directory (tag 11), and the query options carry the
directory to the tasks (`DistOptions::parquet_dir`, absolute: the executors run in other working
directories).

```text
kernel → ResultParquetExec (rename, no copy) → Parquet writer of arrow-rs (encoding on the task's thread)
       → DIR/part-<task attempt>-<partition>.parquet (tokio::fs), closed before the summary row
ResultParquetExec → {rows, checksum = null} → ShuffleWriterExec → client (P summary rows)
```

- **No data between tasks.** Every task writes its own file; nothing is gathered into one task
  (DataFusion's own `COPY TO` / `write_parquet` needs a single input partition, which in Ballista
  would be one more stage reading every partition).
- **Where the clock stops.** At the last summary row: every task has closed its file (footer
  written, the writer flushed and shut down) - the files are complete and readable, their pages
  in the page cache. `bench_client` then runs `sync` and reports its time in `extra.sync_s`, so
  close time + `sync_s` is the time to the disk.
- **The directory.** It must exist and be empty: a task refuses to overwrite a file, and a file
  left by another run would be counted with this one's. On one host it is a local directory; on
  a cluster it has to be shared by the executors or local to every node (then the files of a
  result are spread over the nodes).
- **File settings** (`result_writer_properties`): snappy, row groups of 1,048,576 rows, dictionary
  encoding, DataFusion's page and statistics defaults, the Arrow schema kept in the metadata - the
  settings polars-bio writes with in the benchmark (genomics-engines-bench).

## Copy audit

Every hop of the data from the input files to the result, for the nodes of this crate
(`ResultSinkExec`, `ResultStreamExec`, `ResultParquetExec`, `IndexedProbeExec`, `PartialMergeExec`,
`FinalMergeExec`) and the kernels
they run. "No" means the batches or buffers are passed by reference (`Arc`) or borrowed from a
mapping; "yes" names the copy and why it is needed. Paths are abbreviated: `kernels/` =
`src/` of genomics-interval-kernels (at the pinned commit), `ranges/` =
`vendor/datafusion-bio-function-ranges/src/` there.

| hop | where (file:line) | copy | why |
|---|---|---|---|
| Parquet file → probe batches (`IndexedProbeExec`, `PartialMergeExec` input) | `kernels/distributed/row_range.rs` (`RowRangeParquetSource`) | no (decode) | Parquet pages are decoded into Arrow arrays once; a row group that a part's range cuts is decoded whole ([section 8](#8-known-limitations)) |
| probe batches → kernel | `kernels/indexed_probe.rs:563`, `:568`, `:577`, `:597` | no | the kernel's child is the task's probe scan; batches are passed as `Arc`s |
| indexed input → overlap index (build) | `ranges/physical_planner/joins/interval_join.rs:902` | yes | `build_left_data` concatenates the indexed input into one batch and builds the COITrees from it, as polars-bio does; once per query (`shared`) or per executor (`local`) |
| indexed input → nearest index (build) | `kernels/indexed_probe.rs:371`, `:372` | yes | one batch of the indexed input (`concat_batches`) and the sorted per-chromosome arrays of `build_nearest_indexes` |
| indexed input → coverage, count, subtract index (build) | `kernels/indexed_probe.rs:378`, `:386` | yes | `build_coitree_from_batches` copies the intervals into COITree nodes (coverage); `SubtractIndex::from_batches` copies them into the union arrays (subtract) |
| index → index file (write, mode `shared`) | `kernels/index_file.rs:252`, `:262`, `:268` | yes | `node_bytes` and `plain_bytes` copy the nodes and arrays into the IPC buffers, the rows are IPC-encoded; written one section at a time, once per query |
| index file → index (load, mode `shared`) | `kernels/index_file.rs:414`, `:419`, `:496`, `:507` | no | `mmap` wrapped in one `Buffer` (`from_custom_allocation`); trees, arrays and rows borrowed from it |
| index → stream of bytes → index file (`IndexBuildExec`, mode `broadcast`) | `kernels/index_build.rs:240`, `:262` | not used by this crate | for an engine that broadcasts the index (datafusion-distributed-genomics); a query with `BIO_INDEX_MODE=broadcast` fails here, because its plan has no index input |
| index → tasks of one process | `kernels/index_registry.rs:82`, `kernels/indexed_probe.rs:575` | no | one `Arc<IndexData>` per kind; `RecordBatch::clone` clones `Arc`s |
| nearest: indexed start/end → kernel | `ranges/nearest.rs:291` | yes | `get_nearest_stream` copies the start and end columns of the indexed batch into `Vec<i32>` once per task (for distances); not per probe batch |
| overlap: probe batch → join keys and bounds (in the kernel) | `ranges/physical_planner/joins/interval_join.rs:1935` | yes (per probe batch) | the unchanged `IntervalJoinStream` evaluates the probe's bounds as new `Int32` arrays (`evaluate_as_i32`, e.g. `pos_end - 1` under `strict`) and hashes the chromosome keys, as in polars-bio |
| overlap result columns | `ranges/physical_planner/joins/interval_join.rs:1628`, `:1631` | yes | `take` of the matching rows of both sides: the result rows are new |
| nearest result columns | `ranges/nearest.rs:456`, `:463` | yes | `take` of the indexed and the probe rows |
| coverage result columns | `ranges/interval_tree.rs:281` | no (probe columns) | the probe columns are reused, only the count column is new |
| subtract: probe coordinates | `kernels/streaming_subtract.rs:83`, `:73`, `:74` | no (Utf8 / Utf8View / LargeUtf8, `Int32`) | read where they lie with the kernels' `get_join_col_arrays`; `Int64` or unsigned coordinates (e.g. inferred from CSV) are narrowed to `i32`, a copy per batch |
| subtract result columns | `kernels/streaming_subtract.rs:151` | yes | the pieces of df1 rows are new rows: new start/end, `take` of the other columns |
| merge phase 1: part → merged intervals (`PartialMergeExec`) | `kernels/two_phase_merge.rs:204`, `ranges/grouped_stream.rs:94` | yes | the kernel collects the part's coordinates per chromosome and sorts them; the merged intervals are new rows |
| merge: partial results → phase 2 | `kernels/two_phase_merge.rs:74` | yes (shuffle) | the partial results cross tasks: shuffle file (Arrow IPC, uncompressed) and `SortPreservingMergeExec`; the only data merge exchanges |
| merge phase 2: glue (`FinalMergeExec`) | `kernels/two_phase_merge.rs:292` | yes | the glued intervals are new rows (merge's result) |
| result → sink (`ResultSinkExec`, mode A) | `kernels/result_sink.rs:110`, `:250` | no (mode `count`); yes (mode `checksum`) | key columns selected by `Arc`; in mode `count` only their lengths are read. Mode `checksum` turns every key column into per-row codes (`kernels/checksum.rs:67`; chromosomes cast to Utf8 at `:114`, coordinates to `Int64` at `:128`), new vectors per batch |
| sink → client (mode A) | Ballista shuffle writer, Flight `do_get` | yes (one row per task) | `{rows, checksum}` of each task: 16 bytes per task cross processes |
| result → stream (`ResultStreamExec`, mode `stream`) | `kernels/result_stream.rs`, `kernels/result_sink.rs:110` | no | all columns renamed to the normalized schema by `Arc` (`RenamedColumns`); the batches are passed to the sender as they come |
| view columns → sender (mode `stream`) | `kernels/result_stream.rs` (`to_wire_types`) | yes (`Utf8View`, `BinaryView` columns) | cast to `Utf8` / `Binary`: offsets and the bytes of every value are copied. A view column keeps every data buffer of the arrays it was taken from (`take`, `concat_batches`, Parquet pages), which Arrow IPC would send with every batch (1078 instead of 48 bytes per row of overlap fBrain-DS14718 × exons); without them a view still takes 16 bytes per value, a contig name as offset and bytes about 8. Overlap 7-8: 14.75 GB as views, 10.18 GB as offsets and bytes on the wire; the receivers get `Utf8` where the kernels produce `Utf8View` |
| stream → socket (mode `stream`, sender) | `kernels/flight_stream.rs`, prost `encoding.rs:663` | yes (twice) | `FlightDataEncoder` writes the buffers of every batch into the body of a Flight message (Arrow IPC, uncompressed, split at about 2 MiB); prost then copies the message into tonic's send buffer, which hyper writes to the TCP socket. At most `STREAM_CHANNEL_CAPACITY` (2) batches wait between the operation and the encoder |
| result → file (`ResultParquetExec`, mode `parquet`) | `kernels/result_parquet.rs`, `kernels/result_sink.rs:110`, parquet 59.3.2 `arrow_writer`, tokio `fs::File` | yes (encoding, then three copies of the encoded bytes) | all columns renamed to the normalized schema by `Arc` (`RenamedColumns`); the Parquet writer of arrow-rs encodes every value into the pages of the open row group (dictionary indices, plain values, snappy) - the format change Parquet needs, not a copy of Arrow buffers. When a row group is complete (1,048,576 rows) its encoded pages are copied into the writer's buffer (so a task holds about twice one encoded row group for a moment), `tokio::fs::File` copies that buffer in chunks of up to 2 MiB to a blocking thread, and `write(2)` copies them into the page cache, where they stay until the kernel writes them to the disk (`sync` after the clock) |
| socket → receiver (mode `stream`, Rust receiver) | `kernels/flight_stream.rs`, tonic `codec/decode.rs:281`, arrow-flight `decode.rs:344` | yes (once or twice) | tonic copies the HTTP/2 frames of a message into its decode buffer; the message body is then wrapped as an Arrow buffer without a copy when it is 64-byte aligned, otherwise copied once more to align it; the batch is counted (or hashed, mode `stream-checksum`) and dropped |
| sink → client (mode `stream`) | Ballista shuffle writer, Flight `do_get` | yes (one row per task) | as in mode A: `{rows, checksum = null}` of each task, after its stream is consumed |
| result → client (mode `full`) | Ballista shuffle writer, Flight `do_get` | yes | every result row crosses processes (IPC file, then `do_get` with LZ4, [section 7](#7-ballista-55-configuration)) |
| task plan → executor | `kernels/distributed/dist_provider.rs` (`task_plan_is_small`) | no data | the plan carries paths, schemas, row ranges and the kernel template, about 7 KB ([section 5](#5-no-table-in-the-plan)) |
