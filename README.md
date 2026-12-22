# ballista-genomics

The five genomic interval operations of [polars-bio](https://github.com/biodatageeks/polars-bio)
(overlap, nearest, coverage, merge, subtract) running distributed on
[Apache Ballista](https://github.com/apache/datafusion-ballista) 55, computed by the same
algorithm crate polars-bio is built on,
[`datafusion-bio-function-ranges`](https://github.com/biodatageeks/datafusion-bio-functions).
Ballista and DataFusion are used as released. The engine-independent part - the kernels, the
index built once per query, the planning of an operation, the codecs, the result modes - lives in
[genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels), which datafusion-distributed-genomics and sail-genomics use too,
so the engines run the same code. There the algorithm crate and `coitrees` are vendored with visibility patches and four
marked logic patches ([`vendor/PATCH.md`](https://github.com/mkowalewski1282/genomics-interval-kernels/blob/main/vendor/PATCH.md), section "LOGIC PATCHES (not
visibility-only)"); this repository depends on a pinned commit of it (`Cargo.toml`, `rev`).

The full technical description (codecs, the index built once per query, per-operation
execution, Ballista settings, known limitations, the copy audit) is in
[TECHNICAL.md](TECHNICAL.md).

## What it is

polars-bio runs its interval operations inside one process on DataFusion. Each operation is a
DataFusion `TableProvider` whose physical plan contains a custom node (`IntervalJoinExec`,
produced by the crate's optimizer rule for overlap; `MergeExec`, `SubtractExec`, `NearestExec`,
`CountOverlapsExec`, built directly in `scan()`). Ballista can run such a plan on a cluster only
if it can serialize it twice: the logical plan from the client to the scheduler, and every
stage's physical plan from the scheduler to the executors. The serialization and a plan shape for
a cluster are in genomics-interval-kernels (`distributed/` below is its `src/distributed/`, shared
with datafusion-distributed-genomics); this crate adds what is Ballista's - the logical codec, the
cluster's configuration and the binaries:

- **One index per query, equal parts of the other input.** Overlap, nearest, coverage and
  subtract run in one stage of P tasks (`IndexedProbeExec` of genomics-interval-kernels,
  planned by its `plan_operation`). Each task
  reads one of P equal row ranges of the probe input (`distributed/row_range.rs`) and streams it through
  the vendored kernel against an index of the whole other input. The index is built once per
  query and mapped by every executor (`BIO_INDEX_MODE=shared`, a lock file in `BIO_INDEX_DIR`,
  `index_lock.rs`, `index_file.rs` of genomics-interval-kernels) or built once per executor process
  (`BIO_INDEX_MODE=local`). No shuffle and no table inside the plan.
- **Merge in two phases** (`two_phase_merge.rs` of genomics-interval-kernels): each task merges its equal part
  (`PartialMergeExec`), one task glues the seams between the parts (`FinalMergeExec`). Only the
  partial results are exchanged.
- **Result mode A** (`ResultSinkExec` of genomics-interval-kernels, `bench_client --result-mode count|checksum`): each
  task reduces its result to one row `{rows, checksum}` (`ResultSinkExec`), so the measured time
  covers the computation, not the transfer of the result to the client. Mode `full` returns the
  rows.
- **Result mode stream** (`bench_client --result-mode stream-count|stream-checksum`; the
  transport and `ResultStreamExec` are in genomics-interval-kernels, feature `flight`, shared with
  sail-genomics): each task sends its result over Arrow Flight to a receiver of the client while it
  is computed (`do_put`, uncompressed, no disk), so the measured time covers the computation and
  the delivery of every row.
- **Result mode parquet** (`bench_client --result-mode parquet --parquet-dir DIR`;
  `ResultParquetExec` is in genomics-interval-kernels, shared with sail-genomics): each task writes
  its result to its own Parquet file in `DIR` (snappy, row groups of 1,048,576 rows) and returns
  one row `{rows, null}`, so the measured time covers the computation and the writing of every
  row, up to the closed files; `sync` after the clock reports the time to the disk.
- **SQL table functions** `dist_overlap`, `dist_nearest`, `dist_coverage`, `dist_merge` and
  `dist_subtract` (`distributed/dist_udtf.rs`), registered in the client session, and
  **`DistBioProvider`** (`distributed/dist_provider.rs`), a `TableProvider` that keeps the query
  (`DistQuery`: the operation's arguments and the options, `distributed/dist_payload.rs`,
  `distributed/dist_options.rs`) so the plan can be rebuilt on the other side of the network.
- **A logical codec**, `BioDistLogicalCodec` (`src/logical_codec.rs`, client to scheduler), and
  **physical codecs**, `BioRangesPhysicalCodec` (`distributed/bio_phys_codec.rs`; the nodes above and
  the row-range scan) delegating to `IntervalJoinPhysicalCodec` (`distributed/physical_codec.rs`; the
  overlap kernel template), which delegates to Ballista's default codec (scheduler to
  executors).
- **One session configuration for every process** (`src/cluster.rs`): codecs, the bio planner
  rules and the Ballista settings the plans depend on.

Binaries (`src/bin/`, `src/main.rs`):

| Binary | Purpose |
|---|---|
| `ballista_node` | a cluster node as a separate process: `scheduler` or `executor`, with the codecs |
| `bench_client` | runs one operation on Parquet or CSV data and prints one JSON line (rows, checksum, time); `--explain-analyze` writes the distributed plan with metrics instead |
| `dist_ops` | runs one operation on the small CSV data in `data/`, prints the result and writes it with the `EXPLAIN ANALYZE` plan to `output/` |
| `ballista_genomics` | `dist_ops overlap` kept as a separate entry point (`src/main.rs`) |
| `merge_local`, `nearest_local`, `coverage_local`, `subtract_local` | the vendored operations on plain DataFusion in one process (test references) |

`bench_client`, `dist_ops` and `ballista_genomics` share the client side:
`runner::connect_from_env()` connects to a scheduler given in `BALLISTA_SCHEDULER_URL` (a cluster
of separate processes) or, without it, starts Ballista's standalone mode (scheduler and executor
inside the client process).

## Query flow

One query on a cluster of separate processes, from the client to the result: first an overview,
then every step in detail. Arrows are messages between processes; boxes are work inside one
process. Capitals mark where the plan is serialized (LOGICAL PLAN, PHYSICAL PLAN) and where data
crosses processes: the INDEX file that one task writes and every executor maps (mode `shared`),
shuffle data between executors (merge only; Arrow Flight `do_action` block transfer), and the
final result to the client (Arrow Flight `do_get`).

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client
    participant S as Scheduler
    participant E as Executors

    Note over C: 1. Build the query:<br/>SQL with our table function,<br/>e.g. dist_overlap(...)
    C->>S: 2. LOGICAL PLAN,<br/>serialized by our logical codec
    Note over S: 3. Decode our table provider,<br/>plan one stage of P tasks<br/>(merge: two stages)
    loop every stage
        S->>E: 4. Tasks: PHYSICAL PLAN,<br/>serialized by our physical codec
        Note over E: 5. Build or map the INDEX,<br/>run the vendored kernel over<br/>the task's part (merge: SHUFFLE<br/>DATA of the partial results)
        E-->>S: 6. Task status
    end
    S-->>C: 7. Job done, locations<br/>of the final partitions
    C->>E: 8. Fetch the RESULT (Arrow Flight)
    E-->>C: result batches
```

In words:

1. The client builds the query: SQL that calls one of our table functions.
2. The logical plan goes to the scheduler; our logical codec serializes our part of it.
3. The scheduler decodes our table provider and plans one stage of P tasks, each with an equal
   row range of the probe input (overlap, nearest, coverage, subtract), or two stages for merge
   (each task merges its part, one task glues the seams).
4. For every stage the scheduler sends tasks to the executors; our physical codec serializes the
   interval operators in the plan of every task.
5. Executors build the index once (or map the file another task built) and run the interval
   kernels (from the vendored crate) over their parts; only merge exchanges shuffle data.
6. Executors report the task status; the scheduler starts the next stage.
7. When the last stage is done, the client learns where the final partitions are.
8. The client fetches the result directly from the executors.

In detail: [steps 1 and 2](#steps-1-and-2-client-and-logical-plan) ·
[step 3](#step-3-planning-in-the-scheduler) ·
[steps 4 to 6](#steps-4-to-6-tasks-execution-shuffle) ·
[steps 7 and 8](#steps-7-and-8-result)

### Query flow in detail

Names are the functions, types and messages in this repository (`src/`), in Ballista 55.0.0 and
in DataFusion 55.2.0. Step numbers match the overview.

#### Steps 1 and 2: client and logical plan

The client connects with our session settings, our table function builds the table provider,
and Ballista sends the logical plan with our provider serialized by our logical codec.

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client process<br/>dist_ops / bench_client
    participant S as Scheduler process<br/>ballista_node scheduler

    Note over C: 1a. runner::connect_from_env<br/>bio_session_state(<br/>bio_ballista_config())<br/>SessionContext::remote_with_state
    Note over C: 1b. ctx.sql("SELECT ... FROM<br/>dist_merge(...)")
    Note over C: 1c. DistTableFunction::call<br/>→ DistBioProvider::build<br/>(own bio session, registers<br/>the input files)
    Note over C: 2a. BallistaQueryPlanner<br/>→ DistributedQueryExec::execute
    Note over C: 2b. LogicalPlanNode with<br/>BioDistLogicalCodec::<br/>try_encode_table_provider<br/>(DistQuery::encode)
    C->>S: 2c. LOGICAL PLAN SERIALIZED:<br/>gRPC execute_query_push<br/>(ExecuteQueryParams)
```

#### Step 3: planning in the scheduler

The scheduler rebuilds our table provider from the plan; our provider's `scan` builds the
nodes over P equal row ranges of the probe input, and DataFusion and Ballista cut the physical
plan into stages.

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant S as Scheduler process<br/>ballista_node scheduler

    Note over S: 3a. SchedulerServer::parse_plan<br/>BioDistLogicalCodec::<br/>try_decode_table_provider
    Note over S: 3b. DistQuery::decode<br/>→ DistBioProvider::build<br/>(session from bio_session_state)
    Note over S: 3c. TaskManager::submit_plan<br/>→ AdaptiveExecutionGraph::try_new
    Note over S: 3d. AdaptivePlanner::try_new<br/>→ create_physical_plan<br/>→ DistBioProvider::scan
    Note over S: 3e. plan_operation (kernels) over<br/>row_range_scan (P equal parts)<br/>→ IndexedProbeExec (overlap: kernel<br/>template from the vendored provider)<br/>or two_phase_merge; mode A:<br/>ResultSinkExec on top
    Note over S: 3f. EnsureRequirements: no hash<br/>repartition (no node requires one)
    Note over S: 3g. DistributedExchangeRule<br/>→ stages ending in ShuffleWriterExec
```

#### Steps 4 to 6: tasks, execution, shuffle

For every runnable stage, one task per input partition: the scheduler encodes the plan of every
task with our physical codec, the executor decodes the interval operators with the same codec,
runs the stage and reads the inputs of earlier stages from the executors that wrote them.

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant S as Scheduler
    participant E as Executor
    participant O as Other executor<br/>(ran an earlier stage)

    Note over S: 4a. TaskManager::launch_multi_task<br/>→ prepare_multi_task_definition<br/>→ restrict_plan_to_partitions
    Note over S: 4b. PhysicalPlanNode::<br/>try_from_physical_plan<br/>BioRangesPhysicalCodec::try_encode<br/>→ IntervalJoinPhysicalCodec::try_encode
    S->>E: 4c. gRPC launch_multi_task<br/>(LaunchMultiTaskParams), one<br/>MultiTaskDefinition per task:<br/>PHYSICAL PLAN encoded per task<br/>(paths, schemas, row ranges:<br/>a few KB, no data)
    Note over E: 5a. ExecutorServer::launch_multi_task<br/>→ get_task_definition_vec
    Note over E: 5b. BioRangesPhysicalCodec::try_decode<br/>→ IndexedProbeExec / PartialMergeExec /<br/>FinalMergeExec / ResultSinkExec /<br/>row-range scan<br/>IntervalJoinPhysicalCodec::try_decode<br/>→ overlap kernel template
    Note over E: 5c. Executor::execute_query_stage<br/>IndexedProbeExec: registry → mode shared:<br/>build_or_wait (one task builds<br/>BIO_INDEX_DIR/query/kind/index.arrow,<br/>the others mmap it); mode local:<br/>the first task of the process builds it
    E->>O: 5d. SHUFFLE DATA (merge phase 2):<br/>shuffle reader<br/>fetch_partition_remote<br/>→ Arrow Flight do_action<br/>IO_BLOCK_TRANSPORT
    O-->>E: partitions of the earlier stage<br/>(BallistaFlightService)
    Note over E: 5e. own partitions:<br/>fetch_partition_local<br/>(read from the work directory)
    Note over E: 5f. ShuffleWriterExec writes<br/>this stage's partitions<br/>(uncompressed) to the<br/>work directory
    E-->>S: 6. gRPC update_task_status<br/>(UpdateTaskStatusParams)
```

#### Steps 7 and 8: result

When the last stage is done, the client reads the final partitions straight from the executors.

```mermaid
%%{init: {"sequence": {"mirrorActors": false}}}%%
sequenceDiagram
    participant C as Client process
    participant S as Scheduler process
    participant E as Executor processes

    S-->>C: 7. job status stream<br/>(GetJobStatusResult):<br/>successful, final<br/>partition locations
    C->>E: 8a. RESULT: fetch_partition<br/>→ Arrow Flight do_get<br/>for every final partition
    E-->>C: 8b. RecordBatch stream
    Note over C: 8c. bench_client checksums it<br/>(mode A: sums one row per task),<br/>dist_ops prints it
    Note over C: 8d. remove_issued_index_dirs:<br/>the query's index directory
```

In standalone mode (no `BALLISTA_SCHEDULER_URL`) the same steps run inside the client process:
`SessionContext::standalone_with_state` starts a scheduler and an executor in-process, and the
executor pulls its tasks instead of receiving them (see the limitations in TECHNICAL.md).

## Components

What is ours, what comes from Ballista and DataFusion, and what comes from the vendored algorithm
crate: first an overview, then the parts in detail.

```mermaid
flowchart TB
    OURS["ballista_genomics<br/>this repository (src/)"]
    BALLISTA["Apache Ballista 55.0.0<br/>client, scheduler, executor"]
    KERNELS["genomics-interval-kernels<br/>pinned commit (shared with sail-genomics)"]
    BIO["datafusion-bio-function-ranges<br/>v0.25.0 (vendored there, patched)"]
    DF["Apache DataFusion 55.2.0"]

    OURS -->|"binaries built on its parts,<br/>our codecs in its session"| BALLISTA
    OURS -->|"plans and runs the operations<br/>with its nodes and planning"| KERNELS
    KERNELS -->|"its nodes run<br/>the algorithms"| BIO
    OURS -.->|"our codecs implement<br/>its codec interfaces"| DF
    BALLISTA -->|"plans and runs on"| DF
    BIO -->|"operators built on"| DF
```

In words:

- **ballista_genomics** (this repository): the binaries, the table functions `dist_*`, our table
  provider, the probe input split into row ranges, the result stream, and our codecs.
- **genomics-interval-kernels** (a git dependency at a pinned commit): the execution nodes
  (`IndexedProbeExec`, `PartialMergeExec`, `FinalMergeExec`, `ResultSinkExec`), the index, its
  file and lock, the planning of an operation and the checksum - the code sail-genomics runs too.
- **Apache Ballista**: the client, the scheduler and the executor; it cuts the plan into stages
  and moves tasks and shuffle data between processes.
- **datafusion-bio-function-ranges** and **coitrees** (vendored in genomics-interval-kernels):
  the interval algorithms (interval join, merge, subtract, nearest, coverage) and the COITree;
  visibility patches make public the items the nodes need, four marked logic patches let an index
  be prebuilt and borrowed from a mapped file ([`vendor/PATCH.md`](https://github.com/mkowalewski1282/genomics-interval-kernels/blob/main/vendor/PATCH.md)).
- **Apache DataFusion**: plans and runs the query in every process; our codecs implement its
  codec interfaces (datafusion-proto).

In detail: [building and planning the query](#building-and-planning-the-query) ·
[codecs and serialization](#codecs-and-serialization) ·
[Ballista scheduler and executor](#ballista-scheduler-and-executor)

### Components in detail

#### Building and planning the query

Our binaries and session settings, our table function and provider, the shared planning and
nodes of genomics-interval-kernels, and the vendored providers and operators they delegate to.

```mermaid
flowchart TB
    subgraph OURS ["ballista_genomics (src/)"]
        direction TB
        BINS["binaries: ballista_node,<br/>bench_client, dist_ops<br/>runner::connect_from_env"]
        CLUSTER["cluster::bio_ballista_config<br/>cluster::bio_session_state"]
        UDTF["DistTableFunction<br/>dist_overlap / dist_merge /<br/>dist_subtract / dist_nearest /<br/>dist_coverage"]
        PROV["DistBioProvider + DistQuery<br/>scan: RowRangeProbe (P parts)<br/>+ sink of the result mode"]
    end

    subgraph KERN ["genomics-interval-kernels (pinned commit)"]
        direction TB
        PLAN["plan_operation, vendored_provider<br/>(overlap template, two_phase_merge)"]
        NODES["IndexedProbeExec (index_lock,<br/>index_file, index_registry,<br/>streaming_subtract)<br/>PartialMergeExec, FinalMergeExec<br/>ResultSinkExec"]
    end

    subgraph BALLISTA ["Ballista 55.0.0"]
        BCLIENT["client: SessionContextExt::<br/>remote_with_state /<br/>standalone_with_state"]
    end

    subgraph BIOV ["datafusion-bio-function-ranges<br/>v0.25.0 (vendored in genomics-interval-kernels, patched)"]
        direction TB
        BSESS["BioSessionExt::new_with_bio<br/>IntervalJoinPhysicalOptimizationRule"]
        BPROV["OverlapProvider, MergeProvider,<br/>SubtractProvider, NearestProvider,<br/>CountOverlapsProvider"]
        BNODES["IntervalJoinExec<br/>(L2: prebuilt build side)<br/>MergeExec, NearestExec,<br/>CountOverlapsExec<br/>(patch 2: pub struct and fields)"]
    end

    subgraph DFG ["DataFusion 55.2.0"]
        DFCORE["SessionContext, TableProvider,<br/>ExecutionPlan, DataSourceExec<br/>(Parquet / CSV)"]
    end

    BINS --> CLUSTER
    BINS --> BCLIENT
    CLUSTER --> BSESS
    UDTF --> PROV
    PROV -->|"probe input, index options"| PLAN
    PLAN -->|"schema, overlap template"| BPROV
    PLAN --> NODES
    NODES -->|"runs the kernels of"| BNODES
    BSESS --> BPROV
    BPROV --> BNODES
    BPROV --> DFCORE
```

#### Codecs and serialization

Our three codecs, what each one delegates to, and the vendored items they rebuild on the other
side (the items the visibility patches make public). A task plan carries no data: the index is
built by the executors (TECHNICAL.md, "Index once").

```mermaid
flowchart TB
    subgraph OURS ["ballista_genomics (src/)"]
        direction TB
        CLUSTER["cluster::bio_ballista_config"]
        LCODEC["BioDistLogicalCodec<br/>(rebuilds DistBioProvider)"]
        PCODEC["BioRangesPhysicalCodec<br/>(IndexedProbeExec, PartialMergeExec,<br/>FinalMergeExec, ResultSinkExec,<br/>row-range scan)"]
        IJCODEC["IntervalJoinPhysicalCodec<br/>(IntervalJoinExec: overlap<br/>kernel template)"]
        CIO["codec_io: binary encoding,<br/>schema as protobuf"]
    end

    subgraph BALLISTA ["Ballista 55.0.0"]
        BCODEC["BallistaLogicalExtensionCodec,<br/>BallistaPhysicalExtensionCodec"]
    end

    subgraph DFG ["DataFusion 55.2.0"]
        direction TB
        DFPROTO["datafusion-proto:<br/>LogicalExtensionCodec,<br/>PhysicalExtensionCodec,<br/>serialize_physical_expr /<br/>parse_physical_expr"]
    end

    subgraph BIOV ["datafusion-bio-function-ranges<br/>v0.25.0 (vendored in genomics-interval-kernels, patched)"]
        direction TB
        BNODES["IntervalJoinExec"]
        BIDX["patch 1: pub mod intervals<br/>→ ColIntervals, parse_intervals"]
    end

    CLUSTER -->|"registers in SessionConfig"| LCODEC
    CLUSTER -->|"registers in SessionConfig"| PCODEC
    LCODEC -->|"delegates other nodes"| BCODEC
    PCODEC -->|"delegates other nodes"| IJCODEC
    IJCODEC -->|"delegates other nodes"| BCODEC
    IJCODEC -->|"IntervalJoinExec::try_new"| BNODES
    IJCODEC -->|"parse_intervals"| BIDX
    IJCODEC --> DFPROTO
    PCODEC --> CIO
    LCODEC -.->|"implements"| DFPROTO
    PCODEC -.->|"implements"| DFPROTO
```

#### Ballista scheduler and executor

The Ballista parts the plans travel through, with the messages between them.

```mermaid
flowchart TB
    subgraph BALLISTA ["Ballista 55.0.0"]
        direction TB
        BCLIENT["client: BallistaQueryPlanner,<br/>DistributedQueryExec"]
        BSCHED["scheduler: SchedulerServer,<br/>AdaptivePlanner,<br/>TaskManager::launch_multi_task,<br/>restrict_plan_to_partitions"]
        BEXEC["executor: ExecutorServer,<br/>Executor::execute_query_stage,<br/>BallistaFlightService"]
        BSHUF["ShuffleWriterExec,<br/>ShuffleReaderExec,<br/>RangeShuffleReaderExec"]
    end

    subgraph DFG ["DataFusion 55.2.0"]
        DFOPT["EnsureRequirements:<br/>SortPreservingMergeExec<br/>(merge, sorted results)"]
    end

    BCLIENT -->|"ExecuteQueryParams<br/>(logical plan)"| BSCHED
    BSCHED -->|"LaunchMultiTaskParams<br/>(physical plans)"| BEXEC
    BSCHED --> DFOPT
    BEXEC --> BSHUF
```

## Distribution strategy per operation

From `EXPLAIN ANALYZE` on a cluster of separate processes with two executors of one slot each
(`BIO_TARGET_PARTITIONS=2`, `BIO_INDEX_MODE=shared`, `bench_client --result-mode checksum
--explain-analyze`, the commands of TECHNICAL.md section 11), on the databio-8p pair 2-7: the
first table is `exons` (438 694 intervals), the second `ex-anno` (1 194 285 intervals); merge runs
on `ex-anno` alone. databio-8p is the interval dataset of the polars-bio benchmark
(polars-bio-bench), Parquet files in 8 parts per dataset;
[genomics-engines-bench](https://github.com/mkowalewski1282/genomics-engines-bench) downloads it
with its `bench/data/download.py`. The operator names are as they appear in the plans.

| Operation | Physical node | How the work is split | Stages observed (tasks) | Crosses processes |
|---|---|---|---|---|
| overlap | `IndexedProbeExec: op=overlap, indexed=df1` | The smaller input (`exons`, by the row counts in the Parquet footers) is indexed once (`index_builds=1, index_loads=1`, `index_rows` = 438.7 K); each task streams its equal part of `ex-anno` (`rows_per_partition=[597144, 597141]`) through the vendored `IntervalJoinExec` against the shared index. `BIO_OVERLAP_INDEX_SIDE=right` always indexes df2, as polars-bio. | 1 (2) | the index file (mapped), one result row per task |
| nearest | `IndexedProbeExec: op=nearest` | `ex-anno` indexed once (`index_rows` = 1.19 M); each task streams its part of `exons` (`[219347, 219347]`) through `NearestExec`. | 1 (2) | the index file, one result row per task |
| coverage | `IndexedProbeExec: op=coverage` | `ex-anno` indexed once as merged COITrees (`index_rows` = 308.6 K); each task streams its part of `exons` through `CountOverlapsExec`. | 1 (2) | the index file, one result row per task |
| subtract | `IndexedProbeExec: op=subtract` | `ex-anno` indexed once (the union of its intervals since kernels c50977d, `index_rows` = union intervals); each task streams its part of `exons` and cuts every row by the intervals it overlaps (`streaming_subtract.rs`). | 1 (2) | the index file, one result row per task |
| merge | `PartialMergeExec`, `FinalMergeExec` | Each task merges its equal part of `ex-anno` (`[597144, 597141]`, 468.0 K partial intervals in all); one task reads them sorted (`SortPreservingMergeExec` ← `RangeShuffleReaderExec`) and glues the seams (308.9 K intervals). | 2: partial merge (2); final merge (1) | the partial results (shuffle), one result row |

In result mode A every task ends in `ResultSinkExec` (`{rows, checksum}`), so the last stage
writes one row per task; in mode `full` it writes the result rows. Every stage ends in a
`ShuffleWriterExec` (uncompressed); the client reads the partitions of the last stage from the
executors over Arrow Flight. `bench_client` queries have no `ORDER BY`; `dist_ops` sorts its
result, which adds one single-partition stage (`SortPreservingMergeExec` ←
`RangeShuffleReaderExec`) to nearest, coverage and subtract. TECHNICAL.md describes each
operation, the index built once, the plans and the reasons behind these strategies.

## Versions

| Component | Version |
|---|---|
| Apache Ballista (`ballista`, `ballista-core`, `ballista-scheduler`, `ballista-executor`) | 55.0.0 |
| Apache DataFusion (`datafusion`, `datafusion-proto`) | 55.2.0 (`datafusion = "=55.2.0"`) |
| `genomics-interval-kernels` | git, `rev` pinned in `Cargo.toml` (reported by `bench_client --version-info` as `kernels_source`) |
| `datafusion-bio-function-ranges` | v0.25.0, vendored in genomics-interval-kernels with visibility patches and logic patches ([LOGIC PATCHES](https://github.com/mkowalewski1282/genomics-interval-kernels/blob/main/vendor/PATCH.md#logic-patches-not-visibility-only)) |
| `coitrees` | 0.4.0, vendored in genomics-interval-kernels with a logic patch (L1 in [vendor/PATCH.md](https://github.com/mkowalewski1282/genomics-interval-kernels/blob/main/vendor/PATCH.md#logic-patches-not-visibility-only)) |
| Rust | 1.95.0 (`rust-toolchain.toml`) |

polars-bio 0.37 is built from `datafusion-bio-function-ranges` v0.24.0 on DataFusion 53; this
crate uses v0.25.0 because Ballista 55 needs DataFusion 55. The interval algorithms are the same
in both versions: v0.25.0 ports the crate to the DataFusion 55 API (and makes the hash of the
equality keys in `IntervalJoinExec` use DataFusion's deterministic default hasher). Results are
therefore identical; small performance differences between the two DataFusion versions remain
possible. The difference disappears once polars-bio moves to DataFusion 55 (expected with
polars-bio 0.38).

## Building

Linux x86_64. Requirements: a C toolchain for linking (`build-essential` on Debian/Ubuntu) and
[rustup](https://rustup.rs) (the toolchain pinned in `rust-toolchain.toml` is installed on first
use). `protoc` is not needed: the Ballista crates ship their generated protobuf code, and no build
script in the dependency tree runs `protoc` with the features used here.

In the repository root:

```bash
cargo build --release --bins --locked   # binaries for examples and measurements
cargo build --bins --locked             # debug binaries, used by the tests
```

Every binary links the Ballista scheduler, the executor and all of DataFusion. On a machine with
little memory build with `CARGO_BUILD_JOBS=1`, so that only one crate is compiled and only one
binary linked at a time (the `dev` profile has no debug info for the same reason). With one job a
cold release build takes on the order of an hour on a 6-core laptop.

## Example

`data/` holds two small interval tables: `intervals_a.csv`/`intervals_b.csv` (one file each) and
the same rows split into two files per table in `parts_a/` and `parts_b/`, so that a scan has two
partitions. All commands run in the repository root: the plans carry the input paths, relative to
the working directory.

Standalone mode (scheduler and executor in the client process):

```bash
./target/release/dist_ops merge
```

A cluster of separate processes on one machine (`ballista_node` binds to 127.0.0.1 and announces
itself as `localhost`), each command in its own terminal. The scheduler has to listen before the
executors start: an executor connects to it once, at start-up.

```bash
./target/release/ballista_node scheduler --port 50050

mkdir -p /tmp/ballista-ex1 /tmp/ballista-ex2
./target/release/ballista_node executor --scheduler-port 50050 --port 50051 --grpc-port 50052 \
    --work-dir /tmp/ballista-ex1 --concurrent-tasks 1
./target/release/ballista_node executor --scheduler-port 50050 --port 50061 --grpc-port 50062 \
    --work-dir /tmp/ballista-ex2 --concurrent-tasks 1

BALLISTA_SCHEDULER_URL=df://localhost:50050 DIST_OUTPUT_DIR=output/cluster \
    ./target/release/dist_ops merge
```

Output of the client (abridged: the title banner, the separator line and the lines naming the
written result and plan files are left out):

```text
Connecting to external Ballista scheduler: df://localhost:50050
Ballista cluster ready.

Time: 0.0627s
+-------+-------+-----+-------------+
| chrom | start | end | n_intervals |
+-------+-------+-----+-------------+
| chr1  | 100   | 300 | 2           |
| chr1  | 400   | 500 | 1           |
| chr2  | 50    | 150 | 1           |
| chr2  | 200   | 350 | 1           |
+-------+-------+-----+-------------+
```

`gene_A1` = [100, 200) and `gene_A2` = [150, 300) are in different files of `parts_a/`; the merged
[100, 300) appears because the second phase glues the merged parts of the two files
(`FinalMergeExec`, TECHNICAL.md section 6.2).
`output/cluster/dist_merge_explain.txt` holds the distributed plan with its stages
(`=========SuccessfulStage[stage_id=N, partitions=M]=========`) and operator metrics. The other
operations: `dist_ops overlap|nearest|coverage|subtract`.

`bench_client` runs one operation on any Parquet or CSV data (a file or a directory of files),
for example on the same cluster:

```bash
BALLISTA_SCHEDULER_URL=df://localhost:50050 ./target/release/bench_client \
    --op overlap --left data/parts_a --right data/parts_b --cols chrom,start,end
# {"rows": 8, "checksum": "0x152ca891baf082f9", "t_total_s": ..., ...}
```

Without `--cols` it expects the databio-8p column names (`contig,pos_start,pos_end`).
`--explain-analyze FILE` writes the plan instead of measuring; `--version-info` prints the
versions and the Ballista settings of the cluster configuration; `--result-mode` chooses how the
result reaches the client:

| `--result-mode` | the result | `rows` / `checksum` in the report |
|---|---|---|
| `full` (default) | every row to the client (Ballista's shuffle files and `do_get`), held in memory | of the received rows |
| `count`, `checksum` | result mode A: every task reduces its result to one row `{rows, checksum}` | sums of the tasks' rows; `checksum` `null` in `count` |
| `stream-count`, `stream-checksum` | mode stream: every task sends its rows over Flight to a receiver while they are computed | of the received rows, checked against the tasks' rows; `checksum` `null` in `stream-count` |
| `parquet` | mode parquet: every task writes its rows to its own file `part-<task>-<partition>.parquet` in `--parquet-dir` (an existing, empty directory) | sum of the tasks' rows; `checksum` `null`; `extra.sync_s` - the time of `sync` after the clock |

In mode stream the receiver is built into `bench_client`, unless `--stream-to grpc://HOST:PORT
--stream-token HEX` names an external one (both or neither): then `rows` is the tasks' sum,
`checksum` is `null`, and `extra.t_submit_unix` / `extra.t_done_unix` let the receiver time the
delivery itself ([TECHNICAL.md](TECHNICAL.md#result-delivery-mode-stream)). Environment variables, read by the client and by
`ballista_node` (the `BIO_INDEX_*` and `BIO_OVERLAP_INDEX_SIDE` options by the client only: they
travel with the query):

| Variable | Meaning |
|---|---|
| `BALLISTA_SCHEDULER_URL` | scheduler address (`df://host:port`); unset or empty: standalone mode |
| `BIO_TARGET_PARTITIONS` | `target_partitions` of every session, an integer ≥ 2 (default 4); must be the same in all processes |
| `BALLISTA_GRPC_MAX_MESSAGE_BYTES` | gRPC message limit of the client, scheduler and executors, 16 MiB to 4 GiB − 1 (default 512 MiB); must be the same in all processes |
| `BIO_INDEX_MODE` | `shared` (default): one task of a query builds the index into a file, every executor maps it; `local`: every executor process builds its own |
| `BIO_OVERLAP_INDEX_SIDE` | `smaller` (default): overlap indexes the input with fewer rows; `right`: always df2, as polars-bio |
| `BIO_INDEX_DIR` | index files of mode `shared`, a directory every cluster process sees (default `.bio_index` in the client's working directory); the client removes a query's subdirectory when the query ends |
| `DIST_OUTPUT_DIR` | where `dist_ops` writes its result and plan (default `output/`) |
| `RUST_LOG` | log filter (`ballista_node` logs at `info` by default; `bench_client` logs only when it is set) |

## Tests

The tests are Python (pytest): they run the debug binaries and compare their results with
polars-bio 0.37, and they check the shape of the distributed plans. Requirements: the debug
binaries (`cargo build --bins --locked`) and [uv](https://docs.astral.sh/uv/) 0.12.x (CI uses
0.12.22; `pyproject.toml` requires `>=0.12.22,<0.13`); uv installs Python 3.12.

```bash
cargo test --lib --locked
uv sync --locked
uv run pytest -m "not real_data"
```

| Test file | Checks |
|---|---|
| `test_ballista_overlap.py`, `test_ballista_distributed_ops.py` | the `ballista_genomics` and `dist_ops` binaries (standalone mode) against polars-bio, all five operations |
| `test_ballista_distribution_evidence.py` | the plan shape of every operation (one stage over equal parts with the index built once, two-phase merge, no shuffle of the input), the index built once per query (`shared`) or per executor (`local`), that the Ballista settings of the cluster configuration match TECHNICAL.md, and that the copy audit there lists every execution node |
| `test_index_once.py` | all five operations on `IndexedProbeExec` and the two-phase merge against polars-bio, both index modes and overlap sides, P = 2, 3, 4, empty indexed sides, two queries on one cluster |
| `test_row_range_split.py`, `test_result_modes.py` | the equal row-range split of the inputs, and result mode A (`{rows, checksum}`) and mode stream (both receivers, a failing and an unreachable receiver) against mode `full` |
| `test_ballista_multiprocess.py` | a scheduler and two executors as separate processes: results, work on both executors, an executor without codecs (`--no-codecs`) cannot decode the plan |
| `test_ballista_parquet.py` | `bench_client` on a generated dataset in the databio-8p layout (directories of Parquet files, edge cases), standalone and on a cluster |
| `test_merge_correctness.py`, `test_nearest_correctness.py`, `test_coverage_subtract_correctness.py` | the `*_local` binaries (one process, plain DataFusion) against polars-bio |
| `test_oracle_sanity.py`, `test_generic_oracle.py` | the polars-bio oracles themselves |
| `test_no_workshop_refs.py` | every text file of the repository is in English |

All of them use the data in `data/` or a dataset generated by the tests. The `real_data` marker
(deselected above, as in CI) is reserved for tests on the full databio-8p datasets.

## License

Apache License 2.0 ([LICENSE](LICENSE)).
The vendored crates live in [genomics-interval-kernels](https://github.com/mkowalewski1282/genomics-interval-kernels):
`datafusion-bio-function-ranges` is a copy of `datafusion/bio-function-ranges` from
[biodatageeks/datafusion-bio-functions](https://github.com/biodatageeks/datafusion-bio-functions)
(tag v0.25.0) by the BiodataGeeks Team, also Apache-2.0, with local visibility and logic
patches; `coitrees` 0.4.0 is by Daniel C. Jones, MIT, with a logic patch. The origin, licence and
every patch are described in its [vendor/PATCH.md](https://github.com/mkowalewski1282/genomics-interval-kernels/blob/main/vendor/PATCH.md); the logic patches (not
visibility-only) are listed first, under "LOGIC PATCHES".
