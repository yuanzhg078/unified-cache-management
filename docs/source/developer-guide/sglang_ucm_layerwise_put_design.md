# SGLang UCM Direct Linker 逐层 PUT 设计

## 1. 目标与首版范围

`UcmLayerWiseLinker(UcmDirectLinker)` 在 DSA prefill 产出一层的 KV 和 Indexer 后提交该层的 PUT，使 IO 与后续层前向重叠。逐层保存和普通 PUT 共享 UCM 的页 key、pool bundle、Store shard 布局和逐层 GET。通过已有 `dynamic` 后端选择子类。单节点 Fake ASU 的 DSA 共享页布局见 [DSA Cache Layer Split 设计](../../../sglang_ucm_dsa_cache_layer_split_design.md)。

UCM 的逐层 PUT 接入适配 SGLang v0.5.20 和 v0.5.21。缓存工厂选用 `UcmLayerWiseLinker` 后直接绑定 saver。CUDA DSA 的 eager、Breakable 和 `tc_piecewise` prefill 是已有适配场景，包括 chunked prefill。挂载依赖设备池的 `set_mla_kv_buffer()` 和 allocator 的 `_release_page_ids()`，逐层提交由前向实际调用 setter 触发。SGLang 根据模型、并行配置和本轮形状选择执行路径。`examples/sglang_asu_mix.sh` 使用 TP=8、CP=8 的 `interleave` eager prefill。

同时选择 `UcmLayerWiseLinker` 和 Full Prefill CUDA Graph 时，启动参数校验直接报错。校验读取 SGLang 合并后的 `prefill.backend`。

`save_index` 是 Linker 实例内的保存计划编号。Scheduler 在解析输入后创建保存计划并填写 `batch.save_index`。TP worker 读取编号并设置 saver 的 `consumer_index`。每个 Linker 持有一个 `LayerwiseSaver` 和一张按编号索引的 `save_plans` 表。eager、Breakable 和 `tc_piecewise` 都通过 KV setter 调用 `save_layer(layer_id)`。后台任务用入队时记录的编号定位计划。

## 2. 类与接口

空心三角指向父类，实线箭头表示成员引用，虚线箭头表示类型依赖。连线端点的 `1` 表示另一端的一个实例恰好关联此端的一个实例，`0..*` 表示可以关联零个或多个实例。

```mermaid
classDiagram
    direction TB
    class UnifiedRadixCache {
        +linker
        +init_cache_linker(cache_linker)
        +check_hicache_events()
    }
    class UnifiedCacheLinkerWrapper {
        +cache
        +cache_linker
        +offload_nodes(node_ids)
        +take_completed_offloads(finish_count)
        +commit_completed_offloads(successes)
    }
    class UnifiedCacheLinker {
        <<abstract>>
        +lookup(rid, transfers)*
        +load(rid, transfers)*
        +start_layer_wise_loading()*
        +offload(transfers)*
    }
    class UcmDirectLinker {
        +adapter
        +pool_group
        +layer_done_counter
        -_load_queue
        -_load_thread
        -_offload_queue
        -_offload_thread
        -_offload_results
        +lookup(rid, transfers)
        +load(rid, transfers)
        +offload(transfers, session_id=None)
    }
    class UcmLayerWiseLinker {
        +layerwise_save_enabled = True
        +saver
        +save_plans
        +put_wait_queue
        +put_wait_thread
        +begin_layerwise_save(transfers)
        +finish_forward(save_index, success)
        +get_layerwise_receipts(page_keys)
        +offload(transfers)
    }
    class LayerwiseSaver {
        +producer_index
        +consumer_index
        +save_layer(layer_id)
    }
    class SavePlan {
        +page_keys
        +source_slots
        +layer_progress
        +in_flight_tasks
        +completion
    }
    class DevicePoolGroup
    class PoolTransfer
    class UcmDirectStoreAdapter {
        -_stores
        +lookup(transfers, page_keys, resume_from_pages=0)
        +prepare_load(transfers)
        +submit_offload(transfers, prerequisite_handle=0)
        +prepare_offload(transfers)
        +submit_prepared_offload_layer(prepared, logical_layer, prerequisite_handle=0)
        +check(task)
        +wait(tasks)
    }
    class UcmKVStoreBaseV1 {
        <<abstract>>
        +lookup_on_prefix(block_ids)
        +load_data(...)
        +dump_data(...)
        +wait(task)
    }

    UnifiedRadixCache "1" --> "0..1" UnifiedCacheLinkerWrapper : linker
    UnifiedCacheLinkerWrapper --> UnifiedRadixCache : cache
    UnifiedCacheLinkerWrapper --> UnifiedCacheLinker : cache_linker
    UnifiedCacheLinker <|-- UcmDirectLinker
    UcmDirectLinker <|-- UcmLayerWiseLinker
    UcmDirectLinker --> DevicePoolGroup : pool_group
    UcmDirectLinker ..> PoolTransfer : use
    UcmDirectLinker --> UcmDirectStoreAdapter : adapter
    UcmDirectStoreAdapter "1" --> "0..*" UcmKVStoreBaseV1 : _stores
    UcmLayerWiseLinker "1" --> "1" LayerwiseSaver : saver
    UcmLayerWiseLinker "1" --> "0..*" SavePlan : save_plans
```

Wrapper 的 `cache_linker` 按 `UnifiedCacheLinker` 接口调用。动态配置选择 `UcmDirectLinker` 或设计中的 `UcmLayerWiseLinker` 实例。逐层子类复用父类的 adapter、设备池、GET counter 和卸载队列。`LayerwiseSaver` 向 Linker 的 `_offload_queue` 入队，`put_wait_queue` 由逐层子类持有。图中 `prepare_offload()` 和 `submit_prepared_offload_layer()` 是拟新增的 adapter 接口。

| 位置 | 职责 |
| --- | --- |
| `UcmDirectLinker` | 提供 pool 解析、`_page_transfers()`、Store 初始化、lookup、GET 和普通 PUT。普通 PUT 的轮询、回收与 FIFO 结果发布沿用现有 offload worker |
| `UcmLayerWiseLinker` | 声明 `layerwise_save_enabled = True`。`begin_layerwise_save()` 按编号登记计划并返回 `save_index`，`finish_forward(save_index, success)` 封存本批前向结果。`get_layerwise_receipts(page_keys)` 用节点页 key 找到对应的批次回执 |
| `LayerwiseSaver` | 维护分配编号所用的 `producer_index` 和本轮前向所用的 `consumer_index`。`save_layer(layer_id)` 取当前编号，记录 ready event 并入队 |
| `save_plans[save_index]` | 保存页 key、源 slots 与 lease、预期层、已入队层、准备好的描述符、在途 task 和 `completion: Future[bool]` |
| `UcmDirectStoreAdapter` | 在 `submit_offload()` 旁增加 `prepare_offload()` 和 `submit_prepared_offload_layer(prepared, logical_layer, prerequisite_handle=0)`，复用现有 transfer 准备、`shards_by_layer` 和 Store I/O |
| SGLang 接入 patch | 在现有 Wrapper 上接入完整页规划、源页保护和批次回执消费。树侧节点的 pending 状态和解锁继续走 `offload_nodes()` / `commit_completed_offloads()` |

### 2.1 当前 `UcmDirectLinker` 持有的对象

每个 Linker 实例持有下表中的成员。Store 实例由 `adapter` 管理，普通 PUT 的 `in_flight` 是 `_offload_worker()` 内部的局部队列。 [实例初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L110) · [普通 PUT worker](../../../ucm/integration/sglang/ucm_direct_linker.py#L976)

| 实例成员 | 当前内容与用途 |
| --- | --- |
| `adapter` | `UcmDirectStoreAdapter`，管理各 pool bundle 对应的 Store，提供查询、GET、PUT 和任务等待 |
| `_kv_allocator`、`_kv_cache` | 对 SGLang 设备页 allocator 和设备 KV cache 的引用，用于解析设备池及其布局 |
| `pool_group`、`pools`、`page_size`、`num_layers` | SGLang 的设备池组、pool 名到设备池条目的映射、页大小和逻辑层数 |
| `_bundles`、`_layer_pointer_layouts` | Store 分组和片段布局，以及每个 pool 每层的显存基址、步长和片段定义，供生成传输地址 |
| `forward_stream` | 可选的前向 stream 引用，Linker 在其上记录传输依赖的前向完成事件 |
| `_pending_loads` | Scheduler 侧按请求 `rid` 暂存的 GET，等 `start_layer_wise_loading()` 将整批转入加载队列 |
| `_load_queue` | GET 工作队列。`start_layer_wise_loading()` 放入批次编号、请求映射及事件，`prefetch()` 也可放入预取任务。`_load_thread` 取任务 |
| `layer_done_counter` | `LayerWiseLoadCounter`，记录本地 GET 批次的逐层完成进度，供前向等待本层数据 |
| `_completed_loads`、`_load_results`、`_requires_load_finish` | GET 批次结果。旧接口从 `_completed_loads` 取已处理的 `rid` 列表；有显式 finish 接口时，按加载编号从 `_load_results` 取 `Future[bool]`。兼容性标志用于选择路径 |
| `_offload_queue` | PUT 工作队列。当前 `offload()` 放入一次节点卸载在本 rank 的 transfers 和 ready events，`_offload_thread` 取任务 |
| `_offload_results` | 树侧 PUT 结果队列。卸载线程按节点接纳顺序写入布尔结果，供 Wrapper 消费 |
| `_load_thread`、`_offload_thread` | 两个 Python 后台线程。前者执行 GET，后者提交、轮询并回收普通 PUT |
| `_lookup_progress` | 按请求记录上次前缀查询的页 key、transfer 标识和命中页数，支持后续续查 |
| `_tp_rank`、`_tp_size`、`_dp_rank`、`_attn_dp_rank`、`_lookup_owner`、`_dump_ranks` | 当前 rank 信息，以及共享 Cache 场景中的查询与写入分工 |
| `_closed`、`_gc_frozen` | Linker 关闭状态和一次性 GC 冻结标志 |

### 2.2 逐层 PUT 的线程与队列

当前 `UcmDirectLinker` 每个实例启动两个 Python 后台线程。load worker 处理 GET，offload worker 提交普通 PUT，用 `check()` 轮询并用 `wait()` 回收句柄。

逐层子类保留 GET 和 offload 线程，并启动 `put_wait_thread`，共三个 Python 后台线程。普通 PUT、逐层保存和树侧 ACK 共用 `_offload_queue`，由同一个 offload worker 取任务。节点结果由 `_offload_results` 发布。子类在启动相关线程前初始化 saver、`save_plans` 和 `put_wait_queue`。offload worker 将已提交的逐层 task 放入 `put_wait_queue`，由 `put_wait_thread` 取出并调用 `wait()`。

## 3. 前向计划与逐层提交

三种执行路径调用 `set_mla_kv_buffer()` 的方式都来自 SGLang v0.5.20 和 v0.5.21 的原生实现。SGLang 决定本轮走 eager 还是 Graph，并负责在相应路径上调用 DSA backend 和 setter。

| 执行模式 | SGLang 原生进入 KV setter 的路径 |
| --- | --- |
| CUDA DSA eager prefill | Python 前向直接调用 DSA backend，再调用 `set_mla_kv_buffer()`。`examples/sglang_asu_mix.sh` 的 `CP=8 + interleave` 使用这条路径 |
| CUDA DSA Breakable Graph prefill | 真实回放执行 SGLang 原生的 attention eager break，Python 函数体调用 DSA backend 和 `set_mla_kv_buffer()` |
| CUDA DSA `tc_piecewise` prefill | SGLang 将 attention 保留为 split op，真实回放执行这个算子时调用 DSA backend 和 `set_mla_kv_buffer()` |

UCM 的 runtime patch 在缓存初始化时包装设备池实例的 setter，在本轮前向期间绑定 saver，并在 Graph 捕获和 warmup 时暂停保存。Graph runner 回落到 eager 时，继续使用同一个 setter 包装和保存计划。

三种模式共用同一套逐层 PUT 流程。

1. **规划本轮新填满的页。** Scheduler 解析输入后，UCM 创建 `save_plans[save_index]`、保护源页，并写入 `batch.save_index`。TP worker 用这个编号激活本轮 saver。
2. **通过 setter 触发保存。** 本层 Indexer 写入先提交，随后原 setter 提交 MLA KV 写入。UCM 的 setter 包装调用 `save_layer(layer_id)`。写入 rank 在当前 stream 记录 `ready_event`，并把 `(save_index, layer_id, ready_event)` 放入 `_offload_queue`。
3. **后台提交和收尾。** offload worker 根据 event 依赖提交本层 PUT，前向可以继续计算后续层。等待线程回收已提交的 Store task。Linker 汇总前向和各层写入结果，结算批次回执，再按第 4 节处理源页释放和树侧 ACK。

读取旧前缀时，由 SGLang 的缓存 getter 使用设备池已注册的 UCM counter，按层等待外部 GET。混合批次只为 prefill 请求规划逐层保存，纯 decode 由树侧触发普通 PUT。选用 `UcmLayerWiseLinker` 时，Full prefill Graph 会触发启动错误。同一 shard 打包 target 和 MTP draft 数据时使用普通 PUT，因为 target 的 setter 执行时 draft 数据尚未写入。

### 3.1 规划本轮刚填满的页

1. SGLang 的普通与 overlap 路径都在 `Scheduler.run_batch()` 中先执行 `resolve_forward_inputs()`，再调用 `forward_batch_generation(batch)`。UCM 在解析输入后调用 `_CachePut.prepare(batch)`。保存计划沿用树侧的 `RadixKey` 和链式页 hash，从 `req_to_token` 取得本轮刚填满页的 slots 快照。跨 chunk 填满的页取整页 slots。
2. 每个请求独立展开 `_expand()`，再按 bundle 合并描述符。`_page_transfers()` 按 pool 名取映射，直接传多个请求的 `PoolTransfer(KV, ...)` 会覆盖同名项。同一页复用已有在途回执。
3. Linker 按 `save_index` 登记本批计划、回执和源页 pin。Scheduler 将编号写入 `batch.save_index`。TP worker 在前向入口读取该编号并设置 `consumer_index`。无新页时，编号为 `-1`。
4. 前向收尾时，TP worker 清除 saver 绑定，Scheduler 按 `batch.save_index` 调用 `finish_forward()`，再把 batch 上的编号恢复为 `-1`。已登记计划但前向失败时，批次按失败结算。

### 3.2 本层 ready 后提交 PUT

#### 图 A　Scheduler 准备保存计划

```mermaid
sequenceDiagram
    participant C as Scheduler
    participant W as _CachePut
    participant L as UCM Linker
    participant S as LayerwiseSaver
    participant T as TP worker
    C->>C: resolve_forward_inputs(batch, future_map)
    C->>W: prepare(batch)
    W->>W: 规划完整页、计算 hash 并取得 slots
    W->>L: begin_layerwise_save(transfers)
    L->>S: 分配 save_index
    S-->>L: 返回 save_index
    L->>L: 登记 save_plans[save_index]、页回执和源页 pin
    L-->>W: 返回 save_index
    W-->>C: 返回 save_index
    C->>C: batch.save_index = save_index
    C->>T: forward_batch_generation(batch)
    T->>S: 设置 consumer_index = batch.save_index
```

#### 图 B　eager setter 在本层就绪后入队

```mermaid
sequenceDiagram
    participant T as TP worker
    participant M as DSA 前向
    participant K as DSA KV pool
    participant S as LayerwiseSaver
    participant I as Linker 的 _offload_queue
    participant O as UCM offload worker
    participant L as UCM Linker
    participant A as UcmDirectStoreAdapter
    participant Q as put_wait_queue
    Note over T,S: consumer_index 已绑定本批 save_index
    T->>M: 执行原有 forward
    loop 每个预期层
        M->>K: 提交本层 Indexer 写入
        M->>K: set_mla_kv_buffer 提交本层 KV 写入
        K->>S: 两池写入均已提交，调用 save_layer(layer_id)
        S->>S: 读取当前编号并记录 ready event
        S->>I: 入队 (save_index, layer_id, ready_event)
        par 继续前向
            S-->>K: 入队后返回
            K-->>M: setter 返回
            M->>M: 继续计算下一层
        and 提交本层写入
            O->>I: 取出本层任务
            O->>L: 按编号取 save_plans[save_index]
            opt 首次处理本批
                O->>A: 准备并缓存页描述符
            end
            O->>O: 处理本层 ready event 依赖
            O->>A: submit_prepared_offload_layer()
            A-->>O: 返回本层 Store task
            O-)Q: 入队 (save_index, layer_id, tasks, ready_event)
        end
    end
```

- 在 CUDA DSA eager 路径中，Indexer 写入先提交，`dsa_backend.forward_extend()` 再经设备池的 `set_mla_kv_buffer()` 提交 KV 写入。UCM 包装该设备池实例的 setter，在原调用成功返回且本轮有激活的 saver 时调用 `save_layer()`。PP 下传给 saver 的层号见第 8 节。若两池分属不同 stream，记录 event 的 stream 必须依赖两边写入。Breakable 和 `tc_piecewise` 的触发条件见 3.3 和 3.4 节。
- `interleave` prefill CP 在各 CP rank 上重组完整的 Indexer 和 MLA KV，再提交本层缓存写入。TRT-LLM FP8 分支在 `_forward_trtllm()` 内执行需要的 KV gather，然后也调用 `set_mla_kv_buffer()`，因此复用同一个 setter 挂点。
- 每批只准备一次页 key、物理页行号和地址生成器。slots 快照就绪后，通过现有的 `_page_transfers(..., for_io=True, lazy_addresses=True)` 准备描述符，提交时只生成当前层地址。slots 快照和本层数据各自遵循其事件依赖。内置 PipelineStore 已支持 prerequisite 且本层事件有可用的原生句柄时，沿用事件透传。其他路径由 offload worker 用 `event.query()` 轮询就绪，期间继续处理其他就绪工作。
- 逐层 PUT 和逐层 GET 共用现有的 `shards_by_layer`。一次提交为该层在各 bundle 中的 shard 显式传入 `[shard_index] * page_count`，每行地址沿用该 bundle 的片段顺序。内置 PipelineStore 的逐层调用复用已编码的 block IDs，传入显式 shard index。整批 `_PreparedPipelineTransfer.dump_data()` 按行号推断 shard，继续用于普通 PUT。自定义 Store 通过现有公开 `dump_data()` 接口接收相同的描述符。
- offload worker 登记层提交结果后，将 `(save_index, layer_id, tasks, ready_event)` 放入 `put_wait_queue`，继续提交后续就绪层。`tasks` 保留原生句柄和地址数组，等待线程独占消费逐层任务的句柄。单层部分提交失败时，adapter 把错误和已提交句柄交还给 offload worker，已有句柄仍由等待线程逐一回收。

#### 图 C　等待线程收取 PUT 结果并结算批次回执

```mermaid
sequenceDiagram
    participant T as TP worker
    participant S as LayerwiseSaver
    participant C as Scheduler
    participant L as UCM Linker
    participant Q as put_wait_queue
    participant P as PUT 等待线程
    participant A as UcmDirectStoreAdapter
    participant W as Wrapper
    par 前向退出
        T->>S: finally 将 consumer_index 复位为 -1
        T-->>C: 返回前向结果或传播异常
        C->>L: finish_forward(batch.save_index, success)
        C->>C: batch.save_index = -1
    and 后台收取逐层写入结果
        loop 每项已交接的逐层 PUT
            P->>Q: 取出编号、层号、task 和 event
            P->>A: wait(tasks)
            A-->>P: 返回写入结果
            P->>L: 按 save_index 登记层任务结果
        end
    end
    L->>L: 前向结果已登记、入队层已处理且已提交句柄全回收
    L->>L: 结算一次批次回执
    W->>L: 查询已完成的批次回执
    L-->>W: 返回本地结果
    W->>W: TP 汇总，释放源页 pin
```

- TP worker 仅在有计划时通过 `ContextVar` 暴露 Linker 持有的 saver，并在 `finally` 复位 `consumer_index`、清除上下文绑定。Scheduler 负责按原编号登记前向结果。后台始终用队列里的 `save_index` 查计划，因此前一批 PUT 未结束时，下一批也可以开始前向。
- `put_wait_thread` 调用现有 adapter 的 `wait(tasks)`，登记结果后释放地址数组和 event 引用。内置 PipelineStore 的原生 `Wait()` 在等待期间释放 GIL。offload worker 按接纳顺序推进已就绪的 ACK。

### 3.3 Breakable CUDA Graph 回放

Breakable 回放会执行 SGLang 原生的 DSA Indexer 和 attention eager break。读取旧前缀时，SGLang 的缓存 getter 按层等待外部 GET。提交新 KV 写入后，UCM 的 setter 包装触发逐层 PUT。

缓存 registry 选中 `UcmLayerWiseLinker` 后安装 hooks，并向 TP worker 绑定 saver。`can_run_graph()` 由 SGLang 判断当前批次能否回放。runner 因本轮形状转入 eager 时，KV setter 包装在原写入提交后触发同一个保存计划。

**捕获和 warmup。** UCM 在 `capture()` 内暂停 saver 绑定。SGLang 在此阶段登记原生 eager break，真实回放时在 Graph 片段之间执行这些 Python 调用。`capture()` 在 `finally` 恢复 saver 上下文。

**实际回放。** TP worker 进入前向时用 `batch.save_index` 设置 saver 的 `consumer_index`，并用 `batch.hicache_consumer_index` 选中 GET 批次。SGLang 的 getter 从设备池取得加载 counter，KV setter 从 TP worker 的前向上下文读取本轮 saver。同一份 Graph 可以服务多个批次，每次使用当轮的加载与保存状态。

1. **读取外部前缀。** 普通 Indexer 通过 `bcg_dsa_indexer_prefill_split` 运行，K-pool Indexer 通过自己的 eager break 运行。读取旧 Indexer 数据时，设备池 getter 调用 `counter.wait_until(layer_id - pool.start_layer)`。MLA attention 读取旧 KV 时，`get_key_buffer()` 执行同样的逐层检查。GET 等待独立于保存计划。
2. **提交本层写入。** DSA 在 Breakable Graph 中使用 MLA。回放先提交本层 Indexer 写入，再通过 `breakable_unified_attention_with_output()` 或相应的融合 eager break 调用 DSA backend。这个 eager break 在真实回放时执行其 Python 函数体，由 `set_mla_kv_buffer()` 提交 MLA KV 写入。
3. **记录 ready event 并入队。** 原 setter 提交本层 KV 写入后，UCM setter 包装在本轮有 saver 时调用 `save_layer(layer_id)`。写入 rank 在当前 replay stream 上记录 ready event。如有跨 stream 写入，该 stream 必须先对写入 stream 建立依赖，使 event 在两池写入完成后就绪。三种模式都向 `_offload_queue` 提交 `(save_index, layer_id, ready_event)`，由第 3.2 节的后台线程完成写入。非写入 rank 只登记本地层进度。

**回放结束与失败。** TP worker 在前向退出时复位 saver 的 `consumer_index`。GET 等待或回放报错时，异常传到 Scheduler，由它调用 `finish_forward(save_index, False)`。此前已入队的工作和已提交的 Store task 继续收尾，批次失败回执在这些工作处理完后发布，源页 pin 随回执释放。

```mermaid
sequenceDiagram
    participant R as Breakable Prefill Runner
    participant G as Breakable 回放
    participant I as DSA Indexer
    participant C as GET layer counter
    participant K as DSA KV setter
    participant S as LayerwiseSaver
    participant Q as _offload_queue
    R->>G: 执行本轮 Graph
    loop 每层实际回放
        G->>I: 执行原生 Indexer eager break
        opt Indexer 读取外部前缀
            I->>C: 缓存 getter 等待本层 GET
            C-->>I: 本层数据就绪
        end
        I-->>G: Indexer 返回，本层写入已提交
        G->>K: attention eager break 调用 setter
        K->>K: 提交本层 KV 写入
        opt 本轮有保存计划
            K->>S: save_layer(layer_id)
            S->>S: 写入 rank 在 replay stream 上记录 ready event
            S->>Q: 入队 (save_index, layer_id, ready_event)
        end
        opt attention 读取外部前缀
            G->>C: get_key_buffer() 检查本层 GET
        end
    end
    G-->>R: 返回回放结果或传播异常
```

### 3.4 TC Piecewise CUDA Graph 回放

SGLang 的 `TcPiecewiseCudaGraphBackend` 用 `torch.compile` 分割前向。CUDA DSA 在这条图路径使用 MLA。Indexer split op 先提交本层 Indexer 写入，attention split op `unified_attention_with_output()` 或对应的融合 split op 再调用 DSA backend，进入 Python `set_mla_kv_buffer()` 提交 MLA KV 写入。编译器将这些 split op 保留在 CUDA Graph 子图之间，真实回放时执行它们的函数体。

1. KV setter 在编译期间跳过保存回调。安装 hook 后，`PrefillCudaGraphRunner.capture()` 暂停 saver 绑定，退出时恢复。
2. TP worker 为本轮设置外部 GET 的 consumer index。Indexer split op 读取前缀时经 `IndexKeyCache.get_buffer()` 等待本层数据就绪。这个等待由 SGLang 的缓存读取接口执行，使用设备池已注册的 UCM counter。只做 GET 的批次也走同一读取路径。
3. KV setter 调用原写入方法后，复用 eager 的 UCM setter 包装调用 `save_layer(layer_id)`。Saver 在当前 stream 上记录 ready event，交给第 3.2 节的后台提交和等待线程。若本轮没有保存计划，setter 只执行缓存写入。

SGLang 必须能为目标模型和 attention backend 成功捕获并回放 `tc_piecewise` prefill。它因本轮形状转入 eager 时，setter 继续使用同一个保存计划。`CP=8 + interleave` 的 `sglang_asu_mix.sh` 用于验证 eager。验证 `tc_piecewise` 需要在 `attn_cp_size=1` 的可捕获 CUDA DSA 配置上显式选择 `--cuda-graph-backend-prefill tc_piecewise`。

### 3.5 写入归属

TP 切分布局沿用父类的分 rank block identity，各 rank 写自己命名空间里的完整本地页。TP 复制布局沿用 `_dump_ranks` 识别出的共享 Store 域，首版由域内固定 owner 提交写入。各 rank 按同一逻辑批次顺序登记计划。TP 汇总对齐 FIFO 顺序，各 rank 的 `save_index` 用于本地查表。

在单节点 Fake ASU 的共享 DSA 页路径中，同一逻辑页的所有 CP rank 使用同一个 block ID，远端 shard 下标取模型层号。拆层时，Adapter 按模型总层数生成 key 中的组名，与完整副本一致。每个写入 rank 只提交自己持有层的 KV 和 Indexer。以 CP1 持有第 39–77 层为例，第 39 层的地址来自本地 bundle 的第 0 行，PUT 和 GET 都向 ASU 传入远端 shard 39。批次回执和节点 ACK 继续通过 attention CP、attention TP 组取 `MIN`。

## 4. 回执、树侧 ACK 与资源回收

**批次回执用于释放源页 pin，节点 ACK 用于更新缓存树和解除节点锁。** 一个保存批次只有一个布尔结果。任一层提交或等待失败，整批记为失败。等待线程收完已提交的句柄后，才把这个批次的 Future 设为 `False`。

| 阶段 | 完成条件与处理 | 新增与复用 |
| --- | --- | --- |
| 出具批次回执 | `finish_forward()` 封存前向结果和实际入队层，等待线程回收已提交的任务。写入 rank 在前向成功、预期层齐全、所有层写入成功后才结算 `True`。非写入 rank 汇报本地前向和层回调结果 | 新增按 `save_index` 的批次状态和等待线程，复用 Adapter 的 `wait(tasks)` |
| 释放源页 | `check_hicache_events()` 取各 TP rank 已完成的共同批次前缀并汇总结果。Wrapper 释放源页 pin，清理该批计划。IO 等待和 Future 回调在状态锁外执行 | 复用现有轮询入口，新增保存批次的 FIFO、TP 汇总和 pin 释放。原入口已有加载和节点卸载结果的同步 |
| 生成节点 ACK | `offload(transfers)` 返回 `True` 表示接纳。普通节点走原 PUT，逐层节点根据已有批次回执确认。关联批次失败时发布 `False`。每个节点只有一个 ACK，按原 FIFO 发布 | 新增节点路由和批次回执关联，复用普通 PUT 与节点结果 FIFO |
| 更新树 | `take_completed_offloads()` / `commit_completed_offloads()` 沿用原 TP 汇总。成功时标记外部副本，完成后清除节点 pending 并解锁。节点拆分继续由 `replace_pending_offload_node()` 处理 | 复用现有树侧收尾 |

### 节点为何用页 key 找批次回执

现有 Wrapper 调用 `offload(transfers)` 时只传节点 transfers，里面带有页 key 和设备索引，确认也可能晚于对应的前向。Linker 按页 key 和物理页 ID 找到保存回执。同一计划的各页共享一个 Future。批次回执完成并清理计划后，页仍在使用期间保留其归属和结果，随对应设备页释放而清理。

### 节点如何确认

1. 节点按一种方式保存。普通节点整个交给原 `UcmDirectLinker.offload()`。
2. 逐层节点查找各页关联的批次 Future 并去重。所有关联批次成功时 ACK 为 `True`，任一批次失败时 ACK 为 `False`。结果按 FIFO 发布。已提交任务由等待线程回收，源页 pin 按批次回执释放，节点持锁到 ACK 消费。

`reset()` 暂停接纳并结束未封存的计划。提交和等待线程排空逐层任务及普通 PUT 后，清理旧 ACK 和页归属索引，Wrapper 沿用 reset/close 路径释放源页和节点锁。`close()` 在排空后停止 worker，最后关闭 adapter。

## 5. Store 接口分工

外部查询由 `UcmDirectLinker.lookup()` 发起。Adapter 对 DSA 页调用 `lookup_on_prefix()`，取共同的连续命中边界。直连 ASU 返回最后一个连续命中页的下标，`-1` 表示 miss。共享 DSA 页路径中，各 CP rank 查询同一个 key。Fake ASU 在文件创建后即可报命中，可能早于其他 rank 的 PUT 完成。保存回执由本次前向和本 rank 的 PUT 结果共同决定，用于树侧确认和源页回收。

## 6. SGLang 接入与 UCM patch

逐层 PUT 通过 `ENABLE_UCM_PATCH=1` 启用 SGLang 兼容补丁。UCM 为 v0.5.20 加载 `patch/v0520`，为 v0.5.21 加载 `patch/v0521`。两个版本各自适配缓存工厂，共用 `v0520/layerwise_put_patch.py` 中的逐层 PUT hook。下表列出对应的 SGLang 源码接入点。

| SGLang 位置 | UCM patch 动作 |
| --- | --- |
| `mem_cache/registry.py` 的缓存工厂。v0.5.20 为 `_create_unified_radix_cache()`，v0.5.21 为 `create_unified_radix_cache()` | 各版本的 `registry_patch.py` 构造动态 Linker，并为设备池和 TP worker 注册逐层 GET counter。选中 `UcmLayerWiseLinker` 时，为缓存实例安装 `_CachePut`，并为 TP worker 绑定 saver |
| `managers/scheduler.py` 的 `Scheduler.run_batch()` | 为带 prefill 输入的生成批次记录保存上下文，解析输入后调用 `_CachePut.prepare()` 并填写 `batch.save_index`，收尾时登记前向结果并复位编号 |
| `managers/tp_worker.py` 的 `TpModelWorker.forward_batch_generation()` | 读取 `batch.save_index` 并绑定 saver，再调用原方法，在 `finally` 清除绑定 |
| `mem_cache/memory_pool.py` 的 DSA KV pool setter | 在选中逐层子类的 DSA 实例上包装 `set_mla_kv_buffer()`。eager、Breakable 和 `tc_piecewise` 都由 setter 在本层两池写入提交后调用 `save_layer()`，PP 下先换算为 stage 内层号 |
| `model_executor/runner/prefill_cuda_graph_runner.py` 的 `capture()` | 暂停捕获和 warmup 期间的保存绑定 |
| `mem_cache/allocator/paged.py` 的 `PagedTokenToKVPoolAllocator._release_page_ids()` | `free()`、`free_page_ids()` 及批量释放汇合于此。对启用逐层 PUT 的 allocator 实例记录页 pin，延迟仍被 pin 的页进入可分配列表，最后一次 unpin 时转交原释放逻辑 |
| `UnifiedCacheLinkerWrapper` 与 `UnifiedRadixCache.check_hicache_events()` | 接入页规划、pin 与回执消费。在现有 TP 汇总中增加已完成批次的 FIFO 前缀，沿用现有 load/offload ACK 和节点锁流程。SGLang 的 cache reset 先调用 Linker reset，UCM 在该阶段排空写任务，再由 SGLang 清空 allocator |

普通和 overlap 路径共用 Scheduler 的 `resolve_forward_inputs()` 挂点。解析输入后为本批准备一次计划，Scheduler 负责正常返回或异常时的批次结算。PD mux 的 split-prefill 使用独立的 `forward_batch_split_prefill()` 路径，由树侧触发普通 PUT。

启用逐层子类时沿用原 CUDA Graph 配置。UCM patch 从已选中的动态 Linker 配置识别逐层模式，cache registry 初始化后绑定 Linker、设备池 counter 和 setter。单独验证 eager 时可用 SGLang 的 `--disable-prefill-cuda-graph`。

启动参数沿用 `--enable-unified-cache-external-linker --unified-cache-external-linker-backend dynamic`。用 `--unified-cache-external-linker-config` 选中子类并传入已有 UCM 配置。

```json
{
  "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
  "linker": "UcmLayerWiseLinker",
  "linker_extra_config": {"UCM_CONFIG_FILE": "/path/to/ucm_config.yaml"}
}
```

## 7. 实施与验收顺序

1. **Adapter**。验证普通 PUT 和逐层 PUT 生成相同的 block ID 和远端 shard 下标。跨 CP rank 和完整副本路径核对共享 key，检查逐层 GET 将全局远端 shard 读到正确的本地地址。覆盖部分提交失败时已提交句柄恰好回收一次。
2. **子类与计划**。覆盖两批交错、无计划前向、前向抛错、缺层和重复层、提前 ACK、非写入 rank，以及 `reset()` 和 `close()`。普通节点沿用普通 PUT，逐层节点按批次回执发布 ACK。验证前向退出后绑定已清除，源页 lease 和节点锁在各自的安全点释放。
3. **SGLang 接入**。分别在 SGLang v0.5.20 和 v0.5.21 上验证 eager、Breakable 实际回放、`tc_piecewise` 实际回放，以及两个 Graph runner 因批次形状转入 eager 的路径。对比普通与 chunked prefill，覆盖普通和 overlap 调度，再验证单机 TP。检查 capture 和 warmup 不产生 PUT 入队。同一 Graph 连续回放不同 `save_index` 的批次，检查各批每个预期层只入队一次，并验证写入 rank 的 ready event 覆盖 Indexer 和 KV 两池写入。验证只有 GET 的回放也通过 getter 在消费缓存前按层等待。注入回放异常，检查 saver 的绑定被清理，以及已提交的任务回收后发布失败回执。验证有 prefill 和 decode 请求的批次只为 prefill 请求规划逐层保存，纯 decode 和无逐层挂点的 prefill Graph 走普通 PUT。普通与逐层写完成后使用现有 GET 比较结果。注入一个 rank 写失败，检查 TP 汇总与树侧 ACK。
4. **IO 与计算重叠**。让等待线程阻塞在早期层的 `wait()`，确认 offload worker 仍能提交后续层和下一批。用 GPU 时间线对比本层写入与后续层前向区间，沿用现有 prefill TTFT 度量。

## 8. Pipeline Parallelism（PP）适配

混部 DSA 的 PP 路径按 stage 保存 KV 和 Indexer。验证配置使用 `PP=2`、每 stage `TP=4`、`ATTN_CP_SIZE=1` 和 eager prefill。DSA cache layer split 继续要求 `PP=1`。

| 环节 | PP 行为 |
| --- | --- |
| 层号 | 模型向设备池 setter 传全局层号。UCM 用 `layer_id - pool.start_layer` 得到 stage 内层号再提交 PUT。假设 PP1 从全局第 32 层开始，第 32 层的 PUT 对应本地第 0 层。GET 也按本地层号加载，SGLang getter 等待同一个本地层号的 counter。 |
| 缓存键 | 同一逻辑页在各 stage 使用相同的 `page_key`。`block_id` 的命名空间包含 PP rank、PP size 和该 stage 的起始层与层数。各 stage 只读写自己的 block。同一 stage 的 GET 和 PUT 使用相同的 block ID。切换 PP 层分配后，用新布局重新写入缓存。`PP=1` 沿用原来的键。 |
| 外部命中 | 混部 PP 的每个 microbatch 转发新请求后，各 stage 在批次调度入口对等待队列探测外部连续前缀，交换同一请求的命中边界。只有所有 stage 都能恢复的页才计为命中。本进程已有未完成或失败的逐层 PUT 回执时，该页截断本轮探测。外部探测从序列首个完整页开始，实际 GET 只读设备缓存未命中的尾部。 |
| 回执 | 各 stage 分别提交和等待自己的 IO。在同一调度入口按 attention TP/CP 和 PP 组汇总 FIFO 回执的共同完成数量及写入结果。前向仍按本地层等待 GET。 |

在运行 SGLang 的机器上，从仓库根目录启动 8 卡混部验证。

```bash
mix_no_cp=$(mktemp)
sed '/--enable-prefill-cp/d; /--cp-strategy interleave/d' \
  "$PWD/examples/sglang_asu_mix.sh" > "$mix_no_cp"

UCM_CONFIG_FILE="${UCM_CONFIG_FILE:-$PWD/examples/ucm_asu.yaml}" \
TP_SIZE=4 ATTN_CP_SIZE=1 \
EXTRA_ARGS='--pp-size 2 --disable-overlap-schedule --cuda-graph-backend-prefill disabled' \
bash "$mix_no_cp"
```

1. 查看两级 PP 都打印 `UCM layerwise saver enabled`，并核对各自的 `pp_rank` 和 `layer_start`。
2. 发送包含多个完整页的冷请求。在两个 stage 的写入 rank 上确认出现 `layerwise_put`，本地层号都从 0 开始。
3. 等逐层写入完成后，调用 `/flush_cache` 清空设备缓存，再重发同一请求。确认两个 stage 都出现 `layerwise_get`，恢复相同的连续页数，并对比冷、热请求的输出。
4. 使用只留有部分 stage 数据的缓存验证 miss。例如 PP0 有 4 页且 PP1 只有前 2 页时，本轮最多从外部恢复 2 页。任一 stage 缺少第一页时，本轮外部命中为 0。
