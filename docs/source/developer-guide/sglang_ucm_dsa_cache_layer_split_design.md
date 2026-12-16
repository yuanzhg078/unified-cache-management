# SGLang UCM DSA LayerSplit 适配设计

本文以 SGLang **v0.5.21**（`e00930c548`）的 Mooncake PD Prefill 为基准，说明 UCM 如何保存和恢复按 attention CP rank 拆分的 DSA KV 与 Indexer 数据。

**每个 rank 只注册自己持有的常驻显存，同一个逻辑页在 ASU 中仍对应一个覆盖全模型的 block。** 以 78 层、CP=2 为例，CP1 的第一层是全局第 39 层。它在本地地址表中的下标是 0，在 ASU 中的 `shardIndex` 是 39。恢复这一层时，CP1 等待 KV 和 Indexer 都到达显存，再通过 SGLang 原生 CP 广播向 CP0 提供数据。下文层号均从 0 开始。

## 1. 支持范围与 Linker 行为

| 组件 | 负责的工作 |
| --- | --- |
| SGLang 设备池 | 按 CP rank 分配连续的常驻层，维护其他层的临时缓冲区，执行 CP 广播。 |
| UCM Linker | 读取本地层范围，组织 Lookup、GET 和 PUT，在广播前等待当前层就绪。 |
| UCM Store Adapter | 收集本地显存地址，生成跨 rank 一致的 block ID，把本地地址行映射为全局层号。 |
| ASU Store | 注册本地显存，按全局层号计算远端字节偏移，执行读写。 |
| Mooncake | 在 PD 路径上将本次请求的 KV 从 Prefill 传给 Decode。 |

首版验收范围为 ASU pipeline、Mooncake PD Prefill、interleave CP、eager prefill、`PP=1`、attention TP size 为 1。启动参数 `--tensor-parallel-size` 可以大于 1。UCM 要求 `pool.start_layer=0`，每个持有层都具备 KV 和 Indexer，且各层的片段布局一致。该路径不支持额外的 MTP draft 设备池。

| Linker | PUT 触发时机 | GET 路径 |
| --- | --- | --- |
| `UcmDirectLinker` | 缓存树提交节点时，一次提交该节点在本 rank 持有的全部层。 | 命中后按层恢复本地数据。 |
| `UcmLayerWiseLinker` | Prefill 前向写入每个持有层时安排该层 PUT。节点没有匹配回执时回退到普通 PUT。 | 继承同一套 GET 逻辑。 |

## 2. 设备池与共享页布局

### 2.1 一个逻辑页如何分布在两个 rank 上

图中两条箭头表示同一个 `page_key` 的 PUT。GET 沿相反方向读回，每个 rank 只读自己持有的层。一个本地层 Buffer 可以容纳许多物理页，图中只画出本次传输选中的一页。

```{mermaid}
flowchart LR
    subgraph GPU["本地 GPU 显存"]
        direction TB
        A["CP0 · 全局层 0–38<br/>本地下标 0–38"]
        B["CP1 · 全局层 39–77<br/>本地下标 0–38"]
    end
    subgraph ASU["ASU · 同一 block ID，全部 78 层"]
        direction TB
        C["shardIndex 0–38<br/>每层含 Indexer 和 KV"]
        D["shardIndex 39–77<br/>每层含 Indexer 和 KV"]
    end
    A -->|"写入前 39 层"| C
    B -->|"写入后 39 层"| D
    classDef first fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef second fill:#dcfce7,stroke:#15803d,color:#14532d
    class A,C first
    class B,D second
```

Linker 根据 `layer_shard_enabled` 选择路径。拆层时直接使用 SGLang 的 `_owned_local_layer_range()` 返回的左闭右开区间，不在 UCM 内重复计算分配策略。

| `_owned_layers` | 设备池与 I/O 行为 |
| --- | --- |
| `None` | 完整副本，沿用原有设备池组装和传输逻辑。 |
| 非空元组 | 为本地 KV 和 Indexer 各建一个 `DevicePoolEntry`，共享全局层号到本地下标的 `layer_mapping`。 |
| `()` | 空分片，无常驻层需要注册或读写。仍参与前缀求交、完成汇总和 CP 广播。 |

两个 Entry 都使用 KV 页索引。KV 按 token 行寻址，Indexer 按 page 行寻址。`DevicePoolGroup.num_layers` 保留模型总层数，`_build_pool_bundles()` 将两个 Entry 合成一个按 `[Indexer, KV]` 排列的传输组。

源码见 [Linker 初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L163)、[设备池组装](../../../ucm/integration/sglang/dsa_layer_split.py#L12) 和 [传输组构建](../../../ucm/integration/sglang/ucm_direct_linker.py#L476)。

### 2.2 初始化时，CP1 注册哪些显存

以 CP1 持有的区间 `[39, 78)` 为例。每层各有一个独立的 KV Tensor 和 Indexer Tensor 时，CP1 向自己的 ASU Client 一次提交 **39 + 39 = 78 个显存区域**。每个区域覆盖对应 Tensor 的全部物理页。CP0 的常驻数据、CP1 中未持有层的占位 Tensor 和广播临时缓冲区均不在这次注册范围内。

1. `build_device_pool_group()` 选出第 39～77 层的 `kv_buffer` 和 `index_k_with_scale_buffer`，建立 `39 → 0`、`40 → 1`、…、`77 → 38` 的映射。
2. [`_pool_metadata()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L467) 收集各 Tensor 的 `(data_ptr(), nbytes)`。Adapter [按组去重](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L330)，将地址和长度分别写入 [`gpu_kv_buffer_addrs` 和 `gpu_kv_buffer_sizes`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L560)。
3. [`RegisterKVCaches()`](../../../ucm/store/asu/cc/asu_store.cc#L433) 为每个区域填写设备 ID、地址和长度，调用 `client_->RegisterRegions()`，保存返回的内存注册句柄（MR handle）。后续 GET 和 PUT 复用这些句柄。

**注册时只需要本地地址与长度。** 发起 I/O 时，[`FindPersistentHandle()`](../../../ucm/store/asu/cc/asu_store.cc#L974) 按本次读写的地址范围查找句柄。远端位置由 block ID、`shardIndex` 和片段类型共同确定，与注册列表中的顺序无关。

### 2.3 不同 rank 如何找到同一块远端数据

[`_create_adapter()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L407) 通过 `DsaSharedLayout` 传递模型总层数、每层各片段大小和全层组名。Adapter 按本地组名创建 Store，按全层组名计算 [block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L603)。同一模型、同一页的所有非空 rank 都使用这个 ID 执行 EXISTS、PUT 和 GET。

以每层每页 Indexer 为 8,448 B、KV 为 73,728 B 的布局为例，组名中的 `82176` 是两个片段的原始字节数之和。

| 拆分方式 | 持有层数 | 本地 Store 组名 | 生成 block ID 的全层组名 |
| --- | --- | --- | --- |
| 完整副本 | 78 | `kv_82176x78` | `kv_82176x78` |
| CP=2，CP0 / CP1 | 各 39 | `kv_82176x39` | `kv_82176x78` |
| CP=4，CP0 / CP1 | 各 20 | `kv_82176x20` | `kv_82176x78` |
| CP=4，CP2 / CP3 | 各 19 | `kv_82176x19` | `kv_82176x78` |

```text
identity = <规范化的模型路径前缀>-<模型路径 SHA256 前 16 位十六进制字符>_pp0
block_id = MD5(UTF-8(identity + "|" + 全层组名 + "|" + page_key))
```

在本文的拓扑下，[`identity`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L372) 不含 CP rank。拆层与完整副本互读时，两端还需保持相同的模型路径、页大小、KV dtype、各片段布局、ASU 路由和 namespace。

### 2.4 从 CP1 的本地下标 0 到远端第 39 层

[Adapter](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L810) 用本地下标取地址，用 `transfer.layers[本地下标]` 填写 `shardIndex`。对 CP1 的第一个持有层，`transfer.layers[0] = 39`。普通 PUT、逐层 PUT 和 GET 都使用这一映射。

[ASU Store](../../../ucm/store/asu/cc/asu_store.cc#L653) 在 `sglang_l1` 布局下将每个片段的占用空间分别向上对齐到 512 B，同时保留原始 I/O 长度。下表给出同一个 block 在两个阶段的大小。

| 计算阶段 | 每层字节数 | 78 层的 `block_size` |
| --- | ---: | ---: |
| Adapter 传入的逻辑大小 | 8,448 + 73,728 = 82,176 | 6,409,728 B |
| ASU 对齐后的布局 | 8,704 + 73,728 = 82,432 | 6,429,696 B |

```text
远端层起点 = shardIndex × 82,432
Indexer 偏移 = 39 × 82,432         = 3,214,848 B
KV 偏移      = 3,214,848 + 8,704   = 3,223,552 B
```

例如，CP1 选择本地物理页 10。在每层各页连续存放的示例中，两个片段的地址和长度如下。物理页号 10 只参与本地寻址，远端按逻辑页的 block ID 定位。

| 片段 | 本地 GPU 地址 | 远端 block 内偏移 | 传输长度 |
| --- | --- | ---: | ---: |
| Indexer | `Indexer[39].data_ptr() + 10 × 8,448` | 3,214,848 B | 8,448 B |
| KV | `KV[39].data_ptr() + 10 × 73,728` | 3,223,552 B | 73,728 B |

这里的 `Indexer[39]` 和 `KV[39]` 表示 SGLang 原池的全局第 39 层。两个片段之间的 256 B 对齐空隙不参与传输。具体计算见 [层内偏移](../../../ucm/store/asu/cc/asu_store.cc#L836) 和 [构建 I/O 描述符](../../../ucm/store/asu/cc/asu_store.cc#L961)。

## 3. Lookup、逐层 GET 与 CP 广播

### 3.1 从前缀命中到本地加载

1. **求共同前缀。** `lookup()` 将逻辑页展开为传输描述，使用全层 block ID 查询 ASU。非空 rank 返回可恢复的页边界，空分片返回全部候选边界。SGLang 的 `_sync_restorable_prefix()` 对各 rank 的结果求交，选择最长可恢复前缀。
2. **分配目标页。** SGLang 的 `load_back()` 分配本地 slots，`load(rid, transfers)` 暂存请求。`ready_to_load_host_cache()` 调用 `start_layer_wise_loading()`，后者创建批次并入队。调度器将返回的本地批次号保存到 `hicache_consumer_index`。
3. **提交与回收。** [GET worker](../../../ucm/integration/sglang/ucm_direct_linker.py#L984) 等待目标页的 GPU 依赖，调用 `prepare_load()`，连续提交本 rank 所有持有层的异步 GET，再按模型层序调用 `wait(tasks)`。同一层所有任务完成后，`complete(index, layer)` 立即通知计算侧。空分片无需提交 Store 任务。

**先提交所有层，不意味着要等所有层传完才能计算。** CP1 在提交第 39～77 层后先等待第 39 层。只要该层的 KV 和 Indexer 就绪，就可以参与第 39 层广播，其余层仍可在传输中。完整副本路径还会在提交之间用 `Check()` 尝试提前回收已完成的层。

### 3.2 为什么要在广播前等待

以下图中的第 39 层为例，CP1 是当前层的持有者（owner），CP0 是接收方（peer）。到了其他层，两者的角色可能互换。每个 rank 都有独立的加载批次和 counter。

```{mermaid}
sequenceDiagram
    participant G as CP1 GET 线程
    participant C as CP1 Counter
    participant O as CP1 设备池
    participant P as CP0 设备池
    par 后台加载
        G->>G: 提交第 39 至 77 层 GET
        G->>G: wait 第 39 层的所有任务
        G->>C: complete(index, 39) 完成 Future[0]
    and 前向访问第 39 层
        O->>C: wait_until(39) 等待 Future[0]
        P->>P: 非持有层，本地等待立即返回
        Note over O,P: CP0 可以先进入广播，等待 CP1 提供数据
        C-->>O: 本层 KV 和 Indexer 已就绪
    end
    O->>P: SGLang 原生 CP 广播
    Note over O,P: 各 rank 在满足流依赖后使用本层数据
```

[`DsaLayerSplitLoadCounter`](../../../ucm/integration/sglang/dsa_layer_split.py#L44) 只为本地持有层分配 Future，`set_consumer(index)` 选择当前批次。`complete()` 和 `wait_until()` 都用全局层号减去首个持有层号。空分片仅递增批次号。

SGLang 的 `get_key_buffer()` 和 Indexer 的 `get_buffer()` 可以先等待本层。提前广播也可能在正常读取之前发生，因此 UCM 还在 `_broadcast_tensor_from_owner()` 外包装了 `wait_before_broadcast()`。只要实际发起广播，持有者就会检查该层是否就绪。非持有者跳过本地等待，但仍须参与同一次广播。

- **批次回收。** GET 线程按层序通知。成功等完最后一个本地层后即可移除该批 Future。若读取入口已完成回收，后续广播包装会直接通过。
- **临时缓冲区。** SGLang 使用层号标记判断是否复用临时数据，Indexer 写入会使同层旧标记失效。异步 KV 广播通过 `prefetch_kv_buffer()` 和 `_finalize_pending_kv_broadcast()` 管理广播流与前向流之间的依赖。

### 3.3 逐层 GET 失败与整批预取

v0.5.21 的逐层加载没有 `finish_layer_wise_loading()` 请求级失败处理接口。如果持有者无法提供数据，其他 rank 可能已进入 CP 广播。`report_failure()` 会使未完成的 Future 失败，并[向父进程发送 SIGQUIT](../../../ucm/integration/sglang/ucm_direct_linker.py#L1168)，请求 SGLang 清理工作进程。部署时需验证信号确实能触发相关进程退出。

| 异常位置 | 通知与收尾顺序 |
| --- | --- |
| 提交本层任务时失败 | [`on_submit_error`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1003) 先通知失败，Adapter 再尝试回收本次已经提交的任务。 |
| 等待本层任务时失败 | [`wait(tasks)`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1054) 逐个等待本层任务，保留第一个异常，整组等待结束后抛出。worker 收到异常后通知失败，再尝试回收其余层。 |

**两种预取的作用不同。** SGLang 的 `prefetch_kv_buffer(layer_id)` 提前发起设备间广播。UCM 的 `prefetch(transfers)` 则从 ASU 恢复本地全部持有层，供支持外部 Linker 整批预取的构建使用。本文的 v0.5.21 调度走逐层 GET。

```{mermaid}
sequenceDiagram
    participant S as 支持整批预取的调用方
    participant L as UCM Linker
    participant G as GET 线程
    S->>L: prefetch(transfers)
    L->>G: 入队 _PrefetchLoad
    L-->>S: 返回整批 Future
    G->>G: 提交并等待本地持有层
    alt 全部成功
        G-->>S: Future 返回 True
    else 提交或等待失败
        G->>G: 回收仍在途的任务
        G-->>S: Future 返回 False
    end
```

整批预取不逐层发布 ready，也不走上述逐层 GET 的进程退出路径。调用方须等 I/O 停止后再复用目标 slots。

## 4. 普通 PUT 与逐层 PUT

**LayerSplit 决定每个 rank 写哪些层，Linker 决定何时提交 PUT。** 以 78 层、CP=4、一次写入 93 个完整页为例，CP1 持有第 20～39 层。两条路径使用相同的本地显存、远端 block ID 和全局层号。下图以一个覆盖这 93 页的节点为例，展示两种写入时机。

```{mermaid}
flowchart TB
    subgraph D["UcmDirectLinker · 按节点写入"]
        D1["前向写入本地 KV 和 Indexer"] --> D2["缓存树调用 offload"]
        D2 --> D3["一次提交节点的全部本地层<br/>第 20～39 层 × 93 页"]
        D3 --> D4["等待节点 PUT 完成"]
    end
    subgraph L["UcmLayerWiseLinker · 逐层写入"]
        L1["前向开始前建立保存计划，固定源页"] --> L2["第 20 层写入就绪，提交该层 93 页<br/>前向继续计算后续层"]
        L2 --> L3["逐层提交至第 39 层<br/>独立线程等待各层 PUT"]
        L3 --> L4["节点 offload 匹配同一回执<br/>复用保存结果，不重复写入"]
    end
    D4 --> A["按节点顺序汇总各 rank 的写入结果"]
    L4 --> A
    A -->|"后续请求命中"| G["共用逐层 GET 路径<br/>CP1 读回第 20～39 层，逐层就绪后参与 CP 广播"]
    classDef direct fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef layerwise fill:#dcfce7,stroke:#15803d,color:#14532d
    class D1,D2,D3,D4 direct
    class L1,L2,L3,L4 layerwise
```

图中逐层路径展示回执完整匹配的情况。节点可以在最后一层 PUT 完成前入队等待回执。若节点没有匹配的回执，`UcmLayerWiseLinker` 会回退到左侧的普通 PUT，部分匹配的处理见第 4.3 节。

**从日志判断实际写入路径**，应查看 `[LayerSplit] PUT complete` 中的 `mode`。两个 Linker 都支持逐层 GET。

| 日志字段 | 可以确认的行为 |
| --- | --- |
| `PUT complete mode=layer_wise`、`save_batch_id` | 本 rank 的逐层保存计划成功完成。`pages=93` 表示该计划覆盖 93 页。 |
| `PUT complete mode=ordinary`、`node_seq` | 本次执行了普通节点 PUT。可能来自 `UcmDirectLinker`，也可能是逐层路径回退。 |
| `GET complete mode=layer_wise`、`load_batch_id` | 本次按层读回，单凭这条日志无法判断写入时使用了哪个 Linker。 |

### 4.1 普通 PUT 按缓存树节点提交

[`UcmDirectLinker.offload()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1241) 将节点的页和本地持有层组合成一次提交。不同节点可以同时在途，结果按入队顺序发布。空分片也要保留队列位置，否则各 rank 汇总时会把不同节点的结果配在一起。

```{mermaid}
sequenceDiagram
    participant S as SGLang 缓存树
    participant L as UcmDirectLinker
    participant W as PUT 线程
    participant A as Adapter
    S->>L: offload(transfers)
    L->>W: 按节点入队
    alt 本地有待写数据
        W->>A: submit_offload() 提交本地全部层
        W->>A: check() 就绪后调用 wait()
    else 空分片
        W->>W: 生成成功的空回执
    end
    W-->>L: 按节点顺序发布结果
    S->>L: 读取各 rank 共同完成的节点
    S->>S: 汇总节点结果，全部成功才确认保存
```

### 4.2 逐层 PUT 与前向计算重叠

[调度补丁](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L139) 在 `run_batch()` 期间通过 `resolve_forward_inputs()` 准备保存计划。`begin_layerwise_save()` 固定源页，并记录页与计划回执的对应关系。各 rank 按相同批次顺序建立计划，但 `_save_layers` 仅包含本地持有层。

```{mermaid}
sequenceDiagram
    participant S as 调度器与前向
    participant L as UcmLayerWiseLinker
    participant W as PUT 提交线程
    participant Q as PUT 等待线程
    S->>L: begin_layerwise_save() 固定源页
    loop 每个本地持有层
        S->>S: set_mla_kv_buffer() 提交设备写入
        S->>L: save_layer(layer_id)
        L->>W: 记录 GPU 事件，入队 _LayerPut
        W->>W: 满足事件依赖后提交本层 PUT
        W->>Q: 交接已提交的任务
    end
    par 前向结束
        S->>L: finish_forward() 记录结果
    and 等待线程独立回收
        Q->>Q: wait(tasks)
        Q->>L: 每层调用 _finish_save_layer()
    end
    L->>L: _save_result() 结算保存计划
    S->>L: 汇总共同完成数后调用 commit_completed_saves()
```

[setter hook](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L104) 在原方法返回后触发保存。此路径要求记录 GPU 事件时，本层常驻 KV 与 Indexer 的写入都已提交。[等待线程](../../../ucm/integration/sglang/ucm_direct_linker.py#L1706) 可在前向和后续层提交期间回收任务。保存计划成功需要同时满足前向成功、所有预期层均已入队、所有已提交任务均成功。空分片的预期层集合为空。

### 4.3 节点确认与源页释放

缓存树调用 [`UcmLayerWiseLinker.offload()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1723) 时，根据页号和页 key 匹配回执。节点可以在 PUT 完成之前入队。

| 匹配结果 | 处理方式 |
| --- | --- |
| 节点所有页匹配同一回执 | 入队 `_NodeAck`，复用逐层 PUT 的结果，避免重复写入。 |
| 没有匹配回执 | 回退到父类的普通 PUT。 |
| 仅部分页匹配，或匹配多个保存计划 | 返回 `False`，不把该节点当作完整写入。 |

[`_check_hicache_events()`](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L65) 通过 attention 组的 MIN 归约取得各 rank 共同完成的数量，分别处理两类结果。

- **节点确认。** `take_offload_results()` 按顺序取出节点结果和回执。跨 rank 汇总成功状态后，`invalidate_failed_receipts()` 使失败回执失效，`commit_completed_offloads()` 提交节点结果。
- **源页释放。** 分配器暂缓释放仍被保存计划固定的页。[`commit_completed_saves()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1808) 解除共同完成计划的源页固定，实际归还此前已申请释放的页。超时场景依赖 ASU 的 `Wait()` 返回时任务已停止访问显存，验收时需单独确认。

## 5. 接入点与启动开关

### 5.1 v0.5.21 启动与注册

[Prefill 脚本](../../../examples/sglang_asu_pd_prefill.sh) 设置 `ENABLE_UCM_PATCH=1` 并使用 `dynamic` 后端。SGLang 导入时，[补丁入口](../../../ucm/integration/sglang/patch/apply_patch.py#L52) 选择兼容工厂。v0.5.21 走 [`v0521/registry_patch.py`](../../../ucm/integration/sglang/patch/v0521/registry_patch.py#L64)。

```{mermaid}
sequenceDiagram
    participant S as SGLang Prefill
    participant F as UCM 兼容工厂
    participant L as UCM Linker
    participant A as Adapter 与 ASU
    S->>S: 构建 LayerSplit 设备池
    S->>F: create_unified_radix_cache()
    F->>L: create_dynamic_linker()
    L->>L: 读取持有区间，构建本地传输组
    L->>A: 传入全层布局和本地显存元数据
    opt 持有本地层
        A->>A: 建立 Store，调用 RegisterRegions()
    end
    L->>L: 创建 Counter，包装原生广播
    L-->>F: 返回 Linker
    F->>S: 初始化缓存并向设备池和 TP worker 注册 Counter
    opt UcmLayerWiseLinker
        F->>S: 安装逐层 PUT hooks
    end
```

版本兼容入口还将 v0.5.20 路由到 `v0520`，将 v0.5.22 路由到 `v0521`。检测到原生外部 Linker 工厂时，UCM 会跳过兼容工厂补丁。选择 `UcmLayerWiseLinker` 后，应确认 [`layerwise_put_patch.apply()`](../../../ucm/integration/sglang/patch/v0521/registry_patch.py#L75) 已执行。若未安装这些 hooks，节点没有逐层保存回执，可能直接走普通 PUT。

### 5.2 对照运行

[单机 PD 脚本](../../../examples/sglang_asu_pd_single_node.sh) 使用 `P_ATTN_CP_SIZE`，启动 Prefill 时传给 `ATTN_CP_SIZE`。CP 大于 1 时，Prefill 脚本默认启用 interleave CP、`--enable-dsa-cache-layer-split` 和 `--disable-prefill-cuda-graph`。最终以设备池的 `layer_shard_enabled` 为准。

| 目标 | 启动时设置的环境变量 |
| --- | --- |
| 拆层，逐层 PUT | `UCM_DSA_CACHE_LAYER_SPLIT=1 UCM_LINKER=UcmLayerWiseLinker` |
| 拆层，普通 PUT | `UCM_DSA_CACHE_LAYER_SPLIT=1 UCM_LINKER=UcmDirectLinker` |
| 保持相同 CP，关闭拆层 | `UCM_DSA_CACHE_LAYER_SPLIT=0`，保持 Linker 与对照组相同。 |

在已配置模型路径、GPU 分配、网卡和 ASU 路径的单机环境中，从仓库根目录运行以下示例。每组对照需在启动时设置参数。

```bash
export UCM_DSA_CACHE_LAYER_SPLIT=1
export UCM_LINKER=UcmLayerWiseLinker
bash examples/sglang_asu_pd_single_node.sh start
bash examples/sglang_asu_pd_single_node.sh smoke
bash examples/sglang_asu_pd_single_node.sh stop
```

## 6. 验收与 ASU 可见性

**先确认页已完整写入，再验证命中。** 共享页设计依赖正式 ASU 在所有层写齐后才通过 EXISTS 报告命中。[示例配置](../../../examples/ucm_asu.yaml) 使用 Fake ASU。[Fake ASU](../../../kv_semantics/src/trans_provider/fake/fake_trans_provider.cc#L451) 在文件创建后就可能返回命中，短读区域还会补零。因此文件存在、固定等待时间或 `cached_tokens` 增加，都不能单独证明所有层的数据正确。

建议按以下顺序检查一次冷写和一次回读。

1. 使用干净的测试 namespace 或新的 Fake ASU 目录。检查启动日志中的 `cp_rank`、`owned_layers` 与 ASU 注册区域数。所有非空 rank 的层范围合起来应覆盖完整模型，且互不重叠。
2. 发送冷请求。核对各 rank 的 `[LayerSplit] PUT complete` 日志、写入模式和层范围，确认节点结果已跨 rank 汇总成功。使用 Fake ASU 时，应在确认写齐后再做回读。
3. 清空 Prefill 设备侧缓存，保留 ASU 数据，重发相同前缀。结合 `[LayerSplit] GET complete` 日志和外部命中信息确认数据来源。逐层比对 KV 和 Indexer 内容，重点检查两个分片交界处的第 38、39 层。

| 验收场景 | 通过条件 |
| --- | --- |
| 均分、非均分及空分片 | 同页 block ID 与全层大小一致，所有全局层恰好覆盖一次。空分片不提交 I/O，仍参与汇总。 |
| 普通 PUT 与逐层 PUT 互读 | 两种 Linker 交叉写入、读取均正确。布局兼容时，再验证完整副本与拆层双向互读。 |
| 延迟某层 GET | 持有者在数据就绪前不会提供广播源。最后一个持有层等待成功后回收该批 Future。 |
| 延迟某层 PUT | 后续层仍能提交。节点按顺序确认，未完成计划的源页不会提前复用。 |
| 逐层 GET 失败或 PUT 超时 | 对端已进入广播时注入 GET 失败，确认相关进程退出。PUT 超时后核对失败回执和源页安全释放。 |
| 整批预取（适用构建） | 连续读回不同前缀，广播数据与当前批次一致。失败批次返回 `False` 后，worker 仍能处理下一批。 |

相关单测见 [布局与地址映射](../../../test/test_sglang_direct_preparation.py#L760)、[GET 顺序与广播等待](../../../test/test_sglang_workers.py) 和 [逐层 PUT 与回执](../../../test/test_sglang_layerwise_put.py)。

## 设计沿革

- `adf7cc0a` 提供了 DSA LayerSplit 的设备池、共享布局和 GET counter 实现。
- `fe84c159` 记录了 CP 拆层与共享页的早期设计。
- `0332c234` 将 LayerSplit 接入当前 UCM Linker 和 Store Adapter，`8398bc79` 增加了按 CP rank、层范围和传输模式记录的完成日志。
