# SGLang UCM Linker 接入 DSA Cache Layer Split

## 1. 范围与首版选择

在 SGLang DSA 的 Mooncake PD prefill、interleave CP、PP=1 路径上，UCM 通过现有 dynamic linker 将每个 CP rank 持有的 MLA KV 和 Indexer 写入 ASU，并按层读回。运行时以设备池的 `layer_shard_enabled` 和实际持有范围选择布局。CP=1 使用完整副本路径。Mooncake 负责 prefill 到 decode 的 PD 传输，AsuStore 负责外部前缀缓存读写。

首版使用 **同一逻辑页、每个 CP rank 一个 ASU 数据 key**。每个 key 包含该 rank 持有的全部 KV 和 Indexer 层。SGLang 汇总各 rank 的可恢复前缀。这个选择适用于固定 CP 拓扑，切换 CP 数时使用对应拓扑的缓存。首版验收覆盖 eager prefill、普通 PUT、逐层 PUT、EXISTS 和逐层 GET，限各持有层都有 KV 与 Indexer 片段且各池片段长度固定的布局。带 MTP draft buffer 的布局需要另行定义层归属和远端 schema。

参考自原生 KvClient 的是 SGLang 的层归属、设备缓存与广播时序。原生设计通过全局 offset 在同一个 ASU 对象中合并多个 rank 的写入，UCM 通过 Store 的本地 shard 下标定位各 rank 的对象。`sglang_asu_mix.sh` 默认使用 `--disaggregation-mode null`，可用于完整副本回归。拆层验收使用 Mooncake PD prefill 和包含 layer split pool 的 SGLang 构建。 [参考设计](../../1_sglang/sglang_zy/sglang/kv_client_dsa_cache_layer_split_design.md) · [UCM 启动示例](examples/sglang_asu_mix.sh)

mix 脚本可以这样启动拆层 prefill worker：

```bash
UCM_DSA_CACHE_LAYER_SPLIT=1 bash examples/sglang_asu_mix.sh
```

脚本在拆层模式下使用 `--disaggregation-mode prefill`、`--disaggregation-transfer-backend mooncake`、`--enable-dsa-cache-layer-split` 和 `--disable-prefill-cuda-graph`。可通过 `PYTHON_BIN` 指定安装了拆层 SGLang 的 Python。端到端生成还需要独立的 PD decode worker 和 router。首版使用示例 YAML 中的单节点 fake ASU，运行前需重新构建 UCM 原生库。拆层的 ASU Wait 超时默认是 10 秒，可以在 YAML 中用 `asu_wait_timeout_ms` 覆盖。

混部模式可验证完整副本下的 UCM PUT、EXISTS 和 GET。真实拆层需要验证 HBM 层归属、owner 读取和 CP 广播。参考 SGLang 分支会在 `null` 或 `decode` 模式下拒绝开启拆层。Prefill 与 decode 可以部署在同一台机器的独立 worker 上。Mooncake 处理两类 worker 之间的 KV 传输，ASU 仍用于外部前缀缓存。 [SGLang 拆层参数校验](../../1_sglang/sglang_zy/sglang/python/sglang/srt/arg_groups/model_hook.py#L267)

## 2. 从模型层到 ASU 对象

「新增」列描述拆层接入需要补齐的能力。具体函数名以实现为准。

| 模块 | 复用 | 改造现有逻辑 | 新增 |
| --- | --- | --- | --- |
| SGLang DSA 设备池 | `LayerSplitDSATokenToKVPool`、`get_layer_shard_range()` 和 `DevicePoolEntry` 的地址计算 | `_build_dsa_device_pool_group()` 按持有范围选取 KV、Indexer 常驻 buffer，再组装 Entry | 拆层布局的模型层号到紧凑 buffer 下标映射 |
| UCM Linker | `UcmDirectLinker`、`UcmLayerWiseLinker`、bundle 分组、逐层 saver 和批次回执 | 普通 PUT 和逐层 PUT 使用本地 bundle。逐层 GET 按本地层提交，并按模型层号通知 counter | 按持有范围确定本地 IO 层清单。空分片按无 IO 成功参与批次收尾 |
| UCM Adapter | `register_device_pools()`、`_block_ids()` 和 `_transfer_layout()`。现有 `shards_by_layer` 可从本地层清单生成 Store shard 下标 | `_identity_suffix()` 在已有 CP rank 身份上加入拆层布局信息 | 拆层布局身份包含 CP 数、持有层范围、总层数、page size 和片段布局 |
| AsuStore | `RegisterKVCaches()` 注册本地常驻显存。`BuildSglangL1TensorOffsets()` 和 `BuildKvBuffers()` 按本地 shard 算偏移并生成 IO 条目 | 查询入口按本地分片的发布状态返回命中结果 | 分片完整才可查询的发布契约。若目标 provider 已具备等价能力，接入并验收。发布方案见第 3.4 节 |
| SGLang 前向和缓存树 | DSA owner 广播、`UnifiedCacheLinkerWrapper` 和现有 attention CP、TP 汇总 | 将逐层等待放到 owner 读广播源之前，按批次结束回收 counter | 外部恢复批次切换时清理广播临时副本。GET 失败时经独立故障通道退出 CP 前向 |

设备池的 `num_layers` 仍表示模型访问 counter 的层数。Entry 的 `layer_mapping` 则记录模型层号到紧凑 buffer 下标的关系。输入 SGLang pool 用零行占位保留模型层索引，组装 Entry 前必须按持有范围裁剪。这样 `buffer_meta` 的行数、行步长和页大小都从实际分配的 tensor 得出。KV 和 Indexer 同层归属，在 Adapter 中合为一个 Store group，地址列沿用 `[Indexer, KV]`。MR 注册沿用 Adapter 到 AsuStore 的链路，覆盖两池实际引用的显存区间。广播临时区由 SGLang pool 持有。

层分配沿用 SGLang 的 `get_layer_shard_range()`，支持非整除情况。若允许某 rank 分到零层，初始化、lookup、load 和 offload 仍保留共同的调度次序。该 rank 跳过 Store 创建、注册和 IO，查询返回全部候选边界，保存和加载以无 IO 成功参加批次汇总。该路径需要显式接入，因为当前 Entry 构造要求至少一个 buffer。

[设备池组装](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L378) · [UCM bundle](ucm/integration/sglang/ucm_direct_linker.py#L346) · [Adapter 设备池注册](ucm/integration/sglang/ucm_direct_store_adapter.py#L251) · [Adapter shard 映射](ucm/integration/sglang/ucm_direct_store_adapter.py#L654) · [ASU MR 注册](ucm/store/asu/cc/asu_store.cc#L445)

### 2.1 Key 与 offset 示例

以 78 层、CP=2 为例。页 `A` 的逻辑页 key 在 CP0 和 CP1 一致。以下对象名用于示意，实际 key 仍由 Adapter 的 block ID 经 `MakeAsuKey()` 编码。

| CP rank | 持有的模型层 | ASU 对象 | 本地 Store shard |
| --- | --- | --- | --- |
| CP0 | `0–38` | `A_cp0` | 模型层 `0–38` 映射到 `0–38` |
| CP1 | `39–77` | `A_cp1` | 模型层 `39–77` 映射到 `0–38` |

拆层 block ID 保留模型、PP 和 CP rank 身份，在拆层布局身份中纳入 CP 数、持有范围、总层数、page size、片段长度和片段顺序。用这些字段隔离完整副本、不同 CP 拓扑和不兼容的布局。Adapter 仍把布局身份、Store group 和逻辑页 key 编进 block ID。AsuStore 继续使用 `sglang_l1` 的 key 编码和本地 offset 算法。namespace 与路由由同一 CP 拓扑下的 ASU 配置确定。

设一 rank 本地持有 `N` 层，Store shard 下标为 `s`。示例中实际片段长度为 KV `73728` 字节、Indexer `8448` 字节，512 字节对齐后的远端步长分别为 `73728` 和 `8704` 字节。

```text
KV offset      = s × 73728
Indexer offset = N × 73728 + s × 8704
```

每个分片在 Adapter 配置中的 `block_size` 是 `39 × 82176 = 3204864` 字节实际载荷。AsuStore 根据对齐步长计算 `3214848` 字节的布局容量，并保留实际 IO 长度。当前 `CheckConfig()` 对非 fake provider 要求 `sglang_l1` 的片段长度也按 512 字节对齐。示例中的 `8448` 字节 Indexer 只能通过现有 fake 配置校验。接真实 ASU 时需实测所用模型和 provider 的长度支持。

[Block ID 与布局](ucm/integration/sglang/ucm_direct_store_adapter.py#L327) · [ASU key](ucm/store/asu/cc/asu_store.cc#L99) · [ASU 对齐和校验](ucm/store/asu/cc/asu_store.cc#L657) · [ASU offset](ucm/store/asu/cc/asu_store.cc#L856)

### 2.2 与 KvClient Linker 的远端 offset 对比

沿用 78 层、CP=2 的例子，模型层号从 `0` 开始。CP1 持有模型层 `39–77`，本地 shard 下标等于模型层号减去首个持有层号 `39`。因此模型层 `39` 对应 shard `0`，模型层 `42` 对应 shard `42 − 39 = 3`。两种方案都在各自的 ASU 对象内把 KV 放在 Indexer 前面。表中偏移单位是字节。

| 对比项 | KvClient Linker 参考方案 | UCM Linker + AsuStore 方案 |
| --- | --- | --- |
| 页 `A` 的 ASU key | CP0 和 CP1 共用 `A`，对象包含全部 78 层 | CP0 用 `A_cp0`，CP1 用 `A_cp1`，每个对象包含本 rank 的 39 层 |
| Linker 和 Adapter 使用的映射 | KvClient Linker 的 `_storage_offsets[(pool, layer_id)]` 记录片段在整个对象内的字节偏移 | Adapter 的 `shards_by_layer` 记录模型层号对应的本地 shard 下标，层 `39` 对应 shard `0` |
| PUT 和 GET 如何得到远端 offset | KvClient Linker 按池和模型层号查表，将 offset 填入 IO 描述符 | Adapter 把本地 shard 下标随地址行交给 AsuStore，`BuildSglangL1TensorOffsets()` 按对象的本地 shard 数和片段对齐步长计算 |
| 层 `39` 的 KV offset | `39 × 73728 = 2875392` | `0 × 73728 = 0` |
| 层 `39` 的 Indexer offset | `78 × 73728 + 39 × 8704 = 6090240` | `39 × 73728 + 0 × 8704 = 2875392` |
| 层 `42` 的 Indexer offset | `78 × 73728 + 42 × 8704 = 6116352` | `39 × 73728 + 3 × 8704 = 2901504` |

实际 IO 长度在两种方案中相同。KV 为 `73728` 字节，Indexer 为 `8448` 字节，`8704` 只用于计算 Indexer 在对象内的步长。 [KvClient 参考方案的全局 offset](../../1_sglang/sglang_zy/sglang/kv_client_dsa_cache_layer_split_design.md#L123) · [UCM Adapter 的 shard 映射](ucm/integration/sglang/ucm_direct_store_adapter.py#L654) · [AsuStore 的对象内 offset](ucm/store/asu/cc/asu_store.cc#L856)

## 3. 普通 PUT、逐层 PUT 与 EXISTS

以下时序沿用 78 层、CP=2 的例子。CP0 持有层 `0–38`，CP1 持有层 `39–77`。两个 AsuStore 是各 rank 的实例，可以连接同一个 ASU 服务。图中的分片发布是本设计要求的行为，provider 验证见第 3.4 节。

### 3.1 普通 PUT

缓存树保护要卸载的节点和源 slots。每个有持有层的 CP rank 由本 attention TP 组的写入 owner 提交本地分片。Linker 按本地层和页生成地址行，AsuStore 对每个 shard 生成 KV 和 Indexer 两个条目。单页 `A` 在每个 rank 上各提交 39 个本地 shard，共 78 个数据条目。

```mermaid
sequenceDiagram
    participant W as 各 rank 的 SGLang 缓存树和 Wrapper
    participant U0 as CP0 Linker 和 Adapter
    participant U1 as CP1 Linker 和 Adapter
    participant S0 as CP0 AsuStore
    participant S1 as CP1 AsuStore
    participant K as KvClient 和 ASU

    W->>W: 接纳逻辑页 A 的卸载并保护本地源 slots
    par CP0 写模型层 0–38
        W->>U0: offload(A, CP0 源 slots)
        U0->>U0: 记录就绪事件并入队，后台按本地层准备地址
        U0->>S0: Dump(block_id, shard 0–38, 地址行)
        S0->>K: StoreAsync(A_cp0, KV 和 Indexer 的本地 offset)
        K-->>S0: 返回 TaskId
        U0->>S0: 卸载线程直接 Wait
        K->>K: A_cp0 的必需区间写齐后发布
        S0-->>U0: 返回本地任务结果
        U0-->>W: 按接纳顺序上报本 rank 完成结果
    and CP1 写模型层 39–77
        W->>U1: offload(A, CP1 源 slots)
        U1->>U1: 记录就绪事件并入队，后台按本地层准备地址
        U1->>S1: Dump(block_id, shard 0–38, 地址行)
        S1->>K: StoreAsync(A_cp1, KV 和 Indexer 的本地 offset)
        K-->>S1: 返回 TaskId
        U1->>S1: 卸载线程直接 Wait
        K->>K: A_cp1 的必需区间写齐后发布
        S1-->>U1: 返回本地任务结果
        U1-->>W: 按接纳顺序上报本 rank 完成结果
    end
    W->>W: 对完成数和逐项成功标记做跨 rank MIN
    W->>W: commit_completed_offloads() 更新节点并解锁
```

拆层的普通 PUT 由本地卸载线程提交当前节点，直接 `Wait()` 收齐该节点的 Store 任务结果，再处理下一个节点。两个 rank 独立执行。Wrapper 按接纳顺序消费结果。任一 rank 写失败，本次节点卸载汇总为失败。已经完整发布的分片仍由 ASU 按 key 查询。 [当前普通 PUT 入口](ucm/integration/sglang/ucm_direct_linker.py#L972) · [树侧卸载确认](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L751)

### 3.2 逐层 PUT

复用 `UcmLayerWiseLinker` 的 `begin_layerwise_save()`、DSA setter 和 `put_wait_queue`。Scheduler 选择本轮填满且待保存的逻辑页，在本 rank 建保存计划并保护源页。预期层由本地 bundle 推导。两个 rank 的 `save_index` 各自用于查本地计划，跨 rank 通过共同的批次顺序对齐结果。

```mermaid
sequenceDiagram
    participant S as CP1 Scheduler
    participant F as CP1 TP worker 和 DSA pool
    participant L as UcmLayerWiseLinker
    participant O as 卸载线程和 Adapter
    participant T as PUT 等待线程
    participant A as AsuStore 和 KvClient

    S->>L: begin_layerwise_save(本批页 key 和源 slots)
    L->>L: 保护源页，预期层为 39–77
    L-->>S: 返回本地 save_index
    S->>F: 前向绑定 saver 的 consumer_index
    par 前向继续计算
        loop 每个本地持有层
            F->>F: 提交本层 Indexer 和常驻 KV 写入
            F->>L: setter 调用 save_layer(layer_id)
            L-->>O: 记录 GPU 事件，入 _offload_queue
        end
        F-->>S: 退出前向并解绑 saver
        S->>L: finish_forward(save_index, success)
    and 卸载线程提交就绪层
        O->>O: 按批准备页 key 和地址布局，检查本层 GPU 事件
        O->>A: 提交模型层 39 对应的 A_cp1 shard 0
        A-->>O: 返回 Store 任务句柄
        O-->>T: 把已提交任务交给 put_wait_queue
        O->>O: 继续提交模型层 40 等已就绪层
    and 等待线程收割任务
        T->>A: 直接 Wait 本层任务并消费结果
        A-->>T: 返回本层两池的写入结果
        T->>L: 登记层结果并减少 outstanding
    end
    L->>L: 前向退出且已提交 IO 收尾后完成本地回执
    L-->>S: 本地批次回执，供跨 rank 汇总
```

CP0 走相同流程，只为模型层 `0–38` 提交 `A_cp0`。非持有层 setter 也可能执行，只有写入 owner 为实际写入常驻 buffer 的本地层排队。某层的 Wait 可以与下一层前向及提交重叠。全部预期层都已入队且写入成功、前向成功，批次回执才成功。

树侧调用 `offload()` 时，对已经登记逐层保存的页按页 key 查找回执，并将 `_NodeAck` 放进卸载队列。ACK 可以先于回执完成到达。卸载线程保留待确认项，按接纳顺序发布结果。Wrapper 汇总 ACK 后更新节点并解锁。源页 pin 在保存回执跨 rank 确认且 IO 已结束后释放。 [UCM 逐层 PUT 设计](docs/source/developer-guide/sglang_ucm_layerwise_put_design.md) · [逐层提交和等待](ucm/integration/sglang/ucm_direct_linker.py#L1320) · [树侧 ACK 入队](ucm/integration/sglang/ucm_direct_linker.py#L1398)

### 3.3 EXISTS

EXISTS 从前缀匹配发起。每个有持有层的 CP rank 查询自己的分片 key。AsuStore 返回连续命中前缀中最后一个命中页的下标，Adapter 再把结果换算为可恢复的页边界。

```mermaid
sequenceDiagram
    participant W as 各 rank 的 SGLang Wrapper
    participant U0 as CP0 Linker 和 Adapter
    participant U1 as CP1 Linker 和 Adapter
    participant S0 as CP0 AsuStore
    participant S1 as CP1 AsuStore
    participant A as KvClient 和 ASU

    W->>W: 匹配设备前缀，生成剩余逻辑页 key
    par 查询 CP0 自己的分片
        W->>U0: lookup(rid, 逻辑页 A)
        U0->>S0: LookupOnPrefix(CP0 block_id)
        S0->>A: QueryAsync(A_cp0) 并 Wait
        A-->>S0: 返回 A_cp0 是否已完整发布
        S0-->>U0: 返回最后命中页下标
        U0-->>W: CP0 的可恢复页边界
    and 查询 CP1 自己的分片
        W->>U1: lookup(rid, 逻辑页 A)
        U1->>S1: LookupOnPrefix(CP1 block_id)
        S1->>A: QueryAsync(A_cp1) 并 Wait
        A-->>S1: 返回 A_cp1 是否已完整发布
        S1-->>U1: 返回最后命中页下标
        U1-->>W: CP1 的可恢复页边界
    end
    W->>W: 对页边界 mask 做 MIN，取最长共同前缀
    alt 两个分片均已发布
        W->>W: 登记外部 hit marker，供 load_back() 使用
    else 任一 rank 缺分片
        W->>W: 保留设备命中，A 走重新计算
    end
```

例如 CP0 的 `A_cp0` 写齐，返回下标 `0`，CP1 的 `A_cp1` 仍缺 Indexer，返回 `-1`。取交集后 A 无外部命中。查询多页时，如果 CP0 命中 `A、B、C`，CP1 只命中 `A`，本轮只加载 `A`。批次回执与分片查询有各自的粒度。同批中页 P 写齐而 Q 单片失败，P 的分片仍可独立发布。 [Adapter 前缀查询](ucm/integration/sglang/ucm_direct_store_adapter.py#L574) · [AsuStore 前缀查询](ucm/store/asu/cc/asu_store.cc#L365) · [SGLang 命中边界汇总](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L433)

### 3.4 AsuStore 分片发布契约

对每个拆层 key，AsuStore 的 lookup 只能在本地 `N` 层的全部 KV 和 Indexer 可读取后返回 hit。一页涉及的普通 PUT 和逐层 PUT 都受这个条件约束。`Wait()` 返回成功表示对应任务完成，分片完整性要按页汇总多个任务或条目的结果。

`QueryAsync(keys)` 提供 key 级 EXISTS。原有 fake provider 按文件存在返回结果，读取短缺区间时会补零。只查 EXISTS、检查文件长度或等待某个 rank 的一条任务结束，都无法判定中间片段已写齐。进程内的保存回执也无法为另一个 worker 或重启后的查询提供完整性保证。

AsuStore 将本地层数和片段长度传给 fake provider。每个 provider 实例将同一 key 的未发布区间写入私有暂存文件，记录实际写齐的 offset。所有必需区间写齐后原子归档到稳定 key，查询和读取使用已归档文件。其他 worker 可以直接查询归档对象。当前拆层适配使用单节点 fake provider，接入真实 ASU provider 时需要验证其发布及淘汰契约。

[ASU 提交与等待](ucm/store/asu/cc/asu_store.cc#L528) · [ASU 查询](ucm/store/asu/cc/asu_store.cc#L923) · [KvClient 接口](kv_semantics/include/kv_client.h#L38) · [fake 读写和 EXISTS](kv_semantics/src/trans_provider/fake/fake_trans_provider.cc#L386)

## 4. 逐层 GET 与 CP 广播

### 4.1 接纳请求并启动加载批次

Wrapper 根据外部命中分配本地目标 slots，确定实际采用的前缀范围并保护相应节点。各 rank 使用同一组逻辑页 key，目标 slots 可以不同。一轮选中的多个请求在本 rank 共用一个加载批次。

```mermaid
sequenceDiagram
    participant S as 本 rank Scheduler
    participant W as 缓存树和 Wrapper
    participant A as 设备页分配器
    participant L as UcmDirectLinker
    participant C as LayerWiseLoadCounter
    participant Q as _load_queue

    loop 本轮每个外部命中请求
        S->>W: load_back(req)
        W->>A: 为共同命中的前缀分配本地目标 slots
        A-->>W: 返回目标 slots
        W->>W: 确认可用前缀范围并保护节点
        W->>L: load(rid, 页 key 和目标 slots)
        L->>L: 展开 KV 和 Indexer，暂存在 _pending_loads
        W->>W: 记录 rid 对应的节点锁
    end
    S->>W: 为本轮 batch 启动加载
    W->>L: start_layer_wise_loading()
    L->>C: update_producer() 建立本批逐层 Future
    C-->>L: 返回本地 counter_index
    L->>L: 记录前序 GPU 准备事件
    L-->>Q: 整批入队，包含 counter_index、请求和事件
    L-->>W: 返回 counter_index
    W-->>S: 返回 counter_index
    S->>S: 设置 batch.hicache_consumer_index
```

Linker 的 `_pending_loads` 保存 IO 参数，Wrapper 的 `pending_loads` 保存节点解锁信息。入队事件用于等待目标索引等前序准备工作。模型通过逐层 Future 等待数据真正可用。 [Wrapper 加载准备](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L476) · [UCM 加载批次](ucm/integration/sglang/ucm_direct_linker.py#L783)

### 4.2 本地 GET 与 owner 广播并行

`_load_worker()` 一次准备本批页 key 和目标行号，然后把本 rank 持有的层逐层异步提交给 Store。每层用自己的任务句柄，后台按模型层号登记。本地层全部提交后，同一个加载线程按层号顺序直接调用 `Wait()`。一层的全部任务成功就立刻通知前向，其余层的 IO 可以继续跑。图中 CP1 先提交模型层 `39–77`，再从层 `39` 开始等。CP0 同时处理自己的层 `0–38`。

```mermaid
sequenceDiagram
    participant L as CP1 加载线程和 Adapter
    participant A as CP1 AsuStore 和 KvClient
    participant C as CP1 LayerWiseLoadCounter
    participant P1 as CP1 TP worker 和 DSA pool
    participant P0 as CP0 DSA pool

    par 后台加载 CP1 的持有层
        L->>L: 出队，等准备事件，按批 prepare_load()
        loop 提交模型层 39–77
            L->>A: Load(A_cp1, 本地 shard 下标, 本批目标地址)
            A->>A: BuildKvBuffers() 计算 offset 和 MR，提交 LoadAsync
            A-->>L: 返回本层任务句柄
            L->>L: 按模型层号记录任务
        end
        loop 按层等待，从模型层 39 开始
            L->>A: Wait(本层任务句柄)
            A-->>L: KV 和 Indexer 已写入常驻 buffer
            L->>C: complete(counter_index, layer_id - start_layer)
        end
    and 前向可先到达模型层 39
        P1->>C: set_consumer(batch.hicache_consumer_index)
        P0->>P0: 进入模型层 39 的 CP 广播
        P1->>C: owner 使用广播源前 wait_until(39)
        C-->>P1: 本层 Future 就绪
        P1->>P0: 从 CP1 常驻 buffer 广播该层 Indexer 和 KV
        Note over P1,P0: 两池各用自己的临时 buffer，沿用现有 collective 顺序
    end
```

#### 后台等待与前向等待的时机

以 CP1 持有的模型层 `40` 为例。它在 ASU 对象 `A_cp1` 中的本地 shard 下标是 `1`。前向选中加载批次后，counter 按 `layer_id - start_layer` 找这一层的 Future。例中 `start_layer = 0`，所以前向等待的是 `wait_until(40)`。

| 到达顺序 | 第 40 层怎么推进 |
| --- | --- |
| 后台先完成 | 前向还在算更早的层时，CP1 后台就可以调用 `Wait()` 并在层 `40` 的整个 GET 成功后标记 Future 就绪。前向后续调用 `wait_until(40)` 会直接返回 |
| 前向先需要数据 | CP1 在读常驻 buffer 作为广播源之前等待 Future，CP0 可以先进入同一场广播。普通 getter、Indexer 访问和 KV 提前广播都经过 owner 就绪检查。`prefetch_kv_buffer()` 可以在层 `40` 正式计算前触发这次等待 |

后台按层号收结果。如果层 `40` 的 IO 比层 `39` 先完成，后台仍先消费层 `39` 的任务结果，再收层 `40` 的结果并标记其 Future。每层标记就绪时，其他持有层的 GET 可以继续执行。

#### 常驻 buffer 与广播临时 buffer

拆层后，每个 CP rank 都有一层大小的 KV 临时区 `remote_kv_buffer`，Indexer 也在自己的 `LayerSplitIndexKeyCache` 中有一层大小的 `remote_buffer`。两块临时区各自随层复用。以模型层 `40` 为例：

| CP rank | ASU GET | CP 广播 |
| --- | --- | --- |
| CP1，层 `40` 的 owner | 将 KV 和 Indexer 分别写入层 `40` 的常驻 HBM buffer | 从常驻 buffer 拷到各自的临时区，再从临时区发送 |
| CP0 | 只为自己持有的层提交 ASU GET | 用自己的 KV 和 Indexer 临时区接收层 `40` |

进入含外部恢复的批次时，各 rank 一起处理上批的异步广播并失效 KV、Indexer 临时副本。当前未开拆层的 mix 脚本在各 rank 持有完整常驻副本，前向从本地读。

本地持有层全部加载完毕后，Linker 上报本 rank 的加载完成。Wrapper 按跨 rank 共同完成的批次消费 rid 并解锁。counter 在前向消费结束或取消时显式回收，较早完成本地 IO 的 rank 同样要收到批次收尾。若保留全层 Future 数组，建批时把非持有层标记为无本地 IO，避免显式 `finish()` 等待这些层。

[UCM 加载线程](ucm/integration/sglang/ucm_direct_linker.py#L806) · [兼容 counter](ucm/integration/sglang/patch/v0520/layerwise_load_counter.py#L49) · [SGLang 广播源](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/dsa_cache_layer_split.py#L271) · [SGLang 提前广播](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/dsa_cache_layer_split.py#L460)

### 4.3 GET 失败与跨 rank 收尾

例如 CP1 加载第 `39` 层失败时，CP0 可能已进入该层的广播。当前 `_load_worker()` 将失败通知放在排空后。拆层接入时，发现失败就要唤醒本地等待者，并通过独立于当前 collective 的 SGLang worker 故障路径触发 CP 通信终止或 worker 组退出。

```mermaid
sequenceDiagram
    participant L as CP1 加载线程
    participant C as CP1 LayerWiseLoadCounter
    participant G as SGLang worker 故障通道
    participant P as CP0 和 CP1 前向
    participant W as SGLang 缓存树

    Note over P: CP0 可能已进入模型层 39 的广播
    L->>C: fail(counter_index, error)
    C-->>P: CP1 等待本层的 Future 收到异常
    par 退出当前 CP 前向
        L->>G: 报告该批 GET 失败
        G-->>P: 中止通信或触发 worker 组退出
    and 收尾已提交的 IO
        L->>L: 排空已提交的 GET，确认目标显存可安全回收
    end
    L-->>W: 将已排空的批次交给故障清理
    W->>W: 清除失败映射，解除节点保护并释放 slots
```

图中展示进程内清理路径。使用终止 worker 组的路径时，由进程退出及重启完成状态回收。目标 SGLang 构建的故障通道需要接通后做故障注入验证。

### 4.4 IO 超时与显存保护

每个已提交的 TaskId 由负责该任务的线程直接调用一次 `Wait()`。当前 KvClient 的 `Wait()` 在超时时也消耗 TaskId，此时底层 IO 仍可能在运行。收到超时后，停止向受影响的客户端提交新任务，报告本批失败，GET 同时触发第 4.3 节的 CP 故障处理。保留 GET 目标 slots、PUT 源页 pin 和相关 MR，直到客户端及传输层排空并确认显存访问结束。若当前 provider 无法提供进程内的安全排空保证，走 worker 组退出路径。reset 和 close 同样在 IO 收尾后释放资源。

[KvClient Wait 接口](kv_semantics/include/kv_client.h#L59) · [TaskId 消费](kv_semantics/src/client/task/task_manager.cc#L110) · [Wait 超时实现](kv_semantics/src/client/task/task_manager.cc#L370)

## 5. 实现与验收

| 顺序 | 实现 | 验收 |
| --- | --- | --- |
| 1 | SGLang 设备池组装、UCM 本地层 bundle 和 Adapter 布局身份 | CP=2 时 CP0 和 CP1 各注册 39 层的 KV 与 Indexer，只有各自的持有层产生描述符。CP1 模型层 39 对应 shard 0。覆盖不能整除的层数和空分片 |
| 2 | AsuStore 本地分片 key、offset 和可见性 | 拦截提交条目，验证两个 rank 生成不同 key，两个 key 的本地 shard 都从 0 起。延迟一层、只写 KV、单片失败、重试、淘汰与跨进程查询都符合发布契约 |
| 3 | 普通 PUT、lookup 和逐层 GET | 用只提供提交和 Wait 的 Store mock 验证普通 PUT 直接等结果、GET 先提交全部本地层再逐层等待。至少一个 rank 缺分片时返回 miss。写齐后换一组 slots 读回并逐层比对 KV 与 Indexer。延迟 owner GET 覆盖普通访问、KV 提前广播和临时副本切换 |
| 4 | 逐层 PUT、异常与生命周期 | 延迟某个本地 Wait，后续层仍能提交。注入广播对侧已进入时的 GET 失败和超时，验证先发出 CP 退出信号，排空后才释放资源。覆盖 reset/close、异步任务收尾和 CP=1 回归 |

同一份用例先在 fake 环境验证描述符和数据，再在目标 ASU provider 与 Mooncake PD prefill 环境验证可见性、对齐和前向。现阶段依据当前本地源码核对，目标 provider 的发布契约及多卡故障退出仍待实测。

[ASU 单测](ucm/store/test/case/asu/asu_store_test.cc) · [UCM GET worker 单测](test/test_sglang_load_workers.py) · [UCM 逐层 PUT 单测](test/test_sglang_layerwise_put.py)
