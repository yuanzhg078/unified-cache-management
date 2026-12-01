# SGLang UCM Linker 接入 DSA Cache Layer Split

## 1. 范围与首版选择

在 SGLang DSA 的 Mooncake PD prefill、interleave CP、PP=1 路径上，UCM 通过现有 dynamic linker 将每个 CP rank 持有的 MLA KV 和 Indexer 写入 ASU，并按层读回。运行时以设备池的 `layer_shard_enabled` 和实际持有范围选择布局。CP=1 使用完整副本路径。Mooncake 负责 prefill 到 decode 的 PD 传输，AsuStore 负责外部前缀缓存读写。

**同一逻辑页使用一个 ASU key，所有 CP rank 共写一个全层对象。** 拆层时每个 rank 只访问自己持有的层。完整副本模式使用相同的对象，可以和拆层模式互相复用缓存。两种模式需要使用同一 ASU 节点和 namespace，以及相同的模型、页大小和片段布局。方案覆盖 eager prefill、普通 PUT、逐层 PUT、EXISTS 和逐层 GET，要求各层都有 KV 和 Indexer 且片段长度固定。带 MTP draft buffer 的布局需要单独定义层归属和远端格式。

UCM 沿用 SGLang 的层归属、设备缓存与广播时序，并采用原生 KvClient 的全局 offset 布局。Adapter 用本地地址行定位显存，用模型层号定位 ASU 对象里的 shard。`sglang_asu_mix.sh` 使用 `--disaggregation-mode null`，可用于完整副本回归。拆层验收使用 Mooncake PD prefill 和包含 layer split pool 的 SGLang 构建。 [参考设计](../../1_sglang/sglang_zy/sglang/kv_client_dsa_cache_layer_split_design.md) · [混部脚本](examples/sglang_asu_mix.sh) · [单机 PD 脚本](examples/sglang_asu_pd_single_node.sh)

使用独立脚本启动拆层 prefill worker。

```bash
UCM_DSA_CACHE_LAYER_SPLIT=1 bash examples/sglang_asu_pd_prefill.sh
```

脚本在拆层模式下使用 `--disaggregation-mode prefill`、`--disaggregation-transfer-backend mooncake`、`--enable-dsa-cache-layer-split` 和 `--disable-prefill-cuda-graph`。可通过 `PYTHON_BIN` 指定安装了拆层 SGLang 的 Python。端到端生成还需要独立的 PD decode worker 和 router。首版使用示例 YAML 中的单节点 fake ASU，运行前需重新构建 UCM 原生库。

混部模式可验证完整副本下的 UCM PUT、EXISTS 和 GET。真实拆层需要验证 HBM 层归属、owner 读取和 CP 广播。参考 SGLang 分支会在 `null` 或 `decode` 模式下拒绝开启拆层。Prefill 与 decode 可以部署在同一台机器的独立 worker 上。Mooncake 处理两类 worker 之间的 KV 传输，ASU 仍用于外部前缀缓存。 [SGLang 拆层参数校验](../../1_sglang/sglang_zy/sglang/python/sglang/srt/arg_groups/model_hook.py#L267)

## 2. 从模型层到 ASU 对象

「新增」列描述拆层接入需要补齐的能力。具体函数名以实现为准。

| 模块 | 复用 | 改造现有逻辑 | 新增 |
| --- | --- | --- | --- |
| SGLang DSA 设备池 | `LayerSplitDSATokenToKVPool`、`get_layer_shard_range()` 和 `DevicePoolEntry` 的地址计算 | `_build_dsa_device_pool_group()` 按持有范围选取 KV、Indexer 常驻 buffer，再组装 Entry | 拆层布局的模型层号到紧凑 buffer 下标映射 |
| UCM Linker | `UcmDirectLinker`、`UcmLayerWiseLinker`、bundle 分组、逐层 saver 和批次回执 | 普通 PUT 和逐层 PUT 使用本地 bundle。逐层 GET 按本地层提交，并按模型层号通知 counter | 按持有范围确定本地 IO 层清单。空分片按无 IO 成功参与批次收尾 |
| UCM Adapter | `register_device_pools()` 注册本地地址。普通和逐层 IO 复用 Store 接口 | 共享 block ID 由模型、PP、全层布局和逻辑页 key 生成 | 本地地址行与远端 shard 分别映射。共享对象的 shard 下标取模型层号 |
| AsuStore | `RegisterKVCaches()` 注册本地常驻显存。`BuildSglangL1TensorOffsets()` 按 shard 下标和对象层数算偏移 | Store 使用全层对象大小。每个 rank 的提交仍只包含本地地址 | Fake ASU 按全局偏移直接写共享对象 |
| SGLang 前向和缓存树 | DSA owner 广播、`UnifiedCacheLinkerWrapper` 和现有 attention CP、TP 汇总 | 将逐层等待放到 owner 读广播源之前，按批次结束回收 counter | 外部恢复批次切换时清理广播临时副本。GET 失败时经独立故障通道退出 CP 前向 |

设备池的 `num_layers` 仍表示模型访问 counter 的层数。Entry 的 `layer_mapping` 则记录模型层号到紧凑 buffer 下标的关系。输入 SGLang pool 用零行占位保留模型层索引，组装 Entry 前必须按持有范围裁剪。这样 `buffer_meta` 的行数、行步长和页大小都从实际分配的 tensor 得出。KV 和 Indexer 同层归属，在 Adapter 中合为一个 Store group，地址列沿用 `[Indexer, KV]`。MR 注册沿用 Adapter 到 AsuStore 的链路，覆盖两池实际引用的显存区间。广播临时区由 SGLang pool 持有。

层分配沿用 SGLang 的 `get_layer_shard_range()`，支持非整除情况。若允许某 rank 分到零层，初始化、lookup、load 和 offload 仍保留共同的调度次序。该 rank 跳过 Store 创建、注册和 IO，查询返回全部候选边界，保存和加载以无 IO 成功参加批次汇总。该路径需要显式接入，因为当前 Entry 构造要求至少一个 buffer。

[设备池组装](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L378) · [UCM bundle](ucm/integration/sglang/ucm_direct_linker.py#L346) · [Adapter 设备池注册](ucm/integration/sglang/ucm_direct_store_adapter.py#L251) · [Adapter shard 映射](ucm/integration/sglang/ucm_direct_store_adapter.py#L654) · [ASU MR 注册](ucm/store/asu/cc/asu_store.cc#L445)

### 2.1 共享 key、本地显存地址和远端字节偏移

#### 共享 key 如何生成

Adapter 沿用模型标识、rank 前缀、Store group 和逻辑页 key 的编码结构。前缀保留 PP rank，非 TP 副本池补上 TP rank。CP rank 用于分配本地 IO。拆层时，本地 `store_group` 仍按持有层数生成，Adapter 计算 block ID 时按模型总层数重建组名，与完整副本的组名一致。

```text
身份前缀 = <模型标识>_pp<pp_rank>[_tp<tp_rank>]
组名     = <池名>_<每层片段总字节数>x<层数>
block_id = MD5(UTF-8(身份前缀 + "|" + 组名 + "|" + 逻辑页 key)) 的 16 字节结果
ASU key  = BlockIdHasher(block_id) 的 8 字节结果
```

以 78 层、CP=4 为例，本地组名可以是 `kv_82176x20` 或 `kv_82176x19`，算 key 时统一用 `kv_82176x78`。完整副本直接用自己的 `kv_82176x78`。组名记录每层总字节数和层数。共用 ASU namespace 时，页大小、dtype 和 KV／Indexer 各自的字节数也要一致。旧编码写入的缓存需要重新填充。

AsuStore 直接哈希 `block_id`。`sglang_l1` 决定远端字节偏移。模型标识由模型路径生成。直接运行 `sglang_asu_mix.sh` 时默认模型路径是 `/home/models/GLM-5-FP8`。单机 PD 脚本启动 Prefill 时默认传入 `/home/models/GLM-5.2-W4AFP8`。对照两种模式的缓存时，给两个脚本传入相同的 `MODEL_PATH`，并使用相同的逻辑页、缓存布局和 ASU 节点、namespace、目录。 [身份前缀](ucm/integration/sglang/ucm_direct_store_adapter.py#L353) · [block ID](ucm/integration/sglang/ucm_direct_store_adapter.py#L583) · [ASU key](ucm/store/asu/cc/asu_store.cc#L90) · [mix 脚本](examples/sglang_asu_mix.sh#L6) · [单机 PD 脚本](examples/sglang_asu_pd_single_node.sh#L32)

#### 本地地址与远端偏移如何对应

以 78 层、CP=2 为例。CP0 和 CP1 的本地地址表都从第 `0` 行开始，远端都访问同一个 ASU 对象 `A`。

| CP rank | 持有的全局模型层 | 本地显存地址表行号 | 远端 ASU 对象 | AsuStore 的 `shardIndex` |
| --- | --- | --- | --- | --- |
| CP0 | `0–38` | `0–38` | `A` | `0–38` |
| CP1 | `39–77` | `0–38` | `A` | `39–77` |

- **本地显存。** Adapter 用地址表行号查出当前 rank 的 KV、Indexer 显存指针。系统按连续区间分层时，地址表行号等于全局模型层号减去本 rank 持有的首层号。I/O 描述符的 `KVBuffer.buffer.region.addr` 保存实际指针，PUT 时用作源地址，GET 时用作目标地址。
- **远端 ASU。** Adapter 把从 0 开始的全局模型层号 `layer_id` 传入 Store 的 `shardIndex`。AsuStore 把这个下标换算为从共享对象 `A` 起点算起的字节偏移，填入 `KVBuffer.offset`。公式里的 `N` 是模型总层数，此例为 `78`。

示例中的 KV、Indexer 实际片段长度分别为 `73728`、`8448` 字节，按 512 字节对齐后的远端步长分别为 `73728`、`8704` 字节。

```text
远端 KV 字节偏移      = layer_id × 73728
远端 Indexer 字节偏移 = N × 73728 + layer_id × 8704
```

CP1 读写第 `39` 层时，本地端从地址表第 `0` 行取显存指针，远端用 `shardIndex=39` 计算 KV 偏移 `2875392` 和 Indexer 偏移 `6090240`。完整副本模式下，本地地址表包含所有层，第 `39` 层的地址在第 `39` 行，远端两个字节偏移相同。

每个 rank 都给 ASU 配置相同的 `block_size = 78 × 82176 = 6409728` 字节。AsuStore 根据对齐步长计算 `6429696` 字节的远端布局容量，每次 IO 使用片段的实际字节数。 [本地地址生成](ucm/integration/sglang/ucm_direct_linker.py#L632) · [远端 shard 下标](ucm/integration/sglang/ucm_direct_store_adapter.py#L788) · [远端偏移计算](ucm/store/asu/cc/asu_store.cc#L839) · [本地地址与远端偏移写入描述符](ucm/store/asu/cc/asu_store.cc#L957)

### 2.2 远端对象布局示例

下图用实测的 78 层、CP=4 展示**一个逻辑页在共享 ASU 对象 `A` 里的布局**。四个 rank 都使用 `A` 的同一个 key。每个框把该 rank 的首个全局层号代入公式，算出从 `A` 起点算起的字节偏移。箭头按字节偏移递增。

```mermaid
flowchart TB
    subgraph KV["KV 区，终点 78 × 73,728 = 5,750,784（不含）"]
        direction LR
        K0["CP0 层 0–19<br/>0 × 73,728<br/>= 0"] --> K1["CP1 层 20–39<br/>20 × 73,728<br/>= 1,474,560"]
        K1 --> K2["CP2 层 40–58<br/>40 × 73,728<br/>= 2,949,120"]
        K2 --> K3["CP3 层 59–77<br/>59 × 73,728<br/>= 4,349,952"]
    end
    subgraph IDX["Indexer 区，终点 78 × (73,728 + 8,704) = 6,429,696（不含）"]
        direction LR
        I0["CP0 层 0–19<br/>78 × 73,728<br/>+ 0 × 8,704<br/>= 5,750,784"] --> I1["CP1 层 20–39<br/>78 × 73,728<br/>+ 20 × 8,704<br/>= 5,924,864"]
        I1 --> I2["CP2 层 40–58<br/>78 × 73,728<br/>+ 40 × 8,704<br/>= 6,098,944"]
        I2 --> I3["CP3 层 59–77<br/>78 × 73,728<br/>+ 59 × 8,704<br/>= 6,264,320"]
    end
    KV --> IDX
```

以 CP1 的首个持有层 `20` 为例，本地取地址表第 `0` 行，远端用 `shardIndex=20` 计算两个区间。下表每行的字节区间包含起点，终点不计入当前片段。

| 对象 `A` 内的片段 | 起始字节偏移 | 终点字节偏移 | 字节数 |
| --- | ---: | ---: | ---: |
| 第 20 层 KV | 1,474,560 | 1,548,288 | 73,728 |
| 第 20 层 Indexer | 5,924,864 | 5,933,312 | 8,448 |
| Indexer 对齐填充 | 5,933,312 | 5,933,568 | 256 |

读写第 `20` 层时，两笔 I/O 分别访问对应的 KV 和 Indexer 片段。Indexer 的实际 I/O 长度是 `8,448` 字节，加上 `256` 字节对齐填充后，下一层 Indexer 从 `5,933,568` 开始。图中的 `6,429,696` 字节是对齐后的对象容量，末尾的对齐填充可以不写入 Fake ASU 文件。

## 3. 普通 PUT、逐层 PUT 与 EXISTS

以下时序沿用 78 层、CP=2 的例子。各 rank 使用自己的 AsuStore 实例，通过同一个 Fake ASU 目录和节点 ID 访问页 `A`。

### 3.1 普通 PUT

缓存树保护要卸载的节点和源 slots。每个有持有层的 CP rank 由本 attention TP 组的写入 owner 提交本地持有层的显存源地址和全局层号。AsuStore 按全局层号生成 KV 和 Indexer 的远端偏移。以单页 `A` 为例，每个 rank 各提交 39 层、78 个数据条目。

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
        U0->>S0: Dump(block_id, shardIndex 0–38, CP0 本地显存源地址)
        S0->>K: StoreAsync(A, 层 0–38 的远端字节偏移)
        K-->>S0: 返回 TaskId
        U0->>S0: 卸载线程直接 Wait
        S0-->>U0: 返回本地任务结果
        U0-->>W: 按接纳顺序上报本 rank 完成结果
    and CP1 写模型层 39–77
        W->>U1: offload(A, CP1 源 slots)
        U1->>U1: 记录就绪事件并入队，后台按本地层准备地址
        U1->>S1: Dump(block_id, shardIndex 39–77, CP1 本地显存源地址)
        S1->>K: StoreAsync(A, 层 39–77 的远端字节偏移)
        K-->>S1: 返回 TaskId
        U1->>S1: 卸载线程直接 Wait
        S1-->>U1: 返回本地任务结果
        U1-->>W: 按接纳顺序上报本 rank 完成结果
    end
    W->>W: 对完成数和逐项成功标记做跨 rank MIN
    W->>W: commit_completed_offloads() 更新节点并解锁
```

拆层的普通 PUT 由本地卸载线程提交当前节点，直接 `Wait()` 收齐该节点的 Store 任务结果，再处理下一个节点。Wrapper 按接纳顺序消费各 rank 的结果。任一 rank 写失败，本次节点卸载汇总为失败。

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
        O->>A: Dump(A, shardIndex 39, CP1 本地显存源地址)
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

CP0 走相同流程，从 CP0 的本地显存读取模型层 `0–38`，写到共享对象 `A` 里对应的远端字节偏移。只有写入 owner 为实际写入常驻 buffer 的本地层排队。某层的 Wait 可以与下一层前向及提交重叠。前向和本地全部预期层都成功后，该 rank 的批次回执才成功。

树侧调用 `offload()` 时，对已经登记逐层保存的页按页 key 查找回执，并将 `_NodeAck` 放进卸载队列。ACK 可以先于回执完成到达。卸载线程保留待确认项，按接纳顺序发布结果。Wrapper 汇总 ACK 后更新节点并解锁。源页 pin 在保存回执跨 rank 确认且 IO 已结束后释放。 [UCM 逐层 PUT 设计](docs/source/developer-guide/sglang_ucm_layerwise_put_design.md) · [逐层提交和等待](ucm/integration/sglang/ucm_direct_linker.py#L1320) · [树侧 ACK 入队](ucm/integration/sglang/ucm_direct_linker.py#L1398)

### 3.3 EXISTS

EXISTS 从前缀匹配发起。每个有持有层的 CP rank 查询同一个整页 key。AsuStore 返回连续命中前缀中最后一个命中页的下标，Adapter 再换算为可恢复的页边界。

```mermaid
sequenceDiagram
    participant W as 各 rank 的 SGLang Wrapper
    participant U0 as CP0 Linker 和 Adapter
    participant U1 as CP1 Linker 和 Adapter
    participant S0 as CP0 AsuStore
    participant S1 as CP1 AsuStore
    participant A as KvClient 和 ASU

    W->>W: 匹配设备前缀，生成剩余逻辑页 key
    par CP0 查询共享对象
        W->>U0: lookup(rid, 逻辑页 A)
        U0->>S0: LookupOnPrefix(共享 block_id)
        S0->>A: QueryAsync(A) 并 Wait
        A-->>S0: 返回对象 A 是否存在
        S0-->>U0: 返回最后命中页下标
        U0-->>W: CP0 的可恢复页边界
    and CP1 查询共享对象
        W->>U1: lookup(rid, 逻辑页 A)
        U1->>S1: LookupOnPrefix(共享 block_id)
        S1->>A: QueryAsync(A) 并 Wait
        A-->>S1: 返回对象 A 是否存在
        S1-->>U1: 返回最后命中页下标
        U1-->>W: CP1 的可恢复页边界
    end
    W->>W: 对页边界 mask 做 MIN，取最长共同前缀
    alt 两边的查询均命中 A
        W->>W: 登记外部 hit marker，供 load_back() 使用
    else 共同前缀未命中 A
        W->>W: 保留设备命中，A 走重新计算
    end
```

收到查询结果后，SGLang 取共同的可恢复前缀。Fake ASU 按文件是否存在返回结果。比如 CP0 已经创建 `A`，CP1 的层还在写，两个 rank 都可能查到命中。 [SGLang 命中边界汇总](../../1_sglang/sglang_zy/sglang/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L433)

### 3.4 Fake ASU 文件读写

普通 PUT 和逐层 PUT 都按偏移直接写同一个文件。文件创建采用非截断模式，两个 rank 同时打开同一个 key 时，各自负责的偏移区间可以保留。 `Wait()` 返回成功表示对应 IO 任务完成。

文件一经创建，EXISTS 就可能返回命中。PUT 和查询并发时，GET 可能读到还没写入、读回为零的区间。使用 Fake ASU 验证跨模式读回时，先等所有 rank 的 PUT 完成。真实 ASU 接入需要验证多写入者、整页可见性和片段长度支持。

[ASU 提交与等待](ucm/store/asu/cc/asu_store.cc#L544) · [ASU 查询](ucm/store/asu/cc/asu_store.cc#L909) · [KvClient 接口](kv_semantics/include/kv_client.h#L38) · [fake 读写和 EXISTS](kv_semantics/src/trans_provider/fake/fake_trans_provider.cc#L386)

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
            L->>A: Load(A, 全局层号作为 shardIndex, CP1 本地显存目标地址)
            A->>A: BuildKvBuffers() 计算远端字节偏移，绑定本地 MR 并提交 LoadAsync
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

沿用 78 层、CP=2 的例子。CP1 加载模型层 `40` 时，本地目标指针取自地址表第 `1` 行，远端用 `shardIndex=40` 定位共享 ASU 对象 `A` 中的该层。前向选中加载批次后，counter 按 `layer_id - start_layer` 找这一层的 Future。例中 `start_layer = 0`，所以前向等待的是 `wait_until(40)`。

| 到达顺序 | 第 40 层怎么推进 |
| --- | --- |
| 后台先完成 | 前向还在算更早的层时，CP1 后台就可以调用 `Wait()` 并在层 `40` 的整个 GET 成功后标记 Future 就绪。前向后续调用 `wait_until(40)` 会直接返回 |
| 前向先需要数据 | CP1 在读常驻 buffer 作为广播源之前等待 Future，CP0 可以先进入同一场广播。普通 getter、Indexer 访问和 KV 提前广播都经过 owner 就绪检查。`prefetch_kv_buffer()` 可以在层 `40` 正式计算前触发这次等待 |

后台按层号收结果。如果层 `40` 的 IO 比层 `39` 先完成，后台仍先消费层 `39` 的任务结果，再收层 `40` 的结果并标记其 Future。每层标记就绪时，其他持有层的 GET 可以继续执行。

#### 非 owner 的 `wait_until()` 为什么直接返回

SGLang 原生的 KV 和 Indexer getter 调用 `wait_until(layer_id - start_layer)`。UCM 提供的 `DsaLayerSplitLoadCounter` 在查本批 Future 之前先判断层归属。

```python
if threshold not in self.owned_layers:
    return
```

以实测的 **78 层、CP=4** 为例，CP1 持有层 `20–39`，CP2 持有层 `40–58`。如果 CP1 先需要层 `40`，它的 `wait_until(40)` 直接返回，随后用自己的临时 buffer 参加 SGLang 原生广播。CP2 是层 `40` 的 owner，它的 `wait_until(40)` 会等本地 GET 的 Future。Future 就绪后，CP2 才能从常驻 HBM 取数据作为广播源。

UCM 的直接返回只跳过本地 GET 等待。CP1 仍要等 SGLang 广播数据就绪，才能在 attention 中使用层 `40` 的缓存。 [UCM counter](ucm/integration/sglang/dsa_layer_split.py#L73) · [UCM 广播前的等待](ucm/integration/sglang/dsa_layer_split.py#L50) · [SGLang 原生广播](../../1_sglang/sglang_ori/sglang/python/sglang/srt/mem_cache/dsa_cache_layer_split.py#L271)

#### 常驻 buffer 与广播临时 buffer

拆层后，每个 CP rank 都有一层大小的 KV 临时区 `remote_kv_buffer`，Indexer 也在自己的 `LayerSplitIndexKeyCache` 中有一层大小的 `remote_buffer`。两块临时区各自随层复用。下表沿用 **CP=2** 时的模型层 `40`。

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

ASU `Wait()` 返回的错误统一计为失败，包括超时。GET 按本节的加载失败路径处理，普通 PUT 和逐层 PUT 各自按保存失败收尾。 [KvClient Wait 接口](kv_semantics/include/kv_client.h#L59)

## 5. 实现与验收

| 顺序 | 实现 | 验收 |
| --- | --- | --- |
| 1 | 本地设备池和远端层号 | CP=2 时每个 rank 注册 39 层。CP1 模型层 39 使用本地地址行 0 和远端 shard 39。覆盖不能整除的层数和空分片 |
| 2 | 共享 key 与分段写入 | 验证 CP0、CP1 和兼容的完整副本使用相同 key。各 rank 写入不同偏移后，检查同一个文件中各自写入的字节 |
| 3 | 普通 PUT、lookup 和逐层 GET | 验证普通和逐层 PUT 使用相同远端下标，GET 只为本地层发 IO。所有 rank 写完后，开关拆层并逐层比对读回的 KV 和 Indexer。延迟 owner GET 覆盖普通访问、KV 提前广播和临时副本切换 |
| 4 | 逐层 PUT、异常与生命周期 | 延迟某个本地 Wait，后续层仍能提交。注入广播对侧已进入时的 GET 失败，验证先发出 CP 退出信号，排空后才释放资源。覆盖 reset/close、异步任务收尾和 CP=1 回归 |

同一份用例先在 fake 环境验证描述符和数据，再在目标 ASU provider 与 Mooncake PD prefill 环境验证可见性、对齐和前向。现阶段依据当前本地源码核对，目标 provider 的发布契约及多卡故障退出仍待实测。

[ASU 单测](ucm/store/test/case/asu/asu_store_test.cc) · [UCM GET worker 单测](test/test_sglang_load_workers.py) · [UCM 逐层 PUT 单测](test/test_sglang_layerwise_put.py)
