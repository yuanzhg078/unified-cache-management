# SGLang HiCache L3 通过 ASUStore 接入 PyNDS

目标是在 SGLang v1.0.1 上，让 DeepSeek-V4.1-Flash 和 GLM-5.3 通过 HiCache 将主机缓存页写入 NDS，在后续请求命中时读回。改动限定在 UCM 仓内。下文描述当前代码路径，两个模型仍需在目标硬件验证。

## 1. 接入位置

SGLang 负责 L1（GPU）和 L2（主机内存）之间的搬运、淘汰和预取。UCM 在 L2 和 L3 之间传递页面。ASUStore 继续使用 [kv_client.h](kv_semantics/include/kv_client.h) 定义的 `kv::KvClient` 接口，通过配置选择客户端实现。

```mermaid
flowchart TD
    H["SGLang HiCache · 调度主机页"] --> U["UnifiedCacheStore · 实现 HiCacheStorage"]
    U --> C["SglangUcmConnector · 生成 Key、解析页地址、选择 Store"]
    C --> P["UcmPipelineStore · ASU"]
    P --> A["ASUStore · 组装查询和读写任务"]
    A -->|默认| K["原生 KvClient 和原有传输路径"]
    A -->|asu_client_backend = pynds| N["PyNdsKvClient · libucm_pynds.so"]
    N --> W["NDS C++ Wrapper · libndskv.so"]
    W --> S["libndsclient.so → NDS"]
```

[ASUStore](ucm/store/asu/cc/asu_store.cc) 通过 `AcquireClient()` 管理进程内共享的客户端。第一个 Store 按 `asu_client_backend` 创建客户端，后续 Store 通过 `sharedClient.lock()` 复用该客户端，各自保留自己的 NSID。同一进程中同时使用的 Store 必须选择同一种后端。最后一个 Store 释放后，ASUStore 调用 `Shutdown()` 并销毁客户端。

首次使用 PyNDS 时，ASUStore 加载同目录的 `libucm_pynds.so`，调用 `CreatePyNdsKvClient()` 创建客户端。客户端销毁时会停止工作线程。NDS SDK 重连仍会访问原始内存，因此进程内保留一份槽位配置、注册表和已注册的内存。只有页面小于槽位时才分配补零缓冲区。重新挂载相同配置和内存时，新客户端复用 SDK 注册，无需再次调用 `initMulti()`。修改 `nds_wrapper.conf` 后需重启 Worker。

## 2. 启动时如何注册多个内存池

HiCache 先提供主池，再逐个提供附属池。第一个回调发生时，UCM 还拿不到全部主机地址。因此连接器先记录池对象，等 SGLang 通知注册结束后再创建 Store。各池可位于不连续的内存区域，进程内通过一次 `NDS::initMulti` 注册完整的内存区域表（MR）。

```mermaid
sequenceDiagram
    participant H as SGLang HiCache
    participant U as UnifiedCacheStore
    participant C as SglangUcmConnector
    participant A as ASUStore
    participant P as PyNdsKvClient
    participant N as NDS Wrapper
    H->>U: register_mem_pool_host(主池)
    U->>C: from_hicache，读取 YAML，记录主池
    loop 每个附属池
        H->>U: register_mem_host_pool_v2(pool, name)
        U->>C: register_pool_v2，记录池名和对象
    end
    H->>U: on_host_pools_registered()
    U->>C: 汇总主机地址、页长和 NSID
    C->>C: 首次建链前等待 tp_rank × 1.5 秒
    loop 每个物理组件
        C->>A: 经 UcmPipelineStore 创建 Store，传入完整 MR 表
        A->>P: Init + RegisterRegions
        alt 首次注册
            P->>N: initMulti(地址数组, 长度数组, 配置路径)
            N-->>P: 初始化结果
            P->>P: 启动查询线程和数据线程
        else 后续 Store
            P->>P: 比对配置和 MR 表，复用已注册区域
        end
        P-->>A: 返回区域句柄
    end
```

[UnifiedCacheStore](ucm/integration/sglang/unifiedcache_store.py) 忽略 V2 回调中重复出现的 `kv` 主池。[PyNdsPools.prepare](ucm/integration/sglang/pynds.py) 从物理池生成两类信息。

| 信息 | 生成方式 | 用途 |
| --- | --- | --- |
| 进程共享的 MR 表 | 通过 `get_hybrid_pool_buffer()` 或 `kv_buffer` 取得 CPU 张量，按基址和长度去重、排序，检查连续性、4096 字节基址对齐和区域重叠 | 注册整个缓冲区，后续读写复用其句柄 |
| 每个组件的存储配置 | 通过 `get_page_buffer_meta()` 取得单页字节数，从 `kv_ns_ids` 查 NSID，将 `tensor_size`、`shard_size`、`block_size` 设为该页长度 | 为每个组件创建固定页长的 Store，向共享客户端提供全部 NSID 和页长 |

**一个 Store 负责一个物理组件，多个 Store 共享同一个进程内客户端。** 增加内存池不会为每个池单独初始化 NDS。若存在短页，客户端还会把一块共享中转区加入首次注册的地址数组。

## 3. 一页数据如何对应到存储对象

| 模型与布局 | 主池接口 V1 | 附属池接口 V2 |
| --- | --- | --- |
| DeepSeek-V4.1-Flash，示例 CUDA 配置 | `kv` 只提供逻辑索引，没有数据缓冲区，不创建主池 Store。V1 读写直接返回成功 | C1、C2 及各自的 Indexer 与 SWA 分池存储 |
| GLM-5.3，独立 Indexer 配置 | 主池持有 KV 数据，按页读写 | Indexer 独立读写，页跨度优先采用 `storage_page_span` |

以 DeepSeek 同一逻辑页的 C1 KV 和 C1 Indexer 为例。SGLang 给出相同的逻辑页哈希 `h`。两个池使用各自的主机缓冲区，即使索引相同，解析出的地址也不同。

| 输入池 | UCM 编码前的物理 Key（省略公共后缀） | 数据来源 | 路由 |
| --- | --- | --- | --- |
| C1 KV | `h…__pool_deepseek_v4_c1__component_0` | C1 池的页地址和长度 | `kv_ns_ids.deepseek_v4_c1` |
| C1 Indexer | `h…__pool_deepseek_v4_c1_indexer__component_0` | Indexer 池的页地址和长度 | `kv_ns_ids.deepseek_v4_c1_indexer` |

[连接器](ucm/integration/sglang/ucm_connector.py) 沿用 UCM 的 Key 生成规则。主池使用原有模型和并行后缀，附属池通过 `_component_key()` 加入池名、组件编号和按副本策略选用的 TP 信息。UCM 将物理 Key 编码为 16 字节摘要，不加 PyNDS 专属后缀。[PyNdsKvClient](ucm/store/asu/pynds/pynds_kv_client.cc) 将摘要前 8 字节和接下来的 2 字节按小端解析为 NDS 的低 64 位和高 16 位，交给 Wrapper 处理 `key_scatter`。查询、写入和回读使用同一映射。

Key 区分对象，NSID 选择存储空间和槽位大小。当前适配要求同一 NSID 内逻辑页长一致。每个 V2 附属池的一页必须是一个连续区间。拆分 MLA 主池则用同一个主池 Key，按元数据顺序映射到 `kv.0`、`kv.1` 等不同 NSID，所有组件都命中才算该页可用。

## 4. 一次冷写和后续请求的回读

下图跟踪 DeepSeek 的一个 C1 组件。其他必需池走相同的存储接口，HiCache 根据各池的结果决定能复用多少页。

```mermaid
sequenceDiagram
    participant H as HiCache
    participant C as UCM 连接器
    participant A as AsuStore
    participant P as PyNdsKvClient
    participant N as NDS
    Note over H,N: 首次请求，主机页已有数据
    H->>C: batch_set_v2(池名, 页哈希, 源页索引)
    C->>A: dump_data(物理 Key, 源页地址)
    A->>P: StoreAsync(NSID, KVBuffer)
    P-->>A: 任务 ID
    P->>N: batchPut
    N-->>P: 写入结果
    A-->>C: Wait 返回完成状态
    C-->>H: 各池写入结果
    Note over H,N: 后续请求，相同前缀在本地未命中
    H->>C: batch_exists_v2(页哈希, 各池命中策略)
    C->>A: lookup_on_prefix 或 lookup
    A->>P: QueryAsync
    alt 连续前缀
        P->>N: isExists
        N-->>P: 连续命中页数
    else 逐页查询（SWA）
        P->>N: isExistsBitmap
        N-->>P: 逐页命中位图
    end
    P-->>A: 查询结果
    A-->>C: 连续前缀边界或逐页命中结果
    C-->>H: 各池共同可恢复的前缀
    opt 存在可恢复前缀且 HiCache 决定预取
        H->>C: batch_get_v2(池名, 页哈希, 目标页索引)
        C->>A: load_data(物理 Key, 目标页地址)
        A->>P: LoadAsync(NSID, KVBuffer)
        P-->>A: 任务 ID
        P->>N: batchGet
        N-->>P: 读取结果
        A-->>C: Wait 返回完成状态
        C-->>H: 各池读回结果
    end
```

### 4.1 首次请求完成计算，HiCache 备份主机页

1. SGLang 按写策略将 GPU 页搬到主机池。备份线程选择本 Rank 负责的池，先通过 `batch_set_v2` 写附属池，再按主池备份策略调用 `batch_set_v1`。DeepSeek 的物理数据在 V2 路径写入。
2. 连接器从每个 `PoolTransfer` 取出池名、逻辑 Key 列表和 `host_indices`。它根据池名找到 Store，调用该池的 `get_page_buffer_meta(host_indices)`，校验页数、地址和长度。C1 KV 与 Indexer 分别提交，无需拼接成一块内存。
3. [UcmPipelineStore.dump_data](ucm/store/pipeline/connector.py) 进入 `AsuStore::Dump`。`BuildKvBuffers` 用主机页地址和长度找到已注册的 MR 句柄，将 Key、地址、长度和句柄装入 `KVBuffer`，调用 `StoreAsync`，取得任务 ID。
4. 数据线程校验地址范围后调用 `NDS::batchPut`。连接器通过 `store.wait(task)` 等待完成，再把各池的结果返回 HiCache。提交成功只代表任务已入队。各池独立写入，某个池失败时其他池可能已写入，后续查询必须检查所有必需池。

### 4.2 后续请求查询可恢复的最长前缀

SGLang 根据 Token、前序哈希和页大小生成逻辑页哈希，调用 `batch_exists_v2`。GLM 先用主池的连续命中长度限定查询范围。DeepSeek 的逻辑主池不存数据，全部候选页都要交由附属池判断。

连接器按池生成 Key，经 `ASUStore → QueryAsync` 提交查询。PyNDS 客户端按查询模式选择接口，查询线程与数据线程分开运行。

- DeepSeek 的 C1、C2 及各自的 Indexer，以及 GLM-5.3 的 KV 和独立 Indexer，使用 `lookup_on_prefix()`。客户端调用 `NDS::isExists()` 获取从第一页开始连续命中的页数。
- DeepSeek 的 SWA 使用 `lookup()`。客户端调用 `NDS::isExistsBitmap()` 获取逐页命中位图，连接器据此判断每个候选终点的滑动窗口是否完整。

连接器对各池允许的前缀终点取交集。

假设请求有三页，SWA 只要求恢复终点处最后一页，其他必需池的命中结果如下。

| 池 | 第 1 页 | 第 2 页 | 第 3 页 | 可恢复的前缀长度（页） |
| --- | --- | --- | --- | --- |
| C1、C2 及各自的 Indexer，均要求连续命中 | 命中 | 命中 | 命中 | 1、2、3 |
| SWA，只检查末尾一页 | 命中 | 缺失 | 命中 | 1、3 |
| 各池交集 | | | | 1、3 |

此时可恢复 3 页。若 C1 Indexer 第 3 页也缺失，它的连续前缀只剩 1、2 页，与 SWA 的候选终点取交集后只能恢复 **1 页**。这也是不能直接取各池最大命中长度的最小值的原因。UCM 通过 `PoolTransferResult` 返回最长前缀、各池命中边界和所有可恢复终点，由 SGLang 协调各 Rank 的恢复长度。

### 4.3 命中后读回 L2，再由 SGLang 加载到 L1

1. HiCache 为选定的前缀安排目标主机页。每批先调用 `batch_get_v1`，再用 `batch_get_v2` 读取共享主池索引的附属池。批次实际完成页数取这些池的最小值。主批次完整完成后，才读取 SWA 等使用独立索引的尾部池。
2. 连接器按写入时的规则重建 Key 和 NSID，用**本次分配的目标页地址**调用 `load_data → AsuStore::Load → LoadAsync → NDS::batchGet`。主机地址只在当前 Worker 内用于传输，不参与 Key 生成。
3. 连接器等待数据任务完成，返回逐池读回结果。HiCache 根据实际完成情况确认可用页，并负责把需要的页从主机搬回 GPU。位图命中本身不能证明数据已经读回。

### 4.4 直接读写和短页处理

| 逻辑页与 NDS 槽位的关系 | 写入 | 回读 |
| --- | --- | --- |
| 页长等于槽位 | `batchPut` 直接使用已注册的主机页地址 | `batchGet` 直接写入目标主机页 |
| 页长小于槽位 | 逐页复制到共享中转区，尾部补零后写入完整槽位 | 先读完整槽位，再复制有效字节到目标页 |
| 页长大于槽位 | 初始化时拒绝该配置 | 无法进入读写阶段 |

中转区按需要补齐的最大槽位分配，由单个数据线程复用。这样可以避免 Wrapper 补齐时读写相邻主机页。只有等长路径省去了 UCM 层的 CPU 数据拷贝。
