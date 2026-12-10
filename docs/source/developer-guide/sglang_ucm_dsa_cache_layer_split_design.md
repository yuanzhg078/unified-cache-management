# SGLang UCM DSA LayerSplit 适配设计

评审稿，基于 `dev_linker_kvclient_pr_03` 工作区，基线提交为 `18cff1b5`。本地 SGLang 源码核对版本为 `v0.5.21`（`e00930c548`）。

在 Mooncake PD 部署中，SGLang Prefill 按 attention CP rank 拆分 DSA 的常驻 KV 和 Indexer 层。UCM 为每个逻辑页在 ASU 中使用一个全层对象，各 rank 只读写自己持有的层。前缀命中后，持有该层的 rank 等待 GET 完成，再通过 SGLang 的 CP 广播把该层数据提供给其他 rank。Mooncake 继续负责本次请求从 Prefill 到 Decode 的 KV 传输。

## 1. 支持范围与 Linker 行为

| Linker | 写入 ASU | 从 ASU 恢复 |
| --- | --- | --- |
| `UcmDirectLinker` | 缓存树 offload 节点时，提交该 rank 持有的所有层 | `layer_wise` 和 `prefetch` 共用按层读回本地 KV 和 Indexer 的 worker |
| `UcmLayerWiseLinker` | Prefill 前向提交本地层的 KV 和 Indexer 写入后，安排该层 PUT。整节点没有匹配的逐层回执时走普通 PUT | 继承 `UcmDirectLinker` 的 GET 路径 |

首版验收范围为支持 LayerSplit 设备池的 SGLang 构建、Mooncake PD Prefill、interleave CP、eager prefill、ASU pipeline、`PP=1` 和 attention TP size 为 1。UCM 要求 `pool.start_layer=0`、KV 与 Indexer 的每层片段布局一致，且 `mtp_draft_device_pools` 为空。启动参数 `--tensor-parallel-size` 可以大于 1。层归属以 SGLang 实际建出的设备池为准。本地 `e00930c548` 通过 `ready_to_load_host_cache()` 调度逐层 GET。UCM 的整批 `prefetch()` 入口由支持外部 Linker 预取调度的构建调用。

## 2. 设备池与共享页布局

`UcmDirectLinker` 在初始化时读取设备池的 `layer_shard_enabled`。拆层时从 `_owned_local_layer_range()` 取得持有范围，为 KV 和 Indexer 分别创建 `DevicePoolEntry`，只包含本 rank 实际分配的常驻 buffer。两个 Entry 使用相同的 `layer_mapping`，以 KV 页索引作为输入。KV 按 token 行寻址，Indexer 按 page 行寻址。`DevicePoolGroup.num_layers` 记录模型总层数，用于构造 ASU 全层页布局。拆层 counter 按本 rank 的持有层数分配 Future。空分片使用空 Entry 集合。 [当前设备池初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L145) · [池组装](../../../ucm/integration/sglang/dsa_layer_split.py#L12)

`build_device_pool_group()` 先挑出本 rank 的常驻 KV 和 Indexer buffer，再建立逻辑层号到本地 buffer 下标的映射。`_build_pool_bundles()` 将层映射与片段布局一致的两个 Entry 合成一组。`_create_adapter()` 从该 bundle 提取每层 tensor 大小，构造独立的 `DsaSharedLayout(num_layers, tensor_size_list, block_id_group)`，通过 `UcmDirectStoreAdapter.from_config()` 传递。Adapter 注册本地 Store 时使用本地 bundle 名，生成共享 block ID 时使用 `block_id_group`。 [池组装](../../../ucm/integration/sglang/dsa_layer_split.py#L12) · [Adapter 创建](../../../ucm/integration/sglang/ucm_direct_linker.py#L311)

Adapter 为 KV 和 Indexer 复用现有 bundle，保持 `[Indexer, KV]` 列顺序。显存注册和地址表按本地持有层构建，远端 `block_size` 使用模型总层数乘以每层片段字节数之和。对普通 PUT、逐层 PUT 和 GET，Adapter 都用本地行号取地址，并用该行对应的全局模型层号填 `shardIndex`。AsuStore 沿用 `sglang_l1`，对每个片段分别做 512 字节偏移对齐，实际 I/O 长度取片段原始字节数。 [Adapter 任务准备](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L750) · [AsuStore 层内偏移](../../../ucm/store/asu/cc/asu_store.cc#L836)

以 78 层、CP=2、每层 Indexer 为 8,448 字节、KV 为 73,728 字节为例，每层远端步长为 82,432 字节。

| CP rank | 全局层号 | 本地地址行 | 远端 `shardIndex` | 首个 Indexer 片段的偏移 |
| --- | --- | --- | --- | --- |
| CP0 | 0–38 | 0–38 | 0–38 | 0 B |
| CP1 | 39–77 | 0–38 | 39–77 | 3,214,848 B |

两个 rank 的本地 Store 组名都是 `kv_82176x39`，生成 block ID 时都使用全层组名 `kv_82176x78`。78 层、CP=4 时，各 rank 可以有不同的本地组名，block ID 仍使用同一个全层组名。

```text
identity = <规范化的模型路径前缀>-<模型路径 SHA256 前 16 位十六进制字符>_pp0
block_id = MD5(UTF-8(identity + "|" + 全层组名 + "|" + page_key))
```

CP rank 参与本地层归属，所有非空 rank 用同一个 `block_id` 做 EXISTS、PUT 和 GET。兼容的完整副本沿用同样的组名和层偏移。做 ASU 互读时，两侧须使用相同的模型路径、页大小、KV dtype、KV 和 Indexer 各自的片段布局、ASU 路由和 namespace。 [Block ID 前缀](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L349) · [Block ID 生成](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L580)

## 3. Lookup、逐层 GET 与预取

1. **查询共同前缀。** `lookup()` 通过 `_expand()` 和 `_page_transfers()` 将逻辑 KV 页展开为物理传输，再由 Adapter 用全层 key 访问 ASU。空分片返回所有候选边界作为交集的中性值。SGLang Wrapper 汇总 attention CP 和 TP 组的结果。
2. **提交本 rank 的 GET。** SGLang 分配目标 slots。逐层模式用 `load()` 暂存请求，再由 `start_layer_wise_loading()` 创建 counter 批次并入队。预取模式用 `prefetch()` 直接把传输和整批 Future 入队。两种模式都由 `_load_worker()` 等待目标页依赖，调用 `prepare_load()` 准备地址映射，先提交本 rank 所持有的所有层，再按层回收任务。空分片照常接受任务并报告完成。
3. **逐层模式在广播前等本层。** `start_layer_wise_loading()` 把本地批次编号返回给 SGLang，调度器保存到 `hicache_consumer_index`。前向通过继承的 `set_consumer()` 选择该批次。本层 KV 和 Indexer 都读完后，GET worker 调用 `complete(counter_index, layer)`。需要广播时，各 rank 都会经过 `wait_before_broadcast()`。owner 的 `wait_until()` 等本层 GET，其他 rank 的 `wait_until()` 立即返回。各 rank 随后进入同一次原生 CP 广播。
4. **预取模式按批发布。** worker 在本 rank 的所有 GET 收尾后设置 Future。支持预取的 SGLang 版本汇总各 rank 成功状态，再把缓存加入 radix tree。前向随后触发原生 CP 广播。
5. **回收逐层批次。** Counter 只为本 rank 的持有层创建 Future。`complete()` 和 `wait_until()` 都用层号减去持有区间的起始层号来索引列表。例如持有第 39～77 层时，第 39 层对应列表下标 0。GET worker 按持有层顺序标记完成，`wait_until()` 等完最后一个本地层后删除该批 Future，然后继续本层广播。空分片只分配批次编号。对提供 `finish_layer_wise_loading()` 的构建，另行通过该方法报告整批结果。

SGLang 设备池维护 KV 和 Indexer 广播临时缓冲区的层号标记。访问不同层时，设备池重新广播。Indexer 的原生写入路径会使同层的旧标记失效。KV 使用异步广播时，`prefetch_kv_buffer()` 在写临时缓冲区前让广播 stream 等待前向 stream，`_finalize_pending_kv_broadcast()` 在消费结果前设置反向依赖。`set_consumer()` 只更新 consumer index。 [广播包装](../../../ucm/integration/sglang/dsa_layer_split.py#L50) · [批次选择](../../../ucm/integration/sglang/patch/v0520/layerwise_load_counter.py#L27)

拆层的逐层 GET 提交或等待失败时，先让本地等待中的 Future 收到错误，并通知 SGLang supervisor 退出 worker 组，再尝试收齐已提交的任务。这样对端已经进入 CP collective 时也有故障退出路径。参考实现使用 `SIGQUIT`，需在目标 SGLang 部署上验证它能退出整个相关 worker 组。拆层预取失败时，worker 收齐已提交的任务，再通过整批 Future 返回 `False`。目标 slots 的回收以 I/O 停止或 worker 退出为边界。 [当前 GET worker](../../../ucm/integration/sglang/ucm_direct_linker.py#L872) · [兼容 counter](../../../ucm/integration/sglang/patch/v0520/layerwise_load_counter.py#L9)

## 4. 普通 PUT 与逐层 PUT

普通 PUT 复用当前分支的节点提交、任务回收和 FIFO 结果发布。每个持有层的 CP rank 写入本地层，空分片为同一节点发布成功的空回执。Wrapper 按节点顺序汇总 CP 和 TP 的结果，所有 rank 成功后才确认节点已保存。普通 PUT 的等待策略沿用当前分支的 `Check()` 后 `Wait()`。 [普通 PUT worker](../../../ucm/integration/sglang/ucm_direct_linker.py#L1160)

逐层 PUT 从本地 bundle 推导 `_save_layers`。只有实际持有层的 rank 提交本地 Store 任务。核对目标 SGLang 的 `set_mla_kv_buffer()` 调用顺序，保证记录 GPU event 时，同一层的常驻 KV 和 Indexer 写入均已提交。继续由 `put_wait_queue` 的独立线程等待任务，保留后续层的提交机会。每个 rank 都按相同批次顺序登记保存计划，空分片用空的预期层集合结算。节点 ACK 和源页回收沿用现有回执及跨 rank 完成数汇总。 [逐层 PUT 的执行与收尾](sglang_ucm_layerwise_put_lifecycle.md) · [当前 setter hook](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L97)

按正式 ASU 的接口约定，`Wait()` 超时返回时任务已停止访问显存。逐层 PUT 通过失败回执结束保存计划，待各 rank 汇总完成后由 `commit_completed_saves()` 解除源页固定。 [逐层 PUT 等待与回收](../../../ucm/integration/sglang/ucm_direct_linker.py#L1507)

## 5. 接入点与启动开关

| 接入点 | 当前分支的改动 |
| --- | --- |
| `UcmDirectLinker` 和 `UcmDirectStoreAdapter` | 接入持有层池组、空分片处理、全层 block ID、全局 shard 映射和 GET counter。把 `adf7cc0a` 的公共布局改动移植到当前分支的 worker 和 Adapter。 |
| `UcmLayerWiseLinker` 和 `layerwise_put_patch.apply()` | 将逐层保存计划限定为本地层。沿用现有 setter、allocator 和回执 hooks。 |
| SGLang 缓存工厂 | 兼容入口覆盖 `v0520` 私有 factory 和 `v0521` 公开 factory。工厂注册 GET counter，并为 `UcmLayerWiseLinker` 安装 PUT hooks。 |
| PD Prefill 启动脚本 | attention CP 大于 1 时默认传入 `--enable-dsa-cache-layer-split` 和 `--disable-prefill-cuda-graph`。用 `UCM_DSA_CACHE_LAYER_SPLIT=0` 运行完整副本对照，用 `UCM_LINKER=UcmDirectLinker` 验证普通 PUT。运行时按设备池的 `layer_shard_enabled` 选择拆层路径。 |

单机 PD 脚本调用 Prefill 脚本，由后者根据 `UCM_DSA_CACHE_LAYER_SPLIT` 和 attention CP 大小设置 SGLang 启动参数。LayerSplit 使用 `dynamic` 后端。补丁入口按原生 linker 能力和 SGLang 版本选择工厂。 [补丁选择](../../../ucm/integration/sglang/patch/apply_patch.py#L52) · [PD Prefill 启动脚本](../../../examples/sglang_asu_pd_prefill.sh)

`ENABLE_UCM_PATCH=1` 启用导入补丁。SGLang 被导入时，`_SGLangPatchLoader.exec_module()` 调用 `apply_all_patches()`。版本兼容路径将 0.5.20 路由到 `v0520` 的私有工厂，0.5.21 和 0.5.22 路由到 `v0521` 的公开工厂。兼容工厂用 `create_dynamic_linker()` 按 JSON 加载 UCM 类，再将 counter 注册给设备池和 TP worker。能否创建拆层设备池取决于实际 SGLang 构建。 [导入入口](../../../ucm/integration/sglang/patch/boot_patch.py#L18) · [UCM dynamic 工厂](../../../ucm/integration/sglang/patch/v0520/linker_factory.py#L11)

Linker 按实际 pool 决定层归属，用 `None` 表示完整副本，用空元组表示拆层后当前 rank 无持有层。有持有层时向 Adapter 单独传入 `DsaSharedLayout`，由 Adapter 按全层布局生成 block ID 和 `shardIndex`。拆层 counter 在初始化时包装设备池的广播方法。启动日志记录 Linker 类型、attention CP 坐标和持有层范围。 [ASU 示例配置](../../../examples/ucm_asu.yaml)

## 6. 验收与 ASU 可见性

| 验收项 | 通过条件 |
| --- | --- |
| 本地与远端映射 | 覆盖 CP 均分、不能整除及空分片。校验 KV 和 Indexer 的显存地址、共享 block ID、全层 `block_size` 及远端 `shardIndex`。 |
| DirectLinker PD | 先发冷请求写入 ASU，等各 rank 的节点 PUT 成功，清 Prefill 设备缓存后重发。确认外部命中，逐层比对 KV 和 Indexer。 |
| LayerWiseLinker PD | 核对只为持有层提交 PUT。延迟某层等待时，后续层仍可提交。覆盖逐层回执、普通 PUT 回退、源页延迟释放和节点 ACK 顺序。 |
| 跨模式互读 | 逐层 PUT 写入后用普通 Linker 读回，反向也执行一次。用布局兼容的完整副本做拆层开关双向互读。 |
| 广播与失败收尾 | 延迟 owner GET，验证提前广播也等待本层。验证等完最后一个本地层时回收 Future，随后正常广播。对端进入广播后注入 GET 失败，验证组退出。覆盖 PUT 等待超时和显存安全回收。 |
| 拆层预取 | 预取成功后，用同一个 worker 连续处理内容不同的前缀，逐层核对广播出的 KV 和 Indexer。预取失败时确认整批返回 `False`，worker 能继续处理下一批。 |

正式 ASU 按整页可见性查询，所有层写齐后 `EXISTS` 才返回命中。Fake ASU 在文件创建后即可报 EXISTS，短读区域会补零。使用 Fake ASU 测试共享页和互读时，等所有 rank 的 PUT 完成后再查询和读回。 [Fake ASU 读回与 EXISTS](../../../kv_semantics/src/trans_provider/fake/fake_trans_provider.cc#L451)

## 参考提交

- `adf7cc0a68f2a54c2686b4e7415e935b6b88259d` 提供 DSA LayerSplit 的设备池、共享布局和 GET counter 实现。
- `fe84c1591e240e387e106aa41bd965e0515653d1` 包含 `sglang_ucm_dsa_cache_layer_split_design.md` 和 `sglang_ucm_cp_pp_design.md`。共享页布局采用其中的 CP 拆层方案。

## 7. 函数调用时序

### 7.1 启动、建池和注册 Linker

```mermaid
sequenceDiagram
    participant S as Prefill 启动脚本
    participant B as UCM 导入补丁
    participant R as SGLang worker
    participant F as SGLang 缓存工厂
    participant L as UCM Linker
    participant A as UCM Adapter

    S->>R: python -m sglang.launch_server，传入拆层和 dynamic 参数
    R->>B: _SGLangPatchLoader.exec_module()
    B->>B: apply_all_patches()
    B->>F: v0520 或 v0521 的 registry_patch.apply()
    R->>R: get_glm_dsa_cp_layer_shard_info() 取得 CP 坐标
    R->>R: LayerSplitDSATokenToKVPool.__init__() 分配本地持有层
    R->>F: create_unified_radix_cache() 或 _create_unified_radix_cache()
    F->>L: create_dynamic_linker() 构造 UCM 类
    L->>L: UcmDirectLinker.__init__() 读取 layer_shard_enabled
    L->>L: _owned_local_layer_range() → build_device_pool_group()
    L->>L: _build_pool_bundles() → _create_adapter()
    L->>A: from_config(shared_dsa_layout=layout)
    L->>A: register_device_pools()
    L->>L: DsaLayerSplitLoadCounter.__init__() 包装原生广播
    L-->>F: 返回初始化后的 Linker
    F->>F: init_cache_linker(linker)
    F->>R: register_layer_transfer_counter() 和 register_hicache_layer_transfer_counter()
    opt 使用 UcmLayerWiseLinker
        F->>R: layerwise_put_patch.apply(cache, worker, linker)
    end
```

### 7.2 本地 SGLang 的前缀查询、逐层 GET 和 CP 广播

`e00930c548` 的外部 Linker 调度走下图的逐层路径。图中的 owner 和 peer 都以当前广播层为准，各 rank 使用自己的 counter 和加载批次编号。

```mermaid
sequenceDiagram
    participant S as SGLang 调度器与缓存
    participant L as UCM Linker
    participant G as UCM GET worker
    participant A as UCM Adapter
    participant C as Owner counter
    participant O as Owner TP worker 与设备池
    participant P as Peer TP worker 与设备池
    participant B as SGLang CP 广播

    S->>L: match() → lookup(rid, transfers)
    alt 本 rank 持有层
        L->>A: lookup() → _block_ids()
        A-->>L: 返回可恢复的页边界
    else 本 rank 无持有层
        L->>L: lookup() 返回全部候选边界
    end
    L-->>S: 返回本 rank 的候选边界
    S->>S: _sync_restorable_prefix() 求交集并选最长前缀
    S->>L: load_back() 分配目标 slots 后调用 load(rid, transfers)
    S->>L: ready_to_load_host_cache() → start_layer_wise_loading()
    L->>C: update_producer() 只为持有层创建 Future
    L->>G: _load_queue.put() 传入本 rank 的 counter index
    L-->>S: 返回本 rank 的 hicache_consumer_index
    par GET worker 按层加载
        G->>A: _load_worker() → prepare_load()
        loop 提交本 rank 的持有层
            G->>A: submit_prepared_load_layer() → load_data()
        end
        loop 按持有层顺序回收
            G->>A: wait(tasks) 等本层 KV 和 Indexer
            G->>C: complete(counter_index, layer)
        end
    and 各 rank 执行前向
        S->>O: forward_batch_generation(batch)
        S->>P: forward_batch_generation(batch)
        O->>C: set_hicache_consumer() → set_consumer(index)
        P->>P: set_hicache_consumer() → 本地 counter.set_consumer(index)
        loop 前向逐层访问 KV 和 Indexer
            O->>O: 原生设备池检查临时缓冲区层号
            P->>P: 原生设备池检查临时缓冲区层号
            opt 本次访问需要发起原生广播
                par Owner 等本层 GET
                    O->>C: wait_before_broadcast() → wait_until(layer)
                    opt 成功等完最后一个持有层且批次记录仍在
                        C->>C: futures.pop(counter_index, None)
                    end
                    C-->>O: 本层 GET 已完成
                    O->>B: _broadcast_tensor_from_owner() 提供本地数据
                and Peer 可先进入同一次广播
                    P->>P: wait_before_broadcast() → wait_until(layer) 立即返回
                    P->>B: _broadcast_tensor_from_owner() 接收 owner 数据
                end
                B-->>O: 原生设备池取得本层数据
                B-->>P: 原生设备池取得本层数据
                Note over O,P: 异步 KV 广播由原生设备池设置 stream 依赖
            end
        end
    end
```

原生 `get_key_buffer()` 和 Indexer 的 `get_buffer()` 也可先调用 `wait_until()`。如果原生读取入口先等完了最后一个持有层，该批 Future 会在那里回收，后续广播包装便直接通过。上图的 `futures.pop()` 表示这次成功等待最迟在需要广播时完成。各 rank 的 `set_consumer()` 只选中本地加载批次。支持显式整批结果的构建可调用 `finish_layer_wise_loading(index)`，本地 `e00930c548` 通过逐层等待回收 Future。

逐层 GET 失败时，`report_failure()` 调用 `counter.fail()` 和 `_report_layer_split_failure()`。提交阶段的 `on_submit_error` 让通知先于 Adapter 等待部分已提交任务。预取失败由 worker 完成清理后通过 Future 报告。

### 7.3 整批预取的 UCM 接口

此图以支持外部 Linker 预取调度的 SGLang 为调用方。UCM 的 `prefetch(transfers)` 从 ASU 加载本地层。SGLang 设备池的 `prefetch_kv_buffer(layer_id)` 提前发起 CP 广播。

```mermaid
sequenceDiagram
    participant S as 支持外部 Linker 预取的 SGLang
    participant L as UcmDirectLinker
    participant G as UCM GET worker
    participant A as UCM Adapter

    S->>L: prefetch(transfers)
    L->>G: _load_queue.put(_PrefetchLoad)
    L-->>S: 返回整批 Future
    G->>A: _load_worker() → prepare_load()
    loop 提交本 rank 的持有层
        G->>A: submit_prepared_load_layer() → load_data()
    end
    alt 本地 GET 全部成功
        G->>A: wait(tasks) 回收各层任务
        G-->>S: Future.set_result(True)
    else GET 提交或等待失败
        G->>A: wait(tasks) 收齐仍在途的任务
        G-->>S: Future.set_result(False)
    end
```

### 7.4 普通 PUT

```mermaid
sequenceDiagram
    participant S as SGLang Wrapper
    participant L as UcmDirectLinker
    participant W as UCM offload worker
    participant A as UCM Adapter

    S->>L: offload(transfers)
    L->>L: _expand() → _partition_offload()
    L->>W: _offload_queue.put()
    W->>W: _offload_worker() → _submit_node_offload()
    alt 本 rank 持有层
        W->>A: submit_offload() → dump_data() → Dump()
        W->>A: _poll_node_offload() → check() → wait()
    else 本 rank 无持有层
        W->>W: _submit_node_offload() 生成成功空回执
    end
    W->>L: _offload_results.put() 按节点顺序发布
    S->>L: num_completed_offloads()
    S->>S: 汇总各 rank 的完成数
    S->>L: pop_completed_offload() 取共同完成的节点
    S->>S: 汇总各 rank 的节点结果
```

### 7.5 逐层 PUT

```mermaid
sequenceDiagram
    participant S as SGLang Scheduler
    participant F as Prefill 前向
    participant L as UcmLayerWiseLinker
    participant W as UCM PUT 提交线程
    participant A as UCM Adapter
    participant Q as UCM PUT 等待线程

    S->>S: run_batch() → resolve_forward_inputs() → prepare_layerwise_save()
    S->>L: begin_layerwise_save() 固定源页并记录回执
    par 前向写入与缓存树提交节点
        S->>F: forward_batch_generation()
        loop 前向写入每层 KV
            F->>F: set_mla_kv_buffer() 包装先调用原方法
            F->>L: LayerwiseSaver.save_layer() → _enqueue_save_layer()
            opt 层号在本 rank 的 _save_layers 中
                L->>W: _offload_queue.put(_LayerPut)
            end
        end
        S->>L: run_batch() 的 finally 调用 finish_forward()
        S->>L: offload()
        alt 所有节点页匹配同一个逐层回执
            L->>W: _offload_queue.put(_NodeAck(receipt))
        else 节点没有匹配回执
            L->>L: 调用父类普通 PUT
        else 回执只覆盖部分页或来自不同计划
            L-->>S: 返回 False
        end
    and PUT worker 处理已入队的持有层
        W->>A: _try_submit_layer() → submit_prepared_offload_layer() → dump_layer()
        W->>Q: put_wait_queue.put() 转交已提交任务
        Q->>A: _put_wait_worker() → wait(tasks)
        Q->>L: _finish_save_layer()
    end
    Note over L: finish_forward() 和 _finish_save_layer() 调用 _save_result()<br/>前向和本地 PUT 都结束后才结算计划
    S->>L: _check_hicache_events() → num_completed_saves()
    S->>S: _all_reduce_attn_groups() 汇总各 rank 完成数
    S->>L: commit_completed_saves() 解除源页固定
```
