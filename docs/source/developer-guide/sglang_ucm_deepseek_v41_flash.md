# DeepSeek V4.1 Flash 的 SGLang 与 UCM/ASU 适配

本文记录单机 8 卡 H20-3e 上的 `DeepSeek-V4.1-Flash` 混部测试，使用 SGLang `v0.5.23` 和 `UcmDirectLinker`。测试日志已确认服务启动、C1/C2 和 SWA 池注册成功。该次重放在 `/flush_cache` 后仍显示 `hit_external_tokens=0`，所以 ASU 写入和读回命中还需要单独验证。DSA 的对照见 [DSA 的 KV、Indexer 与 ASU 存储布局](sglang_ucm_dsa_kv_indexer.md)。

## 模型与启动配置

| 项目 | 当前配置 |
| --- | --- |
| Checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash`，主模型 40 层，SWA 窗口 128 tokens |
| 混部 | 一个服务实例，`--disaggregation-mode null`，Prefill 和 Decode 共用该实例 |
| GPU 并行 | `--tp 8 --ep-size 8`，TP 和 EP 使用同一组 8 张 GPU |
| 投机解码 | 脚本默认启用 DSpark，block size 为 5，`ENABLE_DSPARK=0` 可关闭 |
| UCM | `UcmDirectLinker` 走普通节点 PUT，`ENABLE_UCM=0` 可独立验证模型服务 |
| 页大小 | V4.1 在这套 CUDA 后端上使用 **256-token FULL 页** |
| Prefill | 脚本让 SGLang 自动选 chunk size。`v0.5.23` 在 H20/H200 显存档默认是 `8192`，`--max-prefill-tokens` 的默认值是 `16384` |
| 显存与 CUDA Graph | 脚本默认 `--mem-fraction-static 0.8` 和 `--cuda-graph-max-bs-decode 64`，可用 `CONTEXT_LENGTH` 指定上下文上限 |

官方 GB300 低延迟配方验证了 **TP4 + EP4**。本次按 H20 单机 8 卡改成 **TP8 + EP8**。普通 DP 会复制整个模型实例并分摊请求。8 卡上可以用两组 TP4 + EP4 测吞吐，给 TP8 实例再加两份普通 DP 则需要 16 张可用 GPU。DP Attention 是 TP 组内部的注意力并行配置。 [启动脚本](../../../examples/sglang_asu_deepseek_v41_mix.sh) · [官方 GB300 配方](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx) · [SGLang 显存默认值](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/memory_hook.py#L147-L159) · [V4 页大小设置](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py#L51-L64)

V4.1 Flash 有 **64 个 Q heads、1 个 KV head，KV latent 是 512 维**。当前 TP8 配置下，每张卡处理 8 个 Q heads，并保留完整的本地 KV latent 副本。设备池日志中的 `replicated=True` 对应这套复制布局。 [模型维度](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json) · [SGLang 的 Q/KV 投影](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/deepseek_v4.py#L839-L871)

## C1、C2 和 SWA 各保存什么

| 缓存 | 怎样生成 | 一个 256-token FULL 页的布局 |
| --- | --- | --- |
| C1 | 每个 token 投影成一条 KV latent | 第 **20** 层保存 **256 条** KV 和对应的 Indexer 条目 |
| C2 | 对相邻两个 token 的 KV 做门控加权合并，权重由 softmax 得到 | 第 **2、8、14** 层各保存 **128 条**合并后的 KV 和对应的 Indexer 条目 |
| SWA | 保存各层用于近邻注意力的窗口 KV | 主模型 40 层有各自的 SWA buffer。模型窗口为 **128 tokens**，直连按 **256-token 页**传输 |

C1 和 C2 的每条 KV latent 宽度相同。C2 在同一个 FULL 页上的条目数减半，所以**单层页**的 KV 和 Indexer 字节数都减半。C2 有 3 个来源层，C1 有 1 个来源层，所以 C2 的整个 Store block 更大。其他消费层复用对应来源层的 KV。 [C1/C2 投影和加权合并](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py#L149-L172) · [C1/C2 的来源层和页视图](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L805-L862)

## DSpark 的 3 个 draft stage 与 SWA 层映射

Checkpoint 的 `dspark_target_layer_ids` 是 `[37, 38, 39]`。DSpark 读取这 3 个主模型层的特征，并用列表长度确定 draft stage 数。External Linker 另外按 draft 自己的 `depth` 打包 SWA。它把 draft buffer 接在 40 个主模型 buffer 后，依次把 draft `0、1、2` 配到主模型 `0、1、2` 的 shard。 [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json) · [DSpark stage 数](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/deepseek_v4_dspark.py#L727-L754) · [打包映射](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L240-L255)

| 用途 | 层号 |
| --- | --- |
| DSpark 前向特征来源 | 主模型 `37、38、39` |
| External Linker 打包位置 | 主模型 `0、1、2` 分别与 draft `0、1、2` 打包 |

## 5 个池条目为什么变成 4 个 Store

日志中的 `pools` 统计 SGLang 导出的 `DevicePoolEntry`。本次有 **5 个条目**，分别是 SWA、C1 KV、C1 Indexer、C2 KV 和 C2 Indexer。日志中的 `bundles` 统计 `UcmDirectLinker` 为固定 Store shard 布局生成的 **4 个分组**。这套 Bundle 分组由 UCM 实现。 [SGLang 直连设备池组装](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L258-L411) · [UCM 池日志](../../../ucm/integration/sglang/ucm_direct_linker.py#L565)

UCM 先按页索引来源和层映射 `(indices_from_pool, layer_mapping)` 合并池条目，再按每层的片段尺寸元组拆分。 [UCM 的 Bundle 分组](../../../ucm/integration/sglang/ucm_direct_linker.py#L480)

- **C1 和 C2 各合并一次。** 两者均使用 FULL 页索引。C1 的 KV 和 Indexer 共用层映射 `{20: 0}`，C2 的 KV 和 Indexer 共用层映射 `{2: 0, 8: 1, 14: 2}`。两套层映射各产生一个 Bundle。
- **SWA 拆成两组。** 第 `0～2` 层各含主模型和 Draft 两个片段，每层的尺寸元组为 `(149760, 149760)`。第 `3～39` 层各含一个主模型片段，尺寸元组为 `(149760,)`。两种 shard 布局各占一个 Bundle。关闭 DSpark 且保留当前页式 SWA 布局时，预计合为一组，拓扑变为 `pools=5 bundles=3`。

下表对应测试日志中的 `pools=5 bundles=4`。层号从 0 开始，所有大小以字节计。每页的各片段分别向上按 **512 B** 对齐，对齐后的尺寸用于计算 ASU 对象偏移，实际读写长度取片段原始尺寸。`page_block_bytes` 日志打印的是各片段的原始字节数之和。 [Bundle 日志](../../../ucm/integration/sglang/ucm_direct_linker.py#L580) · [ASU 逐片段对齐](../../../ucm/store/asu/cc/asu_store.cc#L645)

| Store group | 主模型层 | 每层片段 1（原始 → 对齐） | 每层片段 2（原始 → 对齐） | 对齐后每层 shard | 对齐后每页 block |
| --- | --- | --- | --- | ---: | ---: |
| `swa_149760x37` | `3～39` | 主模型 SWA `149,760 → 150,016` | — | 150,016 | 5,550,592 |
| `swa_299520x3` | `0～2` | 主模型 SWA `149,760 → 150,016` | Draft SWA `149,760 → 150,016` | 300,032 | 900,096 |
| `deepseek_v4_c1_167168x1` | `20` | KV `149,760 → 150,016` | Indexer `17,408 → 17,408` | 167,424 | 167,424 |
| `deepseek_v4_c2_83584x3` | `2、8、14` | KV `74,880 → 75,264` | Indexer `8,704 → 8,704` | 83,968 | 251,904 |

例如，`swa_299520x3` 的两个 `149,760 B` 片段分别对齐为 `150,016 B`，每个 shard 因此占 `300,032 B`。TP8 对应每 rank 4 个 Store 实例，共 32 个本地实例。

### 四个 Store 分别使用哪个 ASU namespace

从仓库根目录执行 `bash examples/sglang_asu_deepseek_v41_mix.sh`，默认开启 DSpark，使用 [V4.1 的 fake ASU 配置](../../../examples/ucm_asu_deepseek_v41.yaml)。`asu_namespace_map` 按上表的 Store group 名称分配 ID。主模型 SWA 用 `100`，主模型与 Draft 打包的 SWA 用 `101`，C1 用 `102`，C2 用 `103`。各 rank 使用同一套映射。启动日志中的 `UCM ASU Store group=… kv_ns_id=…` 可用于核对实际分配。

Adapter 在创建 Store 前检查各组是否都有映射，再给每个 Store 传入单元素的 `kv_ns_ids`。ID 必须是互不重复的无符号 32 位整数。配置 `asu_namespace_map` 时请移除 `kv_ns_ids` 和 `asu_config_path`。如果页大小或模型布局改变，按实际组名更新映射。 [Adapter 配置与校验](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L181)

### MooncakeDirectLinker 的对象布局

SGLang v0.5.23 的 `MooncakeDirectLinker` 为每个参与传输的 `DevicePoolEntry` 的每一页生成一个对象 key，key 后缀包含池名称和并行信息。同一个池在该页的所有 buffer 打包成一个对象。下表对比开启 DSpark 且五个池都提交同一页时的布局。 [Mooncake 对象 key](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py#L862-L871) · [UCM 的 Bundle 分组](../../../ucm/integration/sglang/ucm_direct_linker.py#L480)

| SGLang 池 | MooncakeDirectLinker | UcmDirectLinker + ASU |
| --- | --- | --- |
| SWA | 1 个对象，包含主模型和 Draft 的 SWA buffer | 2 个对象，分别保存第 `3～39` 层和第 `0～2` 层的布局 |
| C1 KV、C1 Indexer | 2 个对象，各自有独立 key | 1 个对象，KV 和 Indexer 按对象内偏移定位 |
| C2 KV、C2 Indexer | 2 个对象，各自有独立 key | 1 个对象，KV 和 Indexer 按对象内偏移定位 |
| 合计 | 5 个对象 | 4 个对象 |

Mooncake 可以在一个 batch 中写入多个对象。逐层加载时，它按池组织 key，按对象内偏移把本层的数据读入对应的 buffer。因此 SWA 的主模型和 Draft buffer 可以放在同一个对象里。页是否包含 SWA 取决于该页是否参与 SWA transfer。 [Mooncake 批量写入](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py#L392-L410) · [Mooncake 逐层读取](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py#L312-L355)

## Page key、KVClient key 和查询边界

SGLang 把一串 `page key` 和每页对应的设备 slot 一起交给 linker。C1 和 C2 从 FULL transfer 取 key，SWA transfer 从同一串页哈希中取它覆盖的尾部页。比如同一个 FULL 尾页 `P3`，C1、C2 和两组 SWA 都可以拿到 `P3` 作为 `page key`。UCM 把缓存身份、`store_group` 和页 key 一起哈希，所以最终得到 4 个不同的 `block_id`。在 **同一个 Store** 内，一个页只有一个 KVClient key，层和片段由 `offset` 定位。 [SWA 尾页取 key](https://github.com/sgl-project/sglang/blob/v0.5.23/rust/sglang-radix-tree/src/components/swa.rs#L1027-L1053) · [UCM 生成 block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L580) · [ASU 组装 KVClient 请求](../../../ucm/store/asu/cc/asu_store.cc#L962)

### 同一个 page key 对应几个 KVClient key

**计算单位是一个页在一个 Store group 里的对象。** 同组的 KV、Indexer 和各层 shard 共用一个 KVClient key。不同 Store group 即使拿到同一个 `page key`，也会生成各自的 `block_id`。 [UCM 的分组键](../../../ucm/integration/sglang/ucm_direct_linker.py#L401) · [Store group 参与生成 block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L580)

| 布局 | 这一页的数据打包到哪里 | KVClient key 数量 |
| --- | --- | ---: |
| DSA | `KV + Indexer` 都在同一个 bundle，各层及片段靠对象内 offset 区分 | 1 |
| V4.1 C1/C2 | C1 的 KV 和 Indexer 共用 C1 key，C2 的 KV 和 Indexer 共用 C2 key | 2 |
| V4.1 开 DSpark 且这一页也提交了 SWA | C1、C2 各一份，两组 SWA 也各一份 | 4 |

### 对象内 offset 与 EXISTS

例如读 C2 的第 8 层 Indexer。组内层序是 `[2, 8, 14]`，第 8 层是 `shardIndex=1`。用该页的 **C2 key**，从 `83,968 + 75,264 = 159,232 B` 的偏移读取 `8,704 B`。 [ASU 层内偏移](../../../ucm/store/asu/cc/asu_store.cc#L836)

查询时，C1/C2 用 `lookup_on_prefix()` 查连续命中。SWA 用 `lookup()` 检查各候选边界对应的页是否存在，再按滑窗长度筛选。底层都走 KVClient `QueryAsync()`，分别取 `prefixHitKeys` 和逐 key 的 `exists`。例如 linker 收到 `[P1, P2, P3]` 作为候选页时，若 C1/C2 三页都存在，两组 SWA 都只有 `P3`，仍能恢复到 `P3`，因为 `ceil(128 / 256) = 1`，该边界只要求一页 SWA。EXISTS 的粒度是每个 Store 的 block key。开 DSpark 时，两组 SWA 分别以一个 key 覆盖组内的 37 个 shard 和 3 个 shard。 [UCM 连续前缀与尾页查询](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L591) · [KVClient 查询调用](../../../ucm/store/asu/cc/asu_store.cc#L898)

## 节点 offload 与普通 PUT

当前脚本用 `UcmDirectLinker`。**模型前向先把缓存写入 HBM，SGLang 的缓存树触发节点 offload 后，UCM 再把选中的页写到 ASU。** 普通 PUT 按节点、按 Store group 提交任务。一个任务可以包含多页和该组的多个层 shard。 [启动脚本的 linker 配置](../../../examples/sglang_asu_deepseek_v41_mix.sh#L57) · [UCM 按组提交 dump](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L869)

1. **入树并选页。** SGLang 收到 `BackupKV` 后，从缓存树为该节点构造待卸载的 FULL 和 SWA transfer。每份 transfer 都带页 key 和已有数据的显存 slot。FULL 给 C1/C2 使用，SWA 只提交节点仍持有的完整 SWA 页。随后 SGLang 锁住节点，再调用 `linker.offload()`。 [SGLang 处理 BackupKV](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1409-L1413) · [节点锁与 offload](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L501-L525) · [SWA 写出选页](https://github.com/sgl-project/sglang/blob/v0.5.23/rust/sglang-radix-tree/src/components/swa.rs#L1027-L1053)
2. **生成写入地址并排队。** `UcmDirectLinker` 将 FULL/SWA transfer 展开到物理池，按写入 rank 分配任务，再记录设备事件。后台 worker 根据每组的页 key、slot 和层映射构造写入地址，并用设备事件保证 ASU 在数据就绪后读取 HBM。每个 Store group 单独向 ASU 提交 dump，同一页内的各层和各片段沿用上节的 `key + offset` 布局。 [UCM 的入队、rank 分配与写入提交](../../../ucm/integration/sglang/ucm_direct_linker.py#L1023) · [ASU 组装写入描述符](../../../ucm/store/asu/cc/asu_store.cc#L962)
3. **按节点确认完成。** worker 等这个节点在本 rank 提交的所有 Store 任务结束，再按节点入队顺序发布结果。SGLang 汇总各相关 rank 的完成数和成功状态，全部成功才把节点标记为已写入外部缓存。处理 ACK 后释放节点锁。 [UCM 轮询并返回结果](../../../ucm/integration/sglang/ucm_direct_linker.py#L1132) · [SGLang 跨 rank 汇总](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3651-L3668) · [节点确认和解锁](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L555-L562)

以开 DSpark 的四组布局举例，若缓存树这次给出 FULL 页 `[P1, P2, P3]` 和 SWA 页 `[P2, P3]`，各组最终写入的内容如下。缓存树可能按多个节点任务提交这些页。

| Store group | 使用的页 key | 每页写哪些 shard |
| --- | --- | --- |
| C1 | `P1、P2、P3` | 第 `20` 层的 KV 和 Indexer，1 个 shard |
| C2 | `P1、P2、P3` | 第 `2、8、14` 层的 KV 和 Indexer，3 个 shard |
| SWA 普通组 | `P2、P3` | 主模型第 `3～39` 层的 SWA，37 个 shard |
| SWA + Draft 组 | `P2、P3` | 主模型第 `0～2` 层各带一份 draft SWA，3 个 shard |

C1/C2 只写来源层的物理缓存。后续消费层依赖同一份数据，所以 PUT 时也无需为这些层另外保存一份。SWA 保存的是各层自己的数据，窗口决定哪些**页**被提交，bundle 决定每个写出的页包含哪些**层**。 [SGLang 的 C1/C2 来源层和物理池](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L805-L861)

## 逐层 GET 与 HBM 复用

### 哪些层共用一份物理缓存

SGLang 的 `source_layer_of()` 为 C1/C2 消费层找**同一压缩比下、层号不大于当前层的最近来源层**，再由 `layer_mapping` 映射到该来源层的 buffer 下标。DirectLinker 注册和加载的是来源层的物理 buffer。后续消费层直接从 HBM 读取它，复用的是压缩 KV 和 Indexer 的 key/scale 数据。消费层自己的 index query 和候选打分按该层的前向逻辑执行。 [来源层和物理 buffer 映射](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1819-L1846) · [读取来源层的 Indexer 数据](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L2059-L2078) · [消费层候选打分](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L3887-L3934)

| 缓存 | 从 ASU 恢复的来源层 | 在 HBM 里复用它的层 |
| --- | --- | --- |
| C2 | `2`，组内 shard `0` | `2～7` |
| C2 | `8`，组内 shard `1` | `8～13` |
| C2 | `14`，组内 shard `2` | `14～19` |
| C1 | `20`，组内 shard `0` | `20～39` |
| SWA | 主模型的 `0～39` 层各有自己的 SWA buffer，开 DSpark 时前 3 个 shard 还各带一份 draft SWA | 每层用自己的 SWA |

### 第 8 层加载，第 9 层复用

以同一个加载批次、同一个目标 rank 上的同一命中页为单位，C2 来源层 8 的 KV 和 Indexer 只需恢复到它们的 HBM buffer 一次。SGLang 有两份配套的层映射。

| 用在哪一步 | 代码里的映射 | 以 C2 为例 |
| --- | --- | --- |
| Linker 选哪些层发 GET | `DevicePoolEntry.layer_mapping` 把**来源层号**映射到目标 buffer 下标 | `{2: 0, 8: 1, 14: 2}`。第 8 层发 GET，把来源数据恢复到 C2 KV 和 Indexer 各自的 HBM buffer `1` |
| 模型前向从哪个 buffer 读 | `kvcache.layer_mapping` 把**当前计算层号**映射到压缩池及 `compress_layer_id` | `source_layer_of(9) = 8`，第 8 层在 C2 来源层列表 `[2, 8, 14]` 中排第 2，所以第 9 层的 `compress_layer_id` 为 `1` |

第 9 层读取**自己的 SWA buffer**，再直接读取 C2 的 **buffer `1`**。C2 的 KV 和 Indexer 都留在这张卡的 HBM 上供第 `8～13` 层使用。冷请求时，同一份 C2 数据由第 8 层计算后写入 HBM，后续层沿用同一套前向映射。 [Linker 的来源层映射](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L831-L861) · [模型的消费层映射](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1819-L1846) · [Attention 同时读取本层 SWA 和压缩 KV](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4166-L4184)

### 从外部命中到一层可以前向

1. **SGLang 准备加载。** 外部前缀命中后，SGLang 为 FULL 页和所需的 SWA 尾页分配目标 slot，把页 key 和设备索引交给 `UcmDirectLinker.load()`。调度器开始这批逐层加载时，`start_layer_wise_loading()` 分配一个 `counter_index`，把这批读取交给后台线程。 [SGLang 提交加载](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L413-L448) · [UCM 启动逐层加载](../../../ucm/integration/sglang/ucm_direct_linker.py#L849)
2. **UCM 按模型层号提交各组的 GET。** `prepare_load()` 建立「逻辑层号 → 该层参与的 Store 传输」映射。worker 遍历 `0～39`，对当前层只提交实际包含它的 Store shard，并用目标 slot 算出显存地址。Store 内的 shard 编号从 0 开始，按该组的层顺序排列。 [按层准备 GET](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L815) · [组内 shard 编号](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L784) · [UCM 读取线程](../../../ucm/integration/sglang/ucm_direct_linker.py#L872)
3. **同一层的所有 GET 都结束后，标记该层就绪。** SGLang 把 counter 挂到模型的 KV 池。前向读取 SWA、压缩 KV 或 Indexer 时，通过 `wait_layer_transfer()` 等对应的层。worker 可以继续提交下一层的读取，已就绪的层可以开始前向。 [UCM 完成层计数](../../../ucm/integration/sglang/ucm_direct_linker.py#L925) · [SGLang 注册 counter](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/registry.py#L214-L219) · [SGLang 的等待点](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1848-L1853)

在当前 4 组 Store 的布局下，逐层任务可以按下面的方式对应。这条逐层读回路径适用于当前做普通节点 PUT 的 `UcmDirectLinker`。 [按逻辑层选 Store 任务](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L976)

| 模型层 | 后台为该层提交的 ASU GET | 前向怎么用数据 |
| --- | --- | --- |
| 第 8 层 | SWA 普通组 shard `5`、C2 shard `1` | 等本层 SWA 和 C2 都到齐，然后消费来源层 8 的 C2 buffer |
| 第 9 层 | SWA 普通组 shard `6` | 读取自己的 SWA，在 HBM 复用第 8 层的 C2 KV 和 Indexer |
| 第 20 层 | SWA 普通组 shard `17`、C1 shard `0` | 等本层 SWA 和 C1 都到齐，随后第 `21～39` 层可在 HBM 复用来源层 20 的 C1 数据 |

## Decoder 与 Encoder SWA bounded replay

| 配置 | 对计算和显存的影响 | 对本次 Store 布局的影响 |
| --- | --- | --- |
| Decoder Replay | 自最后一个来源层开始，本模型是第 `20～39` 层，Prefill 只为尾部窗口运行这里的 SWA。第 20 层仍有专门路径为完整输入写 C1 来源 KV | 仍注册全部主模型 SWA 层。DSpark 开启时保留两组 SWA；只关闭 DSpark 且页布局一致时，预期合成 `swa_149760x40` |
| Encoder Replay | CUDA 上使用按请求分配的 SWA 窗口，外部命中后回放重建窗口 | 上游跳过主模型及打包的 draft SWA。按本次布局预期只留 C1/C2，`pools=4 bundles=2` |

上表中的关 DSpark 和 Encoder Replay 分组是源码推导。这次启动记录只确认了开 DSpark、页式 SWA 的 `pools=5 bundles=4`。Decoder Replay 另有前缀匹配限制，普通跨请求复用会留出 SWA 尾窗重算。 [Decoder Replay 后部层起点](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/deepseek_v4.py#L3868-L3903) · [Encoder Replay 的窗口分配](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1130-L1174) · [上游直连支持](https://github.com/sgl-project/sglang/pull/44623) · [复用时留出重算尾窗](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3746-L3769)

### 768 tokens 一次 Prefill 的 P1、P2、P3

设一个冷请求一次 Prefill 算完 768 tokens，接着进入 Decode，且用默认的窗口外页回收。入树前 `pre_len=768-1=767`，保留长度按页取 `max(128,256)=256`。回收边界 `767-256=511` 再向下对齐到 `256`。所以 **P1 的 SWA 被释放，P2/P3 的 SWA 仍可提交 offload**。P1 的 C1/C2 仍可写。这个例子描述首次 checkpoint 的写入；只在某一边界读回时，SWA 查询的是该边界所需的尾页。 [入树前释放窗口外页](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1211-L1221) · [回收边界公式](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/common.py#L108-L138)

在 Decoder Replay 下，若 P2 完全落在回放尾窗之外，第 `20～39` 层没有为 P2 生成有效的 SWA KV。**P2 仍按 `swa_149760x40` 的固定布局提交 40 层的 buffer**，因为 UCM 是按 `bundle.layers` 构造地址。ASU 的 P2 key 存在只说明该 block 存在，各层各行的计算有效性由 SGLang 的 replay 与匹配规则处理。 [UCM 的逐层地址表](../../../ucm/integration/sglang/ucm_direct_linker.py#L655) · [SGLang 的重算说明](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3746-L3769)
