# GLM-5.3-Flash 的 SGLang 与 UCM/ASU 缓存布局

**开启 MTP 后，每个 rank 的 45 个主模型层分给 3 个 Bundle。** 普通 DSA 的 10 层进入 NS 100，第 43 层和 NextN Draft 一起进入 NS 101，其余 34 个 KDA 层进入 NS 102。每个 Bundle 创建一个 Store，分片号在各自的 Store 内从 0 开始。

启动前，在公共 YAML 中只启用 GLM-5.3 Flash 的整段 `kv_ns_ids`，注释掉另外两段。2026-12-18 的启动日志确认了三个 Bundle 的名称、片段数和原始字节数。重放 2445 个 Token 时，外部缓存恢复了 2304 个，Prefill 实际计算 141 个。下文的 NS 编号来自 [ASU 配置](../../../examples/ucm_asu_sglang.yaml)，远端偏移按 C++ 实现计算。所附日志尚未覆盖原生 NS 绑定和逐笔 I/O。

## 1. 从模型层查到 Bundle 和 Namespace

![GLM-5.3-Flash 的 45 层映射。每格上方是模型层号，下方是该层在对应 Store 中的分片号。](../_static/sglang_glm53_flash_bundles.svg)

| Bundle / Store | 负责的主模型层（从 0 开始） | 配置后缀 → NS | Store 内分片 |
|---|---|---|---|
| `kv_270592x10` | 3、7、11、15、19、23、27、31、35、39 | `dsa` → 100 | 0～9 |
| `kv_541184x1` | 43，另带 1 层 NextN Draft | `dsamtp` → 101 | 0 |
| `mamba_542720x34` | 0～2、4～6、8～10、12～14、16～18、20～22、24～26、28～30、32～34、36～38、40～42、44 | `mamba` → 102 | 0～33 |

**读图示例**　L39 是普通 DSA 的最后一层，使用 NS 100 的分片 9。L43 是最后一个 DSA 层，带 Draft 后单独成组，使用 NS 101 的分片 0。整个模型最后的 L44 属于 KDA，使用 NS 102 的分片 33。Draft 与 L43 一起传输，不增加主模型层号。

### 模型和启动配置

| 项目 | 本次配置 | 对布局的影响 |
|---|---|---|
| [模型配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) | 45 层，11 层 DSA、34 层 KDA | 每 3 层 KDA 后接 1 层 DSA，末尾另有 L44 |
| [启动脚本](../../../examples/sglang_asu_glm53_flash_mix.sh) | CUDA，TP8 / EP8，PP1，DCP1，混部 | 本文统计一个 rank；PP1 下模型层号与本地逻辑层号相同 |
| 注意力与页长 | BF16 KV，TileLang，`index_kpool=4` | CUDA 每页 64 个聚合索引位置，对应 256 个 Token |
| 上下文与分块 | 上限 8192，Prefill 每块 2048 | 满块含 8 个 KV 页，分块边界不一定保存 KDA 快照 |
| 投机解码 | `ENABLE_MTP=1`，EAGLE 5/1/6 | 5 个推测步骤复用一个 NextN 层 |
| 外部缓存 | `UcmDirectLinker`，ASU Fake | 按节点写入，按逻辑层恢复 |

### 两个版本的区别

先按 SGLang v1.0.0 理解三种池条目，再看 Nightly 增加的 Draft 映射。**v1.0.0 的 [混合池类型检查](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L635-L657) 会拒绝非空的 `mtp_draft_device_pools`**，不能直接用该版本解释本次三组日志。

| 场景 | DSA 的层分配 | KDA 的层分配 | 每 rank 的 Store 数 |
|---|---|---|---:|
| v1.0.0 关闭 MTP，按相同 Tensor 布局推导 | 11 层全部进入 `kv_270592x11`，NS 100 | 34 层，NS 102 | 2 |
| [Nightly d743c277c5](https://github.com/sgl-project/sglang/commit/d743c277c5) 开启 Packed MTP，对照本次日志 | 前 10 层进入 NS 100，L43 与 Draft 进入 NS 101 | 34 层，NS 102 | 3 |

## 2. SGLang v1.0.0 如何导出三个 DevicePool 条目

### 从模型配置到显存池

1. [Glm5NextTextConfig](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/configs/glm5_next.py#L243-L268) 用 `is_kda_layer()` 划分 `linear_layer_ids` 和 `full_attention_layer_ids`，并将线性层列表交给 `KimiLinearCacheParams`。
2. [模型初始化](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/glm5_next.py#L779-L802) 为 KDA 层创建 `Glm5NextLinearAttention`，为其余层创建 `DeepseekV2AttentionMLA`。后者在本模型上使用 DSA Indexer。
3. [KVCacheConfigurator](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2786-L2838) 依据两份层列表创建 [HybridLinearKVPool](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2907-L2948)。DSA 的 KV 与 Indexer 同属 `full_kv_pool`，KDA 从状态分配器取槽。

### 从显存池到 DevicePoolGroup

[UcmDirectLinker 初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L159) 调用 SGLang 的 [resolve_hybrid_device_pool_group()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L828)。当组件集合为 `FULL + MAMBA` 且存在混合池视图时，[_MambaStrategy](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L2181-L2196) 选择 [_build_mamba_device_pool_group()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L670-L726)。下面的三个条目描述已有 GPU Buffer，供 Linker 按地址访问。

| DevicePoolEntry | Buffer 来源 | indices_from_pool | 每个索引怎样定位数据 |
|---|---|---|---|
| `kv` | `full_kv_pool.kv_buffer` | `kv` | 每页从首个 Token 行起连续取 256 行 |
| `indexer` | `full_kv_pool.index_k_with_scale_buffer` | `kv` | 与 KV 共用 Token 索引，按页号取 1 行，包含 64 个聚合位置及 scale |
| `mamba` | `state.pool.mamba_cache.temporal` 和 `conv[0]` | `mamba` | 每个状态槽取同一层的 Temporal、Conv 各 1 份 |

[状态池条目](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L529-L582) 使用 `page_size=1`。在 34 个 KDA 层上取相同槽号，得到 68 个片段，合成一个前缀边界的状态。该页的单位是状态槽。

### layer_mapping 中的数字指什么

`layer_mapping` 的键是逻辑层号，值是该条目内的 Buffer 下标。它决定数据从哪个 GPU Buffer 取出。进入 Store 后，`shardIndex` 按 Bundle 自己的层列表重新编号。

```python
# v1.0.0，关闭 MTP。此模型的 11 个 DSA 层都有 Indexer。
kv = indexer = {3: 0, 7: 1, 11: 2, 15: 3, 19: 4, 23: 5,
                27: 6, 31: 7, 35: 8, 39: 9, 43: 10}
mamba = {layer: j for j, layer in enumerate(i for i in range(45) if i not in kv)}
```

## 3. 开启 MTP 后，UCM 如何拆分 Bundle 并注册 ASU Store

### 第一步：把 Draft 附到 L43

Nightly 的 [混合池组装函数](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L747-L872) 在 KV 和 Indexer 的 Buffer 列表末尾分别追加 Draft。两份映射中的 `43: 10` 都变成 `43: (10, 11)`。下标 10 指向主模型 L43，下标 11 指向 Draft。其余主模型层不变。

| 逻辑层 | KV 下标 | Indexer 下标 | MAMBA 下标 | 最终位置 |
|---|---|---|---|---|
| L3 | 0 | 0 | — | NS 100，分片 0 |
| L39 | 9 | 9 | — | NS 100，分片 9 |
| L43 | (10, 11) | (10, 11) | — | NS 101，分片 0 |
| L44 | — | — | 33 | NS 102，分片 33 |

### 第二步：先合并同源条目，再按每层布局分组

[\_build_pool_bundles()](../../../ucm/integration/sglang/ucm_direct_linker.py#L434) 先比较 `indices_from_pool` 和完整的层映射。KV 与 Indexer 两项均相同，先进入同一组。MAMBA 的索引独立，单独成组。随后按池名排序并通过 [\_entry_layer_schema()](../../../ucm/integration/sglang/ucm_direct_linker.py#L546) 读取片段，按每层的**有序字节数元组**拆分。下面用一张表展开两组的分组结果。

| 来源 | 每层 tensor_size_list（B） | 层列表 | 结果 |
|---|---|---|---|
| KV | `(8448, 262144)` | 3、7、11、15、19、23、27、31、35、39 | `kv_270592x10` |
| KV | `(8448, 8448, 262144, 262144)` | 43 | `kv_541184x1` |
| MAMBA | `(524288, 18432)` | 图中全部 34 个绿色格 | `mamba_542720x34` |

例如 `kv_541184x1` 中，541184 是四个片段的原始字节数之和，1 是 Bundle 中的逻辑层数。即使两个元组总大小相同，片段的大小或顺序不同也会分组。Adapter [按层列表枚举分片](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1068)，所以独立成组的 L43 从分片 0 开始。

### 第三步：从 Bundle 名称到 Namespace

[\_pool_metadata()](../../../ucm/integration/sglang/ucm_direct_linker.py#L389) 为每个成员填写 `store_group`、层布局和设备地址。[Adapter 注册](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L596) 按组校验成员的层集合与页长，然后为每组 [创建一个 Store](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L927)。字典模式下，Adapter 给 [unique_id 追加后缀](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L850)，[AsuStore](../../../ucm/store/asu/cc/asu_store.cc#L185) 取最后一个下划线后的字符串查表。

```text
kv_270592x10      → <hash>_dsa     → kv_ns_ids["dsa"]     → "100"
kv_541184x1       → <hash>_dsamtp  → kv_ns_ids["dsamtp"]  → "101"
mamba_542720x34   → <hash>_mamba   → kv_ns_ids["mamba"]   → "102"
```

```yaml
store_pipeline: ASU
kv_ns_ids:
  dsa: "100"
  dsamtp: "101"
  mamba: "102"
```

编号取自 [示例 YAML](../../../examples/ucm_asu_sglang.yaml)。字典模式下三个组使用不同的非空字符串 ID。若只配置单值 `kv_ns_ids: "100"`，各组使用同一个 Namespace，仍各自生成 Block ID。

### 对照启动日志

07:38:21 的 `UCM pool bundle` 日志中，PID 49550、49990、49926 分别打印了相同的三组数据。以下按一个 rank 统计，不重复累加进程日志。所有字节数均为十进制 B。

| 日志中的 Bundle | 配置 NS | 模型层 | Tensor 数 | 原始分片 | 原始块 | ASU 对齐后分片 | ASU 对齐后块 |
|---|---|---|---:|---:|---:|---:|---:|
| `kv_270592x10` | 100 | 3、7、…、39 | 20 | 270592 | 2705920 | 270848 | 2708480 |
| `kv_541184x1` | 101 | 43 + NextN | 4 | 541184 | 541184 | 541696 | 541696 |
| `mamba_542720x34` | 102 | 34 个 KDA 层 | 68 | 542720 | 18452480 | 542720 | 18452480 |

## 4. 从 Page Key 到 ASU CacheKey

对同一 rank 和同一个前缀页，两个 DSA Store 分别生成自己的 Key。该边界有 KDA 快照时，另有一个 MAMBA Key。下一页更换 Key，偏移从 0 重新计算。

```text
Block ID = MD5(identity + "|" + store_group + "|" + page_key)
CacheKey = MakeAsuKey(Block ID)
```

- `identity` 包含模型标识和 PP rank。混合组的 KDA 状态按 TP 分片，因此本场景还包含 TP rank。不同 TP rank 不应假设共享同一个 Key。
- Python 使用竖线分隔三个字段，生成 16 字节 Block ID。C++ 的 `MakeAsuKey()` 再对 Block ID 做哈希并生成二进制 CacheKey。排查时不要直接拿 MD5 文本与 ASU Key 比较。
- 层号不进入上述哈希。按层下发 I/O 时，使用相同的 Key 和不同的 `shardIndex`。Store 的 `unique_id` 用于实例标识及 Namespace 匹配，与数据块的 CacheKey 分开处理。

参见 [identity](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L693)、[Block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L937) 和 [ASU Key](../../../ucm/store/asu/cc/asu_store.cc#L91)。

## 5. 三个 Store 的 Remote Offset

以下均为相对当前 Key 的 Value 起点的字节偏移。按 [512 B 对齐常量](../../../kv_semantics/include/kv_types.h#L66) 和 [ASU 对齐逻辑](../../../ucm/store/asu/cc/asu_store.cc#L690)，`sglang_l1` 保留每个 Tensor 原始传输长度，远端为每个 Tensor 单独向上对齐。分片内按 Tensor 顺序累加对齐后长度，分片间使用对齐后的跨度。参见 [偏移计算](../../../ucm/store/asu/cc/asu_store.cc#L872) 和 [实际 I/O 参数](../../../ucm/store/asu/cc/asu_store.cc#L1006)。

| Tensor | 按模型与 TP8 计算 | 传输长度 | 远端占位 |
|---|---|---:|---:|
| Indexer（含 scale） | 64 × (128 + 4) | 8448 | 8704 |
| KV | 256 × 512 × 2 | 262144 | 262144 |
| Temporal | 8 × 128 × 128 × 4 | 524288 | 524288 |
| Conv | 3 × 3072 × 2 | 18432 | 18432 |

每个 Indexer 后留出 256 B 空隙。日志中的 `page_block_bytes` 不含这些空隙。表中拆分按该配置推导，可用启动时的 `tensor_bytes` 复核。

### NS 100 · 普通 DSA

一个 Key 放 10 个分片。第 i 个分片起点为 `i × 270848`，模型层号为 `4i + 3`。

| 模型层 | shardIndex | Indexer offset | KV offset |
|---:|---:|---:|---:|
| 3 | 0 | 0 | 8704 |
| 7 | 1 | 270848 | 279552 |
| 11 | 2 | 541696 | 550400 |
| 15 | 3 | 812544 | 821248 |
| 19 | 4 | 1083392 | 1092096 |
| 23 | 5 | 1354240 | 1362944 |
| 27 | 6 | 1625088 | 1633792 |
| 31 | 7 | 1895936 | 1904640 |
| 35 | 8 | 2166784 | 2175488 |
| 39 | 9 | 2437632 | 2446336 |

### NS 101 · 第 43 层和 MTP

同一个 Key 内，先按池名排序，再依次放 Target、Draft。四个片段共用 `shardIndex=0`。

| Tensor | offset | 传输长度 | 数据结束位置（不含） |
|---|---:|---:|---:|
| Target Indexer | 0 | 8448 | 8448 |
| Draft Indexer | 8704 | 8448 | 17152 |
| Target KV | 17408 | 262144 | 279552 |
| Draft KV | 279552 | 262144 | 541696 |

### NS 102 · KDA 状态快照

一个 Key 对应一个状态槽。GPU 端从 [MambaPool](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/memory_pool.py#L922) 的 Temporal 和 Conv 两个数组取同一个槽，按 KDA 层顺序写入远端。第 j 个分片起点为 `j × 542720`，跳过所有 DSA 层。

| 模型层 | shardIndex | Temporal offset | Conv offset |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 524288 |
| 1 | 1 | 542720 | 1067008 |
| 2 | 2 | 1085440 | 1609728 |
| 4 | 3 | 1628160 | 2152448 |
| 5 | 4 | 2170880 | 2695168 |
| 6 | 5 | 2713600 | 3237888 |
| 8 | 6 | 3256320 | 3780608 |
| 9 | 7 | 3799040 | 4323328 |
| 10 | 8 | 4341760 | 4866048 |
| 12 | 9 | 4884480 | 5408768 |
| 13 | 10 | 5427200 | 5951488 |
| 14 | 11 | 5969920 | 6494208 |
| 16 | 12 | 6512640 | 7036928 |
| 17 | 13 | 7055360 | 7579648 |
| 18 | 14 | 7598080 | 8122368 |
| 20 | 15 | 8140800 | 8665088 |
| 21 | 16 | 8683520 | 9207808 |
| 22 | 17 | 9226240 | 9750528 |
| 24 | 18 | 9768960 | 10293248 |
| 25 | 19 | 10311680 | 10835968 |
| 26 | 20 | 10854400 | 11378688 |
| 28 | 21 | 11397120 | 11921408 |
| 29 | 22 | 11939840 | 12464128 |
| 30 | 23 | 12482560 | 13006848 |
| 32 | 24 | 13025280 | 13549568 |
| 33 | 25 | 13568000 | 14092288 |
| 34 | 26 | 14110720 | 14635008 |
| 36 | 27 | 14653440 | 15177728 |
| 37 | 28 | 15196160 | 15720448 |
| 38 | 29 | 15738880 | 16263168 |
| 40 | 30 | 16281600 | 16805888 |
| 41 | 31 | 16824320 | 17348608 |
| 42 | 32 | 17367040 | 17891328 |
| 44 | 33 | 17909760 | 18434048 |

最后一个 Conv 的结束位置为 `18434048 + 18432 = 18452480`，与启动日志一致。

## 6. 为什么回读只要一个 MAMBA Page

同一请求 `36c25b003064457b87d30885e28f91a2` 的关键日志如下，省略进程和源码位置。GET 行是单请求批次。

```text
07:39:11.278252  LOOKUP query_pages=9 hit_pages=9 hit_tokens=2304
07:39:11.280546  CacheMatch total_tokens=2445 hit_hbm_tokens=0 hit_external_tokens=2304
07:39:11.292598  GET completed batch=0 prefetch=False requests=1 group_pages=[('kv_541184x1', 9), ('kv_270592x10', 9), ('mamba_542720x34', 1)]
07:39:11         Prefill batch, #new-token: 141, #cached-token: 2304
```

以上 LOOKUP 和 GET 来自当时的调试版本，当前版本默认日志不包含这两项。

**直接证据是 GET 行最后的 `('mamba_542720x34', 1)`。** 这里的 1 是选定边界后实际回读的状态槽数。它不表示后端只有一个状态，也不表示查询只命中一个 Key。LOOKUP 中的 9 是可恢复的前缀页数。CacheMatch 排除了 HBM 命中，Prefill 确认实际复用了 2304 个 Token。

```text
前缀边界       256      512     …     2048     2304      2445
DSA 两组       页1      页2     …      页8      页9       │
KDA 状态       S1   →   S2     …   →   S8   →   S9       │
恢复用量       两组分别回读页1至页9             只读 S9 → 续算 141 Token
```

KDA 逐 Token 更新递归矩阵，卷积状态还保留后续计算所需的短历史。S9 已包含继续计算第 2305 个 Token 所需的 34 层状态，恢复 S9 后不必从 S1 重新递推。DSA 后续仍可能选中前面任意页的历史 KV，因此两组都要恢复连续前缀。

本次单 rank 共回读 19 个逻辑块，原始负载为 `9 × (2705920 + 541184) + 18452480 = 47676416 B`。按远端布局计算，19 个块合计占位 47704064 B。两者均不代表底层 RPC 次数。

DSA 要求从首个候选页到目标边界的 KV 和 Indexer 连续存在。KDA 需要目标边界的状态快照。最终可恢复边界取两者的交集，不能按 KV 命中长度单独判断。

例如连续两个完整页共 512 个 Token，假设每个候选边界只需要一个 KDA 状态槽，且不考虑调度器的其他限制。

| DSA 页 1、2 | 256 边界状态 | 512 边界状态 | 最长可恢复前缀 |
|---|---|---|---:|
| 均存在 | 缺失 | 存在 | 512 |
| 均存在 | 存在 | 缺失 | 256 |
| 均存在 | 缺失 | 缺失 | 0 |
| 只有页 1 | 存在 | 存在 | 256 |

因此不能假定每个已写入的 DSA 页都有一个已写入的 KDA Key。排查命中率时应同时记录各组的查询结果和实际选择的恢复边界。参见 [UCM 命中策略](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L949)。

## 7. PUT 到底写多少

[树节点卸载](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L3190) 跳过已经保存或正在写入的节点。[MambaComponent](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1233) 对每个有状态且需要卸载的节点，只用 `node.hash_value[-1]` 写一个节点末尾的快照。LOAD 则用 `keys[-1]` 分配一个恢复槽。**一个树节点可以覆盖多页。**

单 rank 上，设两个 DSA 组各新增 P 页，有状态且实际写出的节点数为 M。若写入均成功且无重试，逻辑 PUT 块数为 `2P + M`，原始负载为 `P × 3247104 + M × 18452480` B。

| 场景示例 | 普通 DSA | DSA + MTP | KDA | 合计块数 |
|---|---:|---:|---:|---:|
| 冷写 9 页，一个节点覆盖全部页 | 9 | 9 | 1 | 19 |
| 冷写 9 页，分别在第 8、9 页形成两个待写状态节点 | 9 | 9 | 2 | 20 |
| 冷写 9 页，每页各有一个待写状态节点 | 9 | 9 | 9 | 27 |
| 已命中 9 页，且没有新节点需要保存 | 0 | 0 | 0 | 0 |

本次附件没有 `PUT node` 记录，无法推断冷写时的节点数。2048 Token 的 Prefill 分块也不能直接当成快照边界。重放请求还可能因为新增输出形成新的完整页。

## 8. 核对运行日志

```bash
grep -E 'UCM device-pool topology|AsuStore::(KvNs|ShardSize|BlockSize)' "$LOG"
grep -E 'CacheMatch|Prefill batch' "$LOG"
```

先核对配置中的 `kv_ns_ids` 和日志中的 `KvNs`，再把 `ShardSize/BlockSize` 与第 3 节的对齐后数值比较。此次日志已验证外部缓存命中和实际复用；精度仍需与关闭 UCM 的同输入基线比较。
