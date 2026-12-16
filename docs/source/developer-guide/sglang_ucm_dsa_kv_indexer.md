# SGLang DSA 的 KV、Indexer 与 ASU 存储布局

本文以 SGLang `v0.5.23` 的 DSA 设备池和 UCM `UcmDirectLinker` 的 `sglang_l1` 布局为例。尺寸示例使用旧 GLM-5-FP8 启动脚本的 `--page-size 64`。模型权重精度和运行时 KV cache dtype 分别配置。 [DSA 混部脚本](../../../examples/sglang_asu_mix.sh#L83) · [GLM-5-FP8 模型配置](https://huggingface.co/zai-org/GLM-5-FP8/raw/main/config.json)

## KV 和 Indexer 为什么合成一个 bundle

DSA 的 Indexer 给历史 token 打分并选出 top-k 位置，Attention 再读取这些位置的 MLA KV 来计算输出。Indexer 保存的是 index key 和量化 scale，KV 保存的是 latent 和 RoPE 部分。两份数据分别存放在不同的显存 buffer，覆盖的是同一批 token。

SGLang 创建两个 `DevicePoolEntry`。KV 的 `name` 是 `PoolName.KV`，Indexer 的 `name` 是 `PoolName.INDEXER`。两者的 `indices_from_pool` 都是 `PoolName.KV`，并使用同一个 `layer_mapping`。`indices_from_pool` 指定展开传输时从哪一个逻辑 `PoolTransfer` 取页 key 和设备索引。 [SGLang DSA 池组装](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L411-L459)

### 每层片段尺寸的来源

SGLang 的 `_build_dsa_device_pool_group()` 把已经分配好的 `kvcache.kv_buffer` 和 `kvcache.index_k_with_scale_buffer` 分别传给两个 `DevicePoolEntry`，再把它们装进 `DevicePoolGroup`。`DevicePoolEntry.__init__()` 为每个 tensor 填充 `buffer_meta`，记录 `(基地址, 行步长, 每页字节数)`。 [SGLang 的元数据计算](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L23-L62)

每页字节数用 `buffer.nbytes // buffer.shape[0] * self._row_span` 计算。下面按 BF16 和 64-token 页计算。

- **KV** 的 tensor 一行存一个 token，`rows_are_pages=False`，所以 `_row_span=64`。每行 `1,152 B`，每页是 `1,152 × 64 = 73,728 B`。
- **Indexer** 的 tensor 一行已经存了一整页，`rows_are_pages=True`，所以 `_row_span=1`。每行 `8,448 B`，每页也是 `8,448 B`。

UCM 的 `_entry_layer_schema()` 通过 `entry.layer_mapping[layer]` 找到这一层对应的 buffer 下标，再读取 `buffer_meta` 中每页字节数这一项，也就是 `component[index][2]`。 [UCM 的片段尺寸读取](../../../ucm/integration/sglang/ucm_direct_linker.py#L513)

### UCM 的分组规则

UCM 的 `_build_pool_bundles()` 做两步判断。

1. 按 `(entry.indices_from_pool, layer_mapping)` 分组。层映射比较的是完整的「逻辑层号 → buffer 下标」。DSA 的 KV 和 Indexer 在这一步进入同一组。
2. 在组内按每层的片段尺寸元组拆分。以 BF16 DSA 为例，按池名排序后，每层的元组都是 `(8448, 73728)`，依次是 Indexer 和 KV 的大小。所有层的元组相同，最终形成 **1 个 bundle 和 1 个 Store group**。 [UCM 分组代码](../../../ucm/integration/sglang/ucm_direct_linker.py#L401)

例如 72 层的 BF16 bundle 名为 `kv_82176x72`。`82176` 是每层两个片段的原始字节数之和，`72` 是 bundle 的层数。Store group 是这个布局对应的组名，ASU 的 `kv_ns_id` 由 ASU 配置指定。 [Bundle 命名](../../../ucm/integration/sglang/ucm_direct_linker.py#L51) · [ASU namespace 配置](../../../ucm/store/asu/cc/asu_store.cc#L185)

## Page key、slot ID 和 KVClient key

| 字段 | 用途 |
|---|---|
| `page key` | 由前缀 token 生成的页哈希，标识缓存的内容。 |
| `device_indices` | 这页各 token 当前所在的逻辑 slot ID，供设备池定位显存。 |
| `block_id` | UCM 对缓存身份、Store group 和 page key 做哈希得到的外部对象 ID。 |
| KVClient 的 `key` 和 `offset` | `key` 由 ASU 从 `block_id` 转换得到，`offset` 定位同一对象内部的层和片段。 |

例如一个节点有两页，`keys` 是 `[K0, K1]`。`device_indices` 每 64 个一组，对应 `K0 → [128…191]`、`K1 → [320…383]`。SGLang 展开传输时，DSA 的 KV 和 Indexer 从同一个 KV transfer 拿到同一组 key 和 slot ID。写 `K0` 时，KV 从自己的 buffer 取 `128…191` 对应的 token 行，Indexer 从自己的 buffer 取这组 slot 对应的第 `128 / 64 = 2` 个页行。读回时，同一个 `K0` 可以对应新分配的 slot，比如 `640…703`。 [SGLang 索引转换与传输展开](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L78-L221)

UCM 组装 bundle 的传输时，校验成员的页 key 一致，再按 Store group 和页 key 生成一个 `block_id`。ASU 对一个 shard 的 `owner` 只生成一次 KVClient key，随后为 Indexer 和 KV 分别生成一条 `KVBuffer` 记录。两条记录使用同一个 key，分别携带各自的 GPU 地址、读写长度和对象内偏移。 [页 key 校验](../../../ucm/integration/sglang/ucm_direct_linker.py#L579) · [Block ID 生成](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L580) · [KVClient 记录组装](../../../ucm/store/asu/cc/asu_store.cc#L962)

## 每层每页的大小与 512 B 对齐

GLM-5 的 `kv_lora_rank` 为 512，RoPE 维度为 64，`index_head_dim` 为 128。下表按每页 64 tokens 计算。

| 片段与布局 | 每 token 原始大小 | 每层每页原始大小 | 按 512 B 对齐后的占位 |
|---|---:|---:|---:|
| Indexer | 128 B FP8 index key + 4 B FP32 scale = 132 B | 8,448 B | 8,704 B |
| BF16 KV | `(512 + 64) × 2 = 1,152 B` | 73,728 B | 73,728 B |
| 带 scale 的 FP8 KV | 512 B latent + 16 B scale + 128 B BF16 RoPE = 656 B | 41,984 B | 41,984 B |

FP8 KV 这一行采用 SGLang 每 128 个 latent 元素保存一份 4 B scale 的布局。运行时以实际 KV dtype 和设备池布局为准。 [Indexer 行大小](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/index_key_cache.py#L39-L51) · [带 scale 的 FP8 KV 行大小](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3458-L3475)

在 `sglang_l1` 布局里，一个逻辑页在每层对应一个 shard。每个片段分别向上对齐到 512 B，再相加得到 shard 的占位。每个 ASU block 的占位等于对齐后的 shard 大小乘以层数。下表按无额外 draft 片段的布局计算，72 层和 78 层用于示例。 [ASU 对齐实现](../../../ucm/store/asu/cc/asu_store.cc#L645)

| KV 布局 | 每层 shard 原始大小 | 每层 shard 对齐后大小 | 72 层 block 对齐后大小 | 78 层 block 对齐后大小 |
|---|---:|---:|---:|---:|
| BF16 | 82,176 B | 82,432 B | 5,935,104 B | 6,429,696 B |
| 带 scale 的 FP8 | 50,432 B | 50,688 B | 3,649,536 B | 3,953,664 B |

以 BF16 第 0 层为例，Indexer 从偏移 `0` 开始，实际读写 `8,448 B`。KV 从偏移 `8,704` 开始，实际读写 `73,728 B`。从第 1 层起，每层的起始偏移是 `shardIndex × 82,432`。UCM 启动日志的 `page_block_bytes` 使用原始字节数，所以 72 层 BF16 会显示 `5,916,672 B`。ASU 的对象占位是 `5,935,104 B`，差额是每层 Indexer 的 `256 B` 填充。 [UCM 日志字段](../../../ucm/integration/sglang/ucm_direct_linker.py#L501) · [ASU 片段偏移](../../../ucm/store/asu/cc/asu_store.cc#L836)

## CP 拆层时的共享 block

开启 DSA LayerSplit 时，各 rank 只提交自己持有的层。UCM 用共享的 `block_id_group` 生成全层 block ID，再用**全局层号**作为 `shardIndex`，让各 rank 写入同一个外部 block 的对应位置。各层仍然保存成对的 Indexer 和 KV 片段。 [DSA LayerSplit 的设备池与共享页布局](sglang_ucm_dsa_cache_layer_split_design.md#2-设备池与共享页布局)
