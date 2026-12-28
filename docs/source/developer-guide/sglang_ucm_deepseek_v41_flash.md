# DeepSeek V4.1 Flash 的 SGLang 与 UCM/ASU 适配

本文记录单机 8 卡 H20-3e 上的 `DeepSeek-V4.1-Flash` 混部测试，使用 SGLang `v0.5.23` 和 `UcmDirectLinker`。测试日志已确认服务启动、C1/C2 和 SWA 池注册成功。该次重放在 `/flush_cache` 后仍显示 `hit_external_tokens=0`，所以 ASU 写入和读回命中还需要单独验证。

## 模型与启动配置

### 模型与缓存布局

| 项目 | 本次配置 | 说明 |
| --- | --- | --- |
| 模型 | DeepSeek-V4.1-Flash | 主模型 40 层，层号 0～39 |
| **默认页大小（Page Size）** | **256 tokens** | SGLang v0.5.23 在本次 CUDA 环境中自动设置，日志显示 `page_size=256` |
| SWA 窗口 | 128 tokens | 在页边界恢复窗口时，只需最后 1 页 SWA |
| 投机解码 | DSpark，block size 为 5 | 前 3 个主模型层分别打包对应的 Draft SWA |
| 外部缓存 | UcmDirectLinker | 按节点写入、逐层读回，4 个 Store 分别使用 NS 100～103 |

### 启动脚本默认参数

| 参数 | 默认值 | 脚本设置 |
| --- | --- | --- |
| 部署模式 | Prefill 与 Decode 混部 | `--disaggregation-mode null` |
| GPU 并行 | TP8 / EP8 | `--tp 8 --ep-size 8` |
| 上下文上限 | 8192 tokens | `CONTEXT_LENGTH` |
| Prefill 分块大小 | 2048 tokens（8 页） | `CHUNKED_PREFILL_SIZE` |
| 最大并发请求数 | 4 | `MAX_RUNNING_REQUESTS` |
| 静态显存分配比例 | 80% | `--mem-fraction-static 0.8` |
| Decode CUDA Graph 最大批量 | 4 | `CUDA_GRAPH_MAX_BS_DECODE` |
| Metadata Glue Graph 环境变量 | 0 | `SGLANG_ENABLE_METADATA_GLUE_GRAPH` |
| DSpark 开关 | 开启 | `ENABLE_DSPARK=1` |
| UCM 开关 | 开启 | `ENABLE_UCM=1` |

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

从单个 rank 看，日志里的 `pools=5 bundles=4` 记录了分组前后的数量。**C1 的两个池合成一组，C2 的两个池也合成一组，SWA 的一个池拆成两组。** 所以 UCM 最终创建 `1 + 1 + 2 = 4` 个 Store。

SGLang 用一个 **Pool 条目**（`DevicePoolEntry`）描述一类显存数据。UCM 用一个 **Bundle** 描述一页里哪些数据可以按统一布局放进同一个存储对象。在本文的直连配置下，Adapter 为每个 Bundle 创建一个 **Store**，负责该组所有页的查询和读写。 [SGLang 设备池组装](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L258-L411) · [UCM 池日志](../../../ucm/integration/sglang/ucm_direct_linker.py#L565) · [按组创建 Store](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L310)

![SWA 拆为两组，C1 和 C2 各自合并 KV 与 Indexer，共建四个 Store](../_static/sglang_v41_pools.svg)

### 第一轮：5 个池条目如何按索引来源和层映射合成 3 组？

**C1 KV、C1 Indexer、C2 KV、C2 Indexer 的 `DevicePoolEntry.indices_from_pool` 都是 `PoolName.KV`，日志中显示为 `source=kv`。** 启动日志里的 `ComponentType.FULL` 是缓存树组件名。这个组件交给 Linker 的逻辑传输叫 `PoolName.KV`，四个设备池都从这份传输取页 key 和设备索引。SWA 组件有自己的 `PoolName.SWA` 传输。 [PoolName 定义](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hicache_storage.py#L80-L93) · [逻辑传输展开到设备池](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L172-L205)

在 SGLang v0.5.23 中，`_dsv4_low_ratio_regions()` 逐个返回 C1、C2 的池名、buffer 和层映射。`_build_deepseek_v4_device_pool_group()` 对这些条目统一调用 `add(name, PoolName.KV, device_pool, buffers, layer_mapping)`。其中 `name` 标识数据存在哪个物理池，第二个参数赋给 `indices_from_pool`，指定用哪份索引找到这一页。 [C1/C2 池枚举](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L768-L815) · [设备池字段赋值](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L280-L333)

| 设备池 `entry.name` 的值 | `entry.indices_from_pool` | `layer_mapping`（模型层 → 池内 buffer 下标） | 第一轮分组 |
| --- | --- | --- | --- |
| `swa` | `PoolName.SWA` | `{0: (0, 40), 1: (1, 41), 2: (2, 42), 3: 3, …, 39: 39}` | SWA |
| `deepseek_v4_c1` | `PoolName.KV` | `{20: 0}` | C1 |
| `deepseek_v4_c1_indexer` | `PoolName.KV` | `{20: 0}` | C1 |
| `deepseek_v4_c2` | `PoolName.KV` | `{2: 0, 8: 1, 14: 2}` | C2 |
| `deepseek_v4_c2_indexer` | `PoolName.KV` | `{2: 0, 8: 1, 14: 2}` | C2 |

UCM 把 `layer_mapping` 按模型层号排序，转成可比较的元组 `mapping`，再用下面这行代码分组。**两个池既要从同一份传输取页，又要让每个逻辑层对应相同的池内下标。** [UCM 第一轮分组](../../../ucm/integration/sglang/ucm_direct_linker.py#L485)

```python
grouped.setdefault((entry.indices_from_pool, mapping), []).append(entry)
```

以 P3 的第 8 层为例。C2 的两个池都从同一份 KV 传输取得页号 P3，并用层映射 `8 → 1` 找到各自的第二个 buffer。UCM 把这两个 buffer 中对应 P3 的 KV 和 Indexer 配成一个 shard。

**为什么 C1 和 C2 还要分开？** 和 DSA 一样，每个来源层的 KV 与 Indexer 都能逐层配对。但第 8 层只在 C2 中有映射，第 20 层只在 C1 中有映射。按完整层映射分组后，就得到 SWA、C1、C2 三组。

### 第二轮：为什么一个 SWA 池还要拆成两个 Store？

**开启 DSpark 后，同一个 SWA 池里有两种层布局。** 第 0～2 层每页各有两份 SWA 数据，第 3～39 层每页只有一份。UCM 把这两组层分别放进两个 Bundle，每个 Bundle 创建一个 Store。

#### 从层号找到每页的片段大小

SGLang 把 40 个主模型 buffer 和 3 个 Draft buffer 放在同一个 SWA 池里。以同一页 P3 为例，Linker 先查 `entry.layer_mapping`，确定这一层要读哪些 buffer。

| 主模型层 | 层映射 | P3 在哪些 buffer 中 | 每个片段的原始字节数 |
| --- | --- | --- | --- |
| 第 0 层 | `0 → (0, 40)` | 主模型 `buffer[0]` 和 Draft `buffer[40]` | `(149760, 149760)` |
| 第 3 层 | `3 → 3` | 主模型 `buffer[3]` | `(149760,)` |

[`_entry_layer_schema()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L532) 把单个下标 `3` 也转成元组 `(3,)`，再遍历各组件和下标。它从 `entry.buffer_meta` 的 `component[index][2]` 读取每页片段的字节数，从 `_component_offsets` 读取偏移，返回一组 `(size, offset)`。

#### 从片段大小得到两个 Bundle

[`_build_pool_bundles()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L445) 只取每个片段的 `size`，按原顺序组成元组，用它作为 `by_schema` 的键。遍历 40 层后，SWA 组里只有两个键。

```python
by_schema = {
    (149760, 149760): [0, 1, 2],
    (149760,): list(range(3, 40)),  # 第 3～39 层
}
```

每个键直接成为对应 Bundle 的 **`tensor_size_list`**。它描述一层一页的片段布局。元组求和得到每层的 `shard_size`，对应的层号列表长度就是 Bundle 名称中 `x` 后面的数字。

| Bundle | 每层片段数 | 每层原始大小 | 层数 | 整页片段数 |
| --- | ---: | ---: | ---: | ---: |
| `swa_149760x37` | 1 | 149,760 B | 37 | 37 |
| `swa_299520x3` | 2 | 299,520 B | 3 | 6 |

一个 Store 把一页存成一个 block，每层占一个 shard。[ASU 用固定步长定位每层](../../../ucm/store/asu/cc/asu_store.cc#L857)。UCM 还要求组内各层的片段大小和顺序完全一致。例如 `(299520,)` 和 `(149760, 149760)` 总字节数相同，仍会分成两个 Bundle。

> **如何读懂短后缀**　`swa1` 和 `swa2` 中的数字表示每层片段数，与 Store 创建顺序无关。Linker 先按完整元组分组，Adapter 再用 `len(layer_tensor_size_list)` 生成 SWA 后缀。若后缀重复，Adapter 在注册第二个同名后缀的组时报错。若 YAML 缺少对应的键，AsuStore 在初始化该组时报错。

因此 SWA 需要两个 Bundle。C1 和 C2 各自组内的片段布局一致，各保留一个 Bundle。关闭 DSpark 且保留当前页式 SWA 布局时，预计 40 层 SWA 可以合成一组，拓扑变为 `pools=5 bundles=3`。

### SWA 名称里的 149760 和 299520 怎么算？

**149,760 B 是 SGLang 导出的一层 SWA 的一页大小。** 前 3 层还各自带一份同样大小的 Draft SWA，所以每层合计 299,520 B。下面按本文 H20 上的 SGLang v0.5.23、`KVLayout.V4` 和每页 256 个 token 计算。其他后端或 KV 编码的页大小可能不同。 [布局选择](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L182-L218)

#### 每条 KV 占 584 B

| 组成 | 计算方式 | 大小 |
| --- | --- | ---: |
| NoPE 分量 | 448 维 FP8，每维 1 B | 448 B |
| RoPE 分量 | 64 维 BF16，每维 2 B | 128 B |
| NoPE 量化系数 | 每 64 维共用 1 个 1 B 的 scale，448 ÷ 64 = 7 | 7 B |
| 行内填充 | 紧随量化系数 | 1 B |
| **合计** | **448 + 128 + 7 + 1** | **584 B** |

#### SGLang 按页对齐，UCM 按层求和

SGLang 把每个 KV 页的大小向上取整到 576 B 的整数倍。UCM 从设备池元数据读取已对齐的片段大小，将同一层的片段相加，用这个和生成 Bundle 名称。 [SGLang 行宽与页大小](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L274-L297) · [UCM 按层求和](../../../ucm/integration/sglang/ucm_direct_linker.py#L505)

| 步骤 | 计算 | 结果 |
| --- | --- | ---: |
| 256 条 KV | 584 × 256 | 149,504 B |
| SGLang 补齐整页 | ⌈149,504 ÷ 576⌉ × 576 = 260 × 576 | 149,760 B |
| 第 3～39 层，每层一个片段 | 149,760 × 1 | **149,760 B** |
| 第 0～2 层，每层两个片段 | 149,760 × 2 | **299,520 B** |

整页多出的 256 B 是页级填充。因此用页大小除以 token 数得到的 **585 B 是平均占用**，单条 KV 的布局仍为 584 B。

#### ASU 再按片段对齐

ASU 为每个片段单独预留 512 B 的整数倍空间。单个 SWA 片段占用 ⌈149,760 ÷ 512⌉ × 512 = **150,016 B**。打包 Draft 时，两份片段各补 256 B，合计 **300,032 B**。这一步决定对象内的偏移，Bundle 名称和日志仍使用 SGLang 导出的大小。

### 如何读懂 Store 名称和日志中的大小

以 `deepseek_v4_c2_83584x3` 为例，`83584` 是每层 KV 和 Indexer 的原始字节数之和（`74,880 + 8,704`），`x3` 对应第 2、8、14 层。一页共 3 个 shard、6 个片段，日志显示 `page_block_tensors=6` 和 `page_block_bytes=250752`。这 6 个片段共用该页的一个 C2 key。 [组名生成](../../../ucm/integration/sglang/ucm_direct_linker.py#L62)

下表对应测试日志中的 `pools=5 bundles=4`。层号从 0 开始，所有大小以字节计。每页的各片段分别向上按 **512 B** 对齐，对齐后的尺寸用于计算 ASU 对象偏移，实际读写长度取片段原始尺寸。`page_block_bytes` 日志打印的是各片段的原始字节数之和。 [Bundle 日志](../../../ucm/integration/sglang/ucm_direct_linker.py#L580) · [ASU 逐片段对齐](../../../ucm/store/asu/cc/asu_store.cc#L645)

| Store group | 主模型层 | 每层片段 1（原始 → 对齐） | 每层片段 2（原始 → 对齐） | 对齐后每层 shard | 对齐后每页 block |
| --- | --- | --- | --- | ---: | ---: |
| `swa_149760x37` | `3～39` | 主模型 SWA `149,760 → 150,016` | — | 150,016 | 5,550,592 |
| `swa_299520x3` | `0～2` | 主模型 SWA `149,760 → 150,016` | Draft SWA `149,760 → 150,016` | 300,032 | 900,096 |
| `deepseek_v4_c1_167168x1` | `20` | KV `149,760 → 150,016` | Indexer `17,408 → 17,408` | 167,424 | 167,424 |
| `deepseek_v4_c2_83584x3` | `2、8、14` | KV `74,880 → 75,264` | Indexer `8,704 → 8,704` | 83,968 | 251,904 |

TP8 对应每 rank 4 个 Store 实例，共 32 个本地实例。

### 四个 Store 分别使用哪个 ASU namespace

启动前，在公共 YAML 中只启用 DeepSeek V4.1 Flash 的整段 `kv_ns_ids`，注释掉另外两段。从仓库根目录执行 `bash examples/sglang_asu_deepseek_v41_mix.sh`，默认开启 DSpark，使用 [V4.1 的 fake ASU 配置](../../../examples/ucm_asu_sglang.yaml)。各 rank 和各 Store 共用同一份字典。

```yaml
kv_ns_ids:
  swa1: "100"
  swa2: "101"
  c1: "102"
  c2: "103"
```

只有 ASU 使用字典形式的 `kv_ns_ids` 时，[Adapter](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L273) 才在原有的 32 位十六进制哈希后追加短后缀。SWA 按每层片段数命名，C1、C2 按池名 `deepseek_v4_c1`、`deepseek_v4_c2` 识别。Bundle 名称和 Block ID 的计算保持不变。

例如，SWA + Draft 的 `unique_id` 为 `<hash>_swa2`。[AsuStore](../../../ucm/store/asu/cc/asu_store.cc#L200) 取最后一个下划线后的 `swa2`，查到逻辑 namespace 名称 `"101"`。下文的 NS 编号均指字符串名称。要隔离四组数据，请为四个键配置不同的字符串。启动时可核对 `AsuStore::KvNs` 日志。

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

SGLang 在查询阶段提供页 key，在读写阶段补充设备 slot。C1 和 C2 从 `PoolName.KV` 传输取 key，`PoolName.SWA` 传输从同一串页哈希中取它覆盖的尾部页。比如同一个 FULL 尾页 `P3`，C1、C2 和两组 SWA 都可以拿到 `P3` 作为 `page key`。UCM 把缓存身份、`store_group` 和页 key 一起哈希，所以最终得到 4 个不同的 `block_id`。在 **同一个 Store** 内，一个页只有一个 KVClient key，层和片段由 `offset` 定位。 [SWA 尾页取 key](https://github.com/sgl-project/sglang/blob/v0.5.23/rust/sglang-radix-tree/src/components/swa.rs#L1027-L1053) · [UCM 生成 block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L628) · [ASU 组装 KVClient 请求](../../../ucm/store/asu/cc/asu_store.cc#L962)

### 同一个 page key 对应几个 KVClient key

**计算单位是一个页在一个 Store group 里的对象。** 同组的 KV、Indexer 和各层 shard 共用一个 KVClient key。不同 Store group 即使拿到同一个 `page key`，也会生成各自的 `block_id`。 [UCM 的分组键](../../../ucm/integration/sglang/ucm_direct_linker.py#L480) · [Store group 参与生成 block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L628)

| 布局 | 这一页的数据打包到哪里 | KVClient key 数量 |
| --- | --- | ---: |
| DSA | `KV + Indexer` 都在同一个 bundle，各层及片段靠对象内 offset 区分 | 1 |
| V4.1 C1/C2 | C1 的 KV 和 Indexer 共用 C1 key，C2 的 KV 和 Indexer 共用 C2 key | 2 |
| V4.1 开 DSpark 且这一页也提交了 SWA | C1、C2 各一份，两组 SWA 也各一份 | 4 |

### 从 P3 的 C2 对象定位第 8 层 Indexer

查询 P3 的 C2 key 时，ASU 检查整个对象是否存在。读回第 8 层时，UCM 再用对象内的偏移量分别定位 KV 和 Indexer。

![P3 的 C2 对象按第 2、8、14 层排列。第 8 层的 KV 和 Indexer 合计 83,584 B，对齐后占 83,968 B。](../_static/sglang_v41_c2_shard.svg)

第 8 层排在第二位。先跳过第 2 层的 83,968 B，再跳过第 8 层对齐后的 KV 区域（74,880 + 384 B），就得到 Indexer 的起点 **159,232 B**。从这里读取 8,704 B，写入 C2 Indexer 池的 `buffer[1]`。 [ASU 层内偏移](../../../ucm/store/asu/cc/asu_store.cc#L836)

## 一次前缀缓存查询从 SGLang 到 AsuStore 怎么走

在本文的 TP8、DSpark、纯 ASU 配置下，**单个 rank 首次查询时，如果四组均参与、候选边界始终非空，每组各提交一次批量查询，共 4 次 KVClient `QueryAsync()`**。每批可包含多个页 key。查询只确定能恢复到哪一页，后续 GET 才把 KV 和 Indexer 读回 HBM。

| Bundle | namespace | Python Store 接口 | AsuStore 路径 | 该组对恢复边界的要求 |
| --- | ---: | --- | --- | --- |
| SWA，主模型第 3～39 层 | 100 | `lookup()` | `Lookup → QueryBlocks` | 窗口覆盖的页都有这 37 层的 SWA 对象 |
| SWA，主模型第 0～2 层及 Draft | 101 | `lookup()` | `Lookup → QueryBlocks` | 窗口覆盖的页都有主模型与 Draft 打包的对象 |
| C1 KV + Indexer | 102 | `lookup_on_prefix()` | `LookupOnPrefix → QueryPrefix` | 从待查首页到边界的 C1 对象连续存在 |
| C2 KV + Indexer | 103 | `lookup_on_prefix()` | `LookupOnPrefix → QueryPrefix` | 从待查首页到边界的 C2 对象连续存在 |

### 单个 rank 内的四组查询如何串行执行

**同一 rank 内，Adapter 等上一组返回并更新候选边界后，才向下一组提交查询。** 一组内的多个页 key 合批提交。不同 TP rank 可以同时执行各自的查询，最后由 SGLang 汇总结果。

一次查询沿着下面的调用链进入存储后端，结果沿原路返回。

**SGLang → UcmDirectLinker → Adapter → PipelineStore → AsuStore → KVClient**

下图以 6 个待查页为例。Adapter 按 Linker 的 Bundle 顺序逐组查询，NS 编号标识每批查询的目标。

![单 rank 按顺序查询 NS 100、101、102、103，每批等待上一批返回](../_static/sglang_v41_lookup.svg)

### 为什么最后一批只查 4 页？

假设显存里没有命中，SGLang 从请求中取出 6 个完整页，依次记为 P1～P6。如果显存已有前缀，P1 就从那段前缀之后算起。剩余内容凑不满一页时，无需查询 ASU。

**前两批查 SWA，找出可以恢复窗口的位置。** 两组 SWA 都允许在 P4 和 P6 恢复。此时仍有机会复用全部 6 页，所以第三批要查到 P6。

**第三批查 C1，排除 P6。** C1 只连续命中 5 页。虽然 C1 覆盖 P5，但前两批已经排除了 P5，三个 Store 共同允许的最远位置就只剩 P4。

**第四批查 C2，只需确认 P1～P4。** 即使 C2 的 P5、P6 都存在，也无法把共同命中范围延长到 P4 之后。

这就是同一 rank 逐组等待的取舍。每一批都要等上一批返回，但可以少查一些页。如果某一批排除了所有候选位置，后续批次就可以跳过。

### 为什么 SWA 和 C1/C2 用两种查询接口？

假设某个 Store 只有 P3 缺失，其他五页都在。

| 查询方式 | P1 | P2 | P3 | P4 | P5 | P6 |
| --- | --- | --- | --- | --- | --- | --- |
| ASU 中是否存在 | 有 | 有 | 缺失 | 有 | 有 | 有 |
| C1/C2 能否连续恢复到这里 | 能 | 能 | 不能 | 不能 | 不能 | 不能 |
| SWA 能否在这里恢复窗口 | 能 | 能 | 不能 | 能 | 能 | 能 |

C1/C2 需要从 P1 开始连续命中。P3 断开后，最长前缀就停在 P2。

SWA 只检查每个候选位置之前的窗口。本文的窗口是 128 个 token，一页有 256 个 token，因此在页边界处只需最后一页。P3 缺失仍允许恢复到 P6。为了找到所有可恢复的位置，SWA 会一次查询这 6 页各自的存在状态。

### 六页示例与跨 rank 汇总

回到前面的四批查询。图中每行的勾表示截至这一轮，**所有已查询的组都允许在该页结束**。例如 C1 连续命中了 5 页，但它与两组 SWA 共同保留的终点只有 P4。

![候选边界由 P2、P4、P6 缩至 P4、P6，最后只保留 P4](../_static/sglang_v41_boundaries.svg)

单个 rank 共查了 **4 批、22 个 key**，四批分别包含 6、6、6、4 个 key。恢复到 P4 需要前四页的 C1 和 C2，以及 P4 的两组 SWA。

SGLang 对各 rank 的候选位置取交集，选出最远的共同位置。若各 rank 都能恢复到 P4，本例就能复用 **4 × 256 = 1024 个 token**。

### 怎么从日志判断命中了多少？

实际重放请求的日志节选如下。

```text
[CacheMatch] total_tokens=5899 hit_hbm_tokens=0 hit_external_tokens=4096
```

这次显存命中为 0，外部缓存恢复了 **16 页**，剩余 **1803 个 token** 需要 Prefill。每个请求只记录首次匹配。要判断是哪组限制了命中长度，还需要查看 C1/C2 的连续命中页数和两组 SWA 的逐页结果。

### 一次请求会提交多少次查询？

纯 ASU 配置下，每个 TP rank 独立查询。如果 8 个 rank 都完整查询四组一次，KVClient 共收到 **8 × 4 = 32 次提交**。传输层还会根据路由和批次大小决定发包数。

同一请求可能多次匹配。续查时，C1/C2 先复查上次共同命中的最后一页，若这一页失效就从头补查。SWA 仍检查整个候选范围。

| 想统计什么 | 启用指标后查看 |
| --- | --- |
| Store 查询调用次数 | `asu_lookup_requests_total` |
| SWA 逐页查询的 block 数 | `asu_lookup_query_blocks_total` |
| C1/C2 前缀查询的 block 数 | `asu_lookup_prefix_query_blocks_total` |

### 查询链路源码索引

| 环节 | 实现细节 | 源码 |
| --- | --- | --- |
| SGLang 选页 | match 根据显存命中长度计算剩余完整页的哈希，交给 FULL 和 SWA 组件 | [SGLang v0.5.23 的 match](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L268-L296) |
| Linker 分组 | 将逻辑传输展开到设备池，校验同组页 key 和命中策略一致。查询阶段跳过 GPU 地址表 | [Linker 入口](../../../ucm/integration/sglang/ucm_direct_linker.py#L774) · [按 Bundle 组装](../../../ucm/integration/sglang/ucm_direct_linker.py#L658) |
| Adapter 筛选 | 对缓存身份、组名和页 key 做 MD5，按当前最远候选位置截取页列表 | [生成 block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L628) · [候选筛选](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L657) |
| Pipeline 转交 | Python 拼接同组 block ID，C++ 绑定转交后端，AsuStore 转为 64 位 key | [Python 接口](../../../ucm/store/pipeline/connector.py#L108) · [C++ 绑定](../../../ucm/store/pipeline/cpy/pipeline_store.py.cc#L226) · [ASU key 转换](../../../ucm/store/asu/cc/asu_store.cc#L95) |
| ASU 提交 | QueryAsync 返回任务 ID 后立即 Wait。超时按该批未命中处理 | [AsuStore 查询入口](../../../ucm/store/asu/cc/asu_store.cc#L337) · [提交与等待](../../../ucm/store/asu/cc/asu_store.cc#L898) |
| 连续前缀 | 返回连续命中的末页下标，零命中返回 −1。Adapter 加 1 得到页数 | [QueryPrefix](../../../ucm/store/asu/cc/asu_store.cc#L377) |
| 滑动窗口 | 根据逐页存在标记和窗口大小筛选可恢复位置 | [QueryBlocks](../../../ucm/store/asu/cc/asu_store.cc#L915) · [窗口筛选](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L643) |
| 跨 rank 同步 | 对候选掩码做 MIN 归约，得到各 rank 的交集 | [查询 rank 选择](../../../ucm/integration/sglang/ucm_direct_linker.py#L347) · [SGLang 跨 rank 同步](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L288-L335) |
| 增量查询 | 记录上次命中边界，复查失败时从头查询 | [续查条件](../../../ucm/integration/sglang/ucm_direct_linker.py#L801) · [边界失效处理](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L688) |
| 日志和指标 | 区分请求数、查询批次和每批的 block 数 | [日志去重](../../../ucm/integration/sglang/patch/cache_match_logging.py#L42) · [AsuStore 指标](../../../ucm/store/asu/cc/asu_store.cc#L337) |

## 节点 offload 与普通 PUT

模型先把计算出的 KV 写入显存。缓存树选中一个节点后，UCM 才开始把这个节点的页写到 ASU。

**选页。** SGLang 锁住待写出的节点。C1/C2 使用完整前缀页，SWA 只写该节点仍保留的完整窗口页。每份传输都带有页 key 和显存位置。

**提交写入。** Linker 按 rank 分配任务，后台线程根据页和层映射生成地址表。设备事件保证 ASU 读取时数据已就绪。每个 Store 各提交一个任务，一批可以包含多页、多层。各组传输可以重叠。

**确认完成。** 后台线程检查本节点所有任务的结果，按节点入队顺序返回。SGLang 汇总相关 rank 的状态，全部成功才标记节点已写入外部缓存，处理完确认消息后释放节点锁。

以开 DSpark 的四组布局举例，若缓存树这次给出 FULL 页 `[P1, P2, P3]` 和 SWA 页 `[P2, P3]`，各组最终写入的内容如下。缓存树可能按多个节点任务提交这些页。

| Store group | 使用的页 key | 每页写哪些 shard |
| --- | --- | --- |
| C1 | `P1、P2、P3` | 第 `20` 层的 KV 和 Indexer，1 个 shard |
| C2 | `P1、P2、P3` | 第 `2、8、14` 层的 KV 和 Indexer，3 个 shard |
| SWA 普通组 | `P2、P3` | 主模型第 `3～39` 层的 SWA，37 个 shard |
| SWA + Draft 组 | `P2、P3` | 主模型第 `0～2` 层各带一份 draft SWA，3 个 shard |

C1/C2 只写来源层的物理缓存。后续消费层依赖同一份数据，所以 PUT 时也无需为这些层另外保存一份。SWA 保存的是各层自己的数据，窗口决定哪些**页**被提交，bundle 决定每个写出的页包含哪些**层**。 [SGLang 的 C1/C2 来源层和物理池](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py#L805-L861)

### PUT 源码索引

| 环节 | 源码 |
| --- | --- |
| 启动与提交 | [启动脚本的 linker 配置](../../../examples/sglang_asu_deepseek_v41_mix.sh#L57) · [UCM 按组提交 dump](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L869) |
| 选页与加锁 | [SGLang 处理 BackupKV](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1409-L1413) · [节点锁与 offload](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L501-L525) · [SWA 写出选页](https://github.com/sgl-project/sglang/blob/v0.5.23/rust/sglang-radix-tree/src/components/swa.rs#L1027-L1053) |
| 地址与任务 | [UCM 的入队、rank 分配与写入提交](../../../ucm/integration/sglang/ucm_direct_linker.py#L1023) · [ASU 组装写入描述符](../../../ucm/store/asu/cc/asu_store.cc#L962) |
| 确认与解锁 | [UCM 轮询并返回结果](../../../ucm/integration/sglang/ucm_direct_linker.py#L1132) · [SGLang 跨 rank 汇总](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3651-L3668) · [节点确认和解锁](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L555-L562) |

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

**先分配显存。** 外部前缀命中后，SGLang 为完整前缀页和所需的 SWA 尾页分配目标位置。调度器给本批加载分配计数器，把页 key 和目标位置交给后台线程。

**再按层提交。** 后台线程按第 0～39 层的顺序提交读取。每一层只访问存有该层数据的 Store。前一层还在传输时，后续层也可以提交。

**模型等到当前层的数据齐全就能继续。** 例如第 8 层要等 SWA 和 C2 两项都完成。第 9 层可以直接复用已经读回的 C2，只需要再等自己的 SWA。

| 模型层 | 后台为该层提交的 ASU GET | 前向怎么用数据 |
| --- | --- | --- |
| 第 8 层 | SWA 普通组 shard `5`、C2 shard `1` | 等本层 SWA 和 C2 都到齐，然后消费来源层 8 的 C2 buffer |
| 第 9 层 | SWA 普通组 shard `6` | 读取自己的 SWA，在 HBM 复用第 8 层的 C2 KV 和 Indexer |
| 第 20 层 | SWA 普通组 shard `17`、C1 shard `0` | 等本层 SWA 和 C1 都到齐，随后第 `21～39` 层可在 HBM 复用来源层 20 的 C1 数据 |

### GET 源码索引

| 环节 | 源码 |
| --- | --- |
| 分配与调度 | [SGLang 提交加载](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L413-L448) · [UCM 启动逐层加载](../../../ucm/integration/sglang/ucm_direct_linker.py#L849) |
| 按层提交 | [按层准备 GET](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L815) · [组内 shard 编号](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L784) · [UCM 读取线程](../../../ucm/integration/sglang/ucm_direct_linker.py#L872) |
| 等待就绪 | [UCM 完成层计数](../../../ucm/integration/sglang/ucm_direct_linker.py#L925) · [SGLang 注册 counter](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/registry.py#L214-L219) · [SGLang 的等待点](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1848-L1853) |
| 选择 Store | [按逻辑层选 Store 任务](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L976) |

## Decoder 与 Encoder SWA bounded replay

以本文的 V4.1 Flash、CUDA、SGLang v0.5.23 和开启 DSpark 的配置为例。**Decoder Replay 减少长输入在后部层的 SWA 计算。Encoder Replay 让主模型和 Draft 的 SWA 都无需写入 ASU，代价是复用外部前缀时要重建窗口。**

| 场景 | Prefill 或恢复时如何处理 SWA | 导出 Pool / Bundle | 每个 rank 使用的 ASU namespace |
| --- | --- | --- | --- |
| 两者都关 | 主模型各层为完整输入计算 SWA，按窗口回收旧页，仍保留的完整页可写入 ASU | 5 / 4 | 100、101、102、103 |
| 只开 Decoder Replay | 后部层只处理回放尾窗，仍导出页式 SWA | 5 / 4 | 100、101、102、103 |
| 启用 Encoder Replay | GPU 按请求维护窗口，外部前缀命中后回放重建 SWA | 4 / 2 | 102、103 |

### DSpark 和 Replay 组合下会用到哪些后缀？

**只开 Decoder Replay 时，SWA Bundle 的数量仍取决于 DSpark。** 关闭 DSpark 时没有 Draft 片段，因此只用 `swa1`。启用 Encoder Replay 时，主模型和 Draft 的 SWA 都不导出，两个 SWA 后缀都用不到。

| DSpark | Replay | 预期使用的短后缀 | Store 数 |
| --- | --- | --- | ---: |
| 关 | 不开 | `swa1`、`c1`、`c2` | 3 |
| 关 | 只开 Decoder | `swa1`、`c1`、`c2` | 3 |
| 开 | 不开 | `swa1`、`swa2`、`c1`、`c2` | 4 |
| 开 | 只开 Decoder | `swa1`、`swa2`、`c1`、`c2` | 4 |
| 关 | 启用 Encoder | `c1`、`c2` | 2 |
| 开 | 启用 Encoder | `c1`、`c2` | 2 |

六种组合共用上面的字典，未导出的组不创建 Store。启动日志已确认开启 DSpark、使用页式 SWA 时为 `pools=5 bundles=4`。其余拓扑根据源码和本文的单片段主模型 SWA 布局推导，未逐项在 GPU 上实测。

### Decoder Replay 如何减少计算

以 4096 个输入 token 为例。**窗口宽度**决定一个位置向前看多远，**计算范围**决定哪些位置需要执行这层 SWA。常规 Prefill 即使每个位置只看附近的 128 个 token，仍需逐个处理全部 4096 个位置。

开启 Decoder Replay 后，第 0～19 层仍处理完整输入。第 20～39 层只为后续生成需要的尾部位置执行 SWA，窗口外的早期位置可以跳过。第 20 层另有专门路径写入完整输入的 C1 来源 KV。实际尾部计算范围受分块、命中边界和回放策略影响，不能直接用 128 推算每次执行的 token 数。普通跨请求复用还会留出尾窗重算。 [后部层与来源 KV](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/deepseek_v4.py#L3868-L3903) · [前缀匹配与重算](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3746-L3769)

### Encoder Replay 命中后如何恢复窗口

假设第二次请求复用上一条请求的前缀，且本地 HBM 已清空。两条路径都要为接下来的推理准备好 SWA 窗口。

```{mermaid}
flowchart TD
    A["第二次请求匹配外部前缀"] --> B["页式 SWA"]
    A --> C["Encoder Replay"]
    B --> D["查 C1、C2 连续前缀和两组 SWA 尾页"]
    C --> E["只查 C1、C2 连续前缀"]
    D --> F["从 ASU 读回 C1、C2 和所需 SWA 尾页"]
    E --> G["从 ASU 读回 C1、C2"]
    G --> H["回放尾部 token，在 GPU 重建 SWA 窗口"]
    F --> I["窗口就绪，继续推理"]
    H --> I
```

Encoder Replay 下，SGLang 跳过主模型 SWA 及与它打包的 Draft SWA，GPU 上仍保留当前请求所需的窗口。四个导出池是 C1 KV、C1 Indexer、C2 KV、C2 Indexer。UCM 将它们合成 C1 和 C2 两组，因此 ASU 只对 NS 102、103 执行 PUT、查询和 GET。 [窗口分配](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L1050-L1057) · [SGLang 设备池导出](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L255-L333)

沿用[四组 namespace 配置](../../../examples/ucm_asu_sglang.yaml)即可。每个 rank 完整查询一轮时，保留两次 `lookup_on_prefix()`，省去两次 SWA `lookup()`。若要验证四个 namespace 的 PUT/GET，应使用页式 SWA 并确认日志出现四组 Store。

### 页式 SWA 示例，768 tokens 一次 Prefill 的 P1、P2、P3

设一个冷请求一次 Prefill 算完 768 tokens，接着进入 Decode，且用默认的窗口外页回收。入树前 `pre_len=768-1=767`，保留长度按页取 `max(128,256)=256`。回收边界 `767-256=511` 再向下对齐到 `256`。所以 **P1 的 SWA 被释放，P2/P3 的 SWA 仍可提交 offload**。P1 的 C1/C2 仍可写。这个例子描述首次 checkpoint 的写入；只在某一边界读回时，SWA 查询的是该边界所需的尾页。 [入树前释放窗口外页](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1211-L1221) · [回收边界公式](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/common.py#L108-L138)

在 Decoder Replay 下，若 P2 完全落在回放尾窗之外，第 `20～39` 层没有为 P2 生成有效的 SWA KV。若 P2 被选中写出，开启 DSpark 时 UCM 仍按 `swa_149760x37` 和 `swa_299520x3` 两组固定布局提交 buffer，因为 UCM 是按 `bundle.layers` 构造地址。ASU 的 P2 key 存在只说明该 block 存在，各层各行的计算有效性由 SGLang 的 replay 与匹配规则处理。 [UCM 的逐层地址表](../../../ucm/integration/sglang/ucm_direct_linker.py#L655) · [SGLang 的重算说明](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3746-L3769)

## 参考知识：C1 和 C2 如何压缩 KV

**C1 和 C2 中的数字表示一条 KV 对应多少个原始 token。** C1 保留每个 token 的独立表示，C2 将相邻两个 token 的表示合成一条。两者沿序列方向保存的行数不同，在本文的缓存布局下，每行占用的字节数相同。

### 8 个 token 会生成几条 KV？

同一段输入在 C1 来源层产生 8 行 KV，在 C2 来源层产生 4 行。图中每个 C2 方块对应上方两个输入位置，两个来源层分别计算各自的 KV。

![T0 到 T7 在 C1 中分别保存，在 C2 中两两合成 KV01、KV23、KV45、KV67。](../_static/sglang_v41_compression.svg)

以 C2 的 `KV01` 为例，模型先为 T0、T1 分别计算 KV 向量和门控分数。对向量的每个维度，Softmax 将两个 token 的分数转换为一对和为 1 的权重，再按权重求和。例如某一维的两个值为 10 和 20，权重为 0.7 和 0.3，合并后该维的值就是 `10 × 0.7 + 20 × 0.3 = 13`。其他维度可以有不同的权重。 [SGLang 的投影与成对加权实现](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py#L136-L158)

C1 让 Indexer 能按单个 token 的粒度选择历史位置。C2 让一个候选位置覆盖两个 token，同样长度的历史只需保存一半的 KV 行和 Indexer 条目。两者都从 `PoolName.KV` 取得同一批原始页的索引，再按各自的压缩比例定位页内数据。

### 为什么 C2 单层减半，整个 Bundle 却更大？

一个 256-token 页对应 256 条 C1 KV 或 128 条 C2 KV。两者的 KV 行宽都是 584 B，SGLang 分别对各自的 KV 页做 576 B 对齐。下表计算到 UCM 日志中的大小为止。

| 计算项 | C1 | C2 |
| --- | ---: | ---: |
| 每层每页的 KV 行数 | 256 | 128 |
| KV 页对齐前 | 584 × 256 = 149,504 B | 584 × 128 = 74,752 B |
| SGLang 对齐后的 KV 页 | 260 × 576 = 149,760 B | 130 × 576 = 74,880 B |
| 每层 Indexer（68 B/条） | 17,408 B | 8,704 B |
| 每层 shard | 167,168 B | 83,584 B |
| 来源层 | 第 20 层 | 第 2、8、14 层 |
| 每页 Bundle 的 `page_block_bytes` | 167,168 × 1 = **167,168 B** | 83,584 × 3 = **250,752 B** |

因此日志中的 `deepseek_v4_c1_167168x1` 和 `deepseek_v4_c2_83584x3` 可以按「每层原始字节数 × 来源层数」读取。C2 每层大小是 C1 的一半，来源层数是 3 倍，合计为 C1 的 **1.5 倍**。ASU 逐片段按 512 B 对齐后，两个对象分别占 167,424 B 和 251,904 B。
