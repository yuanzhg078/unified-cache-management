# GLM-5.3-Flash 的 SGLang Linker 与 ASU 存储布局

**同一 rank、同一逻辑页的 11 层 DSA KV 和 Indexer 共用一个 ASU CacheKey。** 层号与 Tensor 类型决定 Key 内的字节偏移。KDA 在可恢复的前缀边界保存另一份状态，34 层的 Temporal 和 Conv 共用该边界的另一个 Key。两个 Store 可以使用同一个 Namespace。

本文以 CUDA、单个 PP stage、DCP=1、关闭 MTP 和 HiSparse 的 UcmDirectLinker 为基线。模型为 [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)，不适用于标准版 GLM-5.3。代码基线为 UCM `debug_dsv41@674811fb`（基于 `develop@701d2b63`）和 SGLang [`d743c277c5`](https://github.com/sgl-project/sglang/commit/d743c277c5)。

## 1. 从模型层到 Store

模型共有 45 个主干层，层号从 0 开始。每 3 层 KDA 后接 1 层 DSA，最后第 44 层为 KDA。SGLang 用 Mamba 状态池管理 KDA 的递归状态和短卷积历史。

```text
SGLang HybridLinearKVPool                 UCM Store 分组
│
├─ DSA  11 层
│  ├─ KV       MLA latent             ─┐
│  └─ INDEXER  压缩索引及 scale        ─┴─ DSA 组    11 × 2 个 Tensor 片段
│
└─ KDA  34 层
   └─ MAMBA    Temporal + Conv         ── KDA 组    34 × 2 个 Tensor 片段
```

| DevicePool | 索引来源 | 模型层号 | 一个传输单元 | 命中策略 |
|---|---|---|---|---|
| `kv` | KV | 3、7、11、…、43 | 256 个 Token | `all_pages` |
| `indexer` | KV | 与 KV 相同 | 1 行，含 64 个聚合索引位置 | `all_pages` |
| `mamba` | MAMBA | 其余 34 层，含第 44 层 | 1 个状态槽 | `trailing_pages` |

模型设置 `index_kpool=4` 和 `index_kpool_compress=true`。CUDA 的逻辑页长为 `64 × 4 = 256` 个 Token，完整页边界不会截断 4 个 Token 的聚合组。MAMBA 的 `page_size=1` 表示一次索引一个状态槽，不能据此推断每个 Token 都会落盘。

SGLang 的 [混合池组装函数](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L747) 生成三个条目。UCM 按索引来源和完整的层映射分组，再按每层 Tensor 大小拆分。KV 与 INDEXER 共用索引和映射，所以进入同一个 Bundle。MAMBA 有独立槽号和映射，单独建组。这里的 DSA、KDA 是说明用的组名，实际名称由池名、分片大小和层数组成。

源码见 [UCM 分组逻辑](../../../ucm/integration/sglang/ucm_direct_linker.py#L420) 和 [Store 注册](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L596)。

## 2. CacheKey 怎么生成

同一个前缀边界可以在两个 Store 中使用相同的 SGLang page key。UCM 将 Store 组名加入哈希输入，所以两个组的 Block ID 不同。

```text
SGLang page key
   │
   ├─ MD5(identity | DSA 组名 | page key) → Block ID → ASU CacheKey A
   └─ MD5(identity | KDA 组名 | page key) → Block ID → ASU CacheKey B
```

- `identity` 包含模型标识和 PP rank。混合组的 KDA 状态按 TP 分片，因此本场景还包含 TP rank。不同 TP rank 不应假设共享同一个 Key。
- Python 使用竖线分隔三个字段，生成 16 字节 Block ID。C++ 的 `MakeAsuKey()` 再对 Block ID 做哈希并生成二进制 CacheKey。排查时不要直接拿 MD5 文本与 ASU Key 比较。
- 层号不进入上述哈希。按层下发 I/O 时，使用相同的 Key 和不同的 `shardIndex`。Store 的 `unique_id` 用于实例标识及 Namespace 匹配，与数据块的 CacheKey 分开处理。

源码见 [identity](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L670)、[Block ID](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L914) 和 [ASU Key](../../../ucm/store/asu/cc/asu_store.cc#L91)。

## 3. ASU Remote Offset 怎么算

以下偏移均以字节为单位，从对应 CacheKey 的 Value 起点算起。UCM 使用 `sglang_l1` 布局。设 `A(x) = AlignUp(x, kv::kAlignmentBytes)`，各变量表示当前 rank 每层实际传输的字节数。

| 符号 | 含义 |
|---|---|
| I、K | 一个 DSA 页的 Indexer、MLA KV 大小 |
| T、C | 一个 KDA 状态槽的 Temporal、Conv 大小 |
| S | DSA 远端层跨度，`A(I) + A(K)` |
| R | KDA 远端层跨度，`A(T) + A(C)` |

### DSA 组的 Key A

组内按池名排序，`indexer` 在 `kv` 前。第 i 个 DSA 层对应模型层 `4i + 3`，i 从 0 到 10。

| 模型层 | shardIndex | Indexer offset | KV offset |
|---|---:|---:|---:|
| 3 | 0 | 0 | A(I) |
| 7 | 1 | S | S + A(I) |
| 11 | 2 | 2S | 2S + A(I) |
| … | … | … | … |
| 43 | 10 | 10S | 10S + A(I) |

```text
Key A    [L3 Indexer | L3 KV] [L7 Indexer | L7 KV] ... [L43 Indexer | L43 KV]
起点      0                    S                       10S
总长度    11S
```

例如定位第 7 层的 KV，沿用第 3 层的 Key A，偏移为 `S + A(I)`。直接用模型层号乘 S 会读错位置。

### KDA 组的 Key B

按 KDA 层在组内的顺序编号，跳过 DSA 层。第 j 个 KDA 层的 Temporal 偏移为 `j × R`，Conv 偏移为 `j × R + A(T)`。

| 模型层 | shardIndex | Temporal offset | Conv offset |
|---|---:|---:|---:|
| 0 | 0 | 0 | A(T) |
| 1 | 1 | R | R + A(T) |
| 4 | 3 | 3R | 3R + A(T) |
| 44 | 33 | 33R | 33R + A(T) |

Key B 总长度为 `34R`。两个 Key 各自从零开始。Python 注册日志中的 `page_block_bytes` 为原始负载大小；ASU 逐个对齐 Tensor 后重新计算层跨度和块大小。存在填充时，应以 ASU 对齐后的值计算远端偏移。

源码见 [ASU 对齐处理](../../../ucm/store/asu/cc/asu_store.cc#L692) 和 [BuildSglangL1TensorOffsets](../../../ucm/store/asu/cc/asu_store.cc#L872)。

## 4. 前缀命中与恢复

DSA 要求从首个候选页到目标边界的 KV 和 Indexer 连续存在。KDA 需要目标边界的状态快照。最终可恢复边界取两者的交集，不能按 KV 命中长度单独判断。

例如连续两个完整页共 512 个 Token，假设每个候选边界只需要一个 KDA 状态槽，且不考虑调度器的其他限制。

| DSA 页 1、2 | 256 边界状态 | 512 边界状态 | 最长可恢复前缀 |
|---|---|---|---:|
| 均存在 | 缺失 | 存在 | 512 |
| 均存在 | 存在 | 缺失 | 256 |
| 均存在 | 缺失 | 缺失 | 0 |
| 只有页 1 | 存在 | 存在 | 256 |

因此不能假定每个已写入的 DSA 页都有一个已写入的 KDA Key。排查命中率时应同时记录两个组的查询结果和实际选择的恢复边界。参见 [UCM 命中策略](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L920)。

## 5. ASU Namespace 配置

工作区在上述基线上增加了 GLM 的字典支持。[示例配置](../../../examples/ucm_asu_glm53_flash.yaml) 默认将 DSA 和 KDA 分开，编号需与部署环境一致。

```yaml
store_pipeline: ASU
kv_ns_ids:
  dsa: "100"
  dsamtp: "101"
  mamba: "102"
```

| 配置 | 当前分支行为 |
|---|---|
| 省略 `kv_ns_ids` | 使用传输层默认配置 |
| 字符串 `"100"` | 两个 Store 使用同一个 Namespace，各自生成独立的 Key |
| 字典 | 每个 Store 独占一个 Namespace。关闭 MTP 时使用 100、102，保留 101 |

[注册 Store](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L596) 时，ASU 字典模式按布局追加后缀。已启用的组必须配置互不重复的非空字符串 ID。原生 [ResolveNamespace()](../../../ucm/store/asu/cc/asu_store.cc#L185) 按最后一个下划线后的字符串匹配。

当单层 NextN 的 KV 和 Indexer 都打包到第 43 层时，预期每个 rank 有以下三个 Store。每组独立生成 CacheKey，远端偏移从各自的 0 开始。

| 后缀 | NS | 模型层 | 每层 Tensor 顺序 |
|---|---|---|---|
| `dsa` | 100 | 3、7、…、39，共 10 层 | Indexer、KV |
| `dsamtp` | 101 | 43 和 Draft，合成 1 个分片 | Target Indexer、Draft Indexer、Target KV、Draft KV |
| `mamba` | 102 | 34 层 KDA | Temporal、Conv |

此时第 43 层从 NS 101 的偏移 0 开始，后续 Tensor 的起点为前面各 Tensor 对齐后大小之和。第 3 节中的 `10S` 仅适用于关闭 MTP 的布局。

## 6. 联调与验证范围

建议先关闭 MTP，保持 DCP=1。该模型的压缩 Indexer 不支持 DCP 大于 1，见 [CUDA 页长与 DCP 检查](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py#L223)。

| SGLang 版本 | 适用范围 |
|---|---|
| [v1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L635) | 包含基础混合池组装，拒绝 Packed MTP Draft KV |
| [2026-12-18 Nightly 构建](https://github.com/sgl-project/sglang/actions/runs/50190293347) | 包含混合 MTP 组装逻辑。启用 MTP 后需重新核对分组、分片及偏移 |

候选镜像为 `lmsysorg/sglang-nightly:nightly-dev-cu13-20261218-d743c277`。标签根据构建记录与发布规则推导，未实际拉取。

**已验证的范围**：用官方模型配置和模拟 Buffer 执行过组装测试，覆盖 45 层映射；在 rebase 前的 UCM 分支验证过两组地址计算、按层延迟生成地址与预生成地址一致，以及第二个 KDA 状态缺失时回退到第一页。当前 `test_sglang_direct_preparation.py` 的 30 个测试通过，包括模拟 Store 注册时的字典、单值、缺省 Namespace 和 MTP 拆组。尚未完成真实 CUDA、ASU 写入与读回精度验证。

**实机验收步骤**

1. 检查 `UCM device-pool topology`，单 PP stage 预期为 `layers=45 page_size=256 pools=3 bundles=2`。在 `UCM register pool group` 中核对 DSA 组 22 个片段、KDA 组 68 个片段。
2. 记录两组的 Tensor 实际字节数、ASU 对齐粒度和远端块大小。抽查第 3、7、43 层 DSA 及第 0、4、44 层 KDA 的 Key 和偏移。
3. 用共享前缀长度为 255、256、257、511、512、513 Token 的请求对，追加不同后缀。确认写入完成，清除设备端前缀缓存并保留 ASU 数据，再重放请求。
4. 检查外部命中 Token 数和 KDA 恢复边界，并与关闭外部缓存的基线比较下一 Token 的 logits 或 KL 散度。重点覆盖压缩 Indexer 页边界及恢复后的续算结果。
