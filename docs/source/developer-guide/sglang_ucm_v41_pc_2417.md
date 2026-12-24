# DeepSeek V4.1 前缀缓存案例：输入 2417 个 token，为什么命中 2048 个？

**P9 结束于第 2304 个 token，超过了本次允许复用的上限 2289。** SGLang 只能复用完整页，因此退到 P8 末尾，从第 2049 个 token 继续计算。即使 ASU 里已经有 P9，这次也不会查它。

本次观察到输入 2417、前缀命中 2048，启动日志显示 Decoder Replay 开启、Encoder Replay 关闭。下文按 [启动脚本](../../../examples/sglang_asu_deepseek_v41_mix.sh) 的默认 DSpark 和 2048 tokens 分块，结合每页 256 tokens、SWA 窗口 128 tokens 分析。页号与 token 位置均从 1 开始，区间包含两端。

## 先看第二次请求，为什么要算 369 个 token？

![P9 的最后 15 个 token 和 P10 的 113 个 token 组成尾窗。整页对齐使 P9 前 241 个 token 也要重新计算。](../_static/sglang_v41_2417_boundary.svg)

**第一步，预留尾窗。** Decoder Replay 允许后部层只计算部分位置的 SWA，跨请求复用时，旧缓存未必包含所需的完整状态。对本例这样的普通独立请求，SGLang [预留一个 SWA 窗口](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L3746-L3767)，再[限制可匹配的前缀长度](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/common.py#L200-L212)。上限为 **2417 − 128 = 2289**。其他长度限制与这个上限取较小值。

**第二步，按页生成查询 Key。** 假设 HBM 命中为 0，[外部 Linker 只为完整页生成哈希](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L369-L388)。2289 除以 256 得 8，余 241。于是 P1～P8 进入查询，P9 的前 241 个 token 无法单独组成一个查询对象。

| 输入范围 | 数量 | 第二次请求如何处理 |
| --- | ---: | --- |
| P1～P8，1～2048 | 2048 | 最大候选边界，缓存满足恢复条件后复用 |
| P9 前段，2049～2289 | 241 | 落在复用上限内，因整页对齐而重算 |
| P9 末段，2290～2304 | 15 | 属于预留尾窗 |
| P10 已填部分，2305～2417 | 113 | 属于预留尾窗 |

最终 Prefill 计算 **241 + 15 + 113 = 369** 个 token。脚本的分块大小也恰好是 2048，但分块决定第一次请求在哪些位置可能写出缓存，复用上限和页长决定第二次最多能查到哪一页。

## 四个 Store 怎样共同命中 P8？

下面假设首次请求为冷请求，第二次输入完全相同、HBM 未命中，外部缓存已完成写入。图中给出一组与结果相符的分布，**仅凭 2048 的命中长度无法确定 P7 是否存在，也无法证明 P9 已写入**。

![首次写入、再次查询和恢复示例。两个 SWA Store 命中 P7、P8，只取回 P8。C1、C2 各取回 P1 至 P8。](../_static/sglang_v41_2417_stores.svg)

### 首次 PUT：为什么 SWA 写得少？

第一块处理 2048 个 token，形成 P1～P8。在没有额外保留限制的示例中，[入树前](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1211-L1221) 的 SWA [回收边界](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/common.py#L112-L131) 为 `(2047 - 256) // 256 × 256 = 1536`。P1～P6 的 SWA 可以释放，P7、P8 仍可写出。C1、C2 可写出完整的前八页。

第二块处理 369 个 token，新增完整页 P9 和未满的 P10。若此时提交卸载，P9 可写出。图中只统计输入阶段，不包含 Decode 后续形成的完整页。

### 再次 Exist：先确定哪些边界能恢复

SGLang 导出的 5 个池条目组成 4 个 Bundle。SWA 拆成普通层和带 Draft 的层，C1、C2 各自与对应 Indexer 合并。[分组和 namespace 配置详见设计文档](sglang_ucm_deepseek_v41_flash.md)。

| Store | 查询策略 | 图中返回存在的页 | 恢复到 P8 的必要条件 |
| --- | --- | --- | --- |
| swa1，NS 100 | 逐页 `lookup` | P7、P8 | P8 存在 |
| swa2，NS 101 | 逐页 `lookup` | P7、P8 | P8 存在 |
| c1，NS 102 | 连续前缀 `lookup_on_prefix` | P1～P8 | P1～P8 全部存在 |
| c2，NS 103 | 连续前缀 `lookup_on_prefix` | P1～P8 | P1～P8 全部存在 |

[Adapter 逐组筛选候选边界](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L615-L699)。按表中顺序，第一组将候选从 P1～P8 缩到 P7、P8，第二组保留这两个边界，C1 和 C2 均确认连续前缀覆盖 P8。各参与 rank 共同接受的最大边界是 P8，最终命中 **8 × 256 = 2048** 个 token。

### 恢复 GET：为什么 SWA 只读 P8？

这里有两个位置不同的 128-token 窗口。

| 窗口 | Token 范围 | 用途 |
| --- | --- | --- |
| 输入末尾的重算窗口 | 2290～2417 | 限制本次查询的最远边界，跨 P9 和 P10 |
| P8 恢复点的历史窗口 | 1921～2048 | 从第 2049 个 token 继续计算所需的 SWA 历史，全部位于 P8 |

两个 SWA Store 各读 P8 一页，C1、C2 各读八页，总计 **18 个逻辑页对象**。图中 P7 的 SWA 虽然存在，恢复到 P8 时用不到它。即使 P7 的 SWA 缺失，只要表中四项条件仍满足，P8 仍可恢复。

## 如何用日志核对

在启用了 Fake Backend 调试日志的版本中，按时间分开两次请求，并选同一进程、同一 namespace 对照文件路径。

```bash
grep -E 'CacheMatch|Prefill batch|FakeBackend (PUT|ExistsKey)' "$LOG_FILE"
```

- 先看第二次的 `CacheMatch`。若 `hit_hbm_tokens=0` 且 `hit_external_tokens=2048`，可以按上图核对外部恢复。仅有 `#cached-token: 2048` 时还不能区分 HBM 和 ASU。
- 对比首次 PUT 和第二次 ExistsKey 的文件路径。同一页在不同 Store 中的文件名可以不同。要确认具体页号，需将查询 Key 与有序页列表对应，不能按文件名排序推断。
- 图中单个查询 rank 有 4 批、32 个待查 Key，其中 20 个存在。若两个 SWA Store 都只有 P8 存在，则只有 18 个 Key 命中，仍可恢复 2048 个 token。多 rank 日志需要分别统计，PUT 的 `offset=0` 日志只确认该片段写入成功。
