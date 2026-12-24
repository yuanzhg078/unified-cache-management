# DeepSeek V4.1 Flash 与 GLM-5.3-Flash 的缓存卸载、命中和加载

**如果命中 10 个完整页，DeepSeek 恢复的 128 个 Token 在 P10 的后半页。** P9 的后半页对应命中 9 页。两种情况都按整页从 ASU 读取 SWA。

下文按一个 TP rank 计算，假设本地 HBM 无命中、远端写入成功且未淘汰。每页 256 个 Token，页号从 P1 开始，Token 偏移从 0 开始，区间含左端、不含右端。各模型的 NS 编号沿用各自的示例配置。

## 1. 先找命中边界，再画窗口

命中第 N 页时，恢复边界 B = N × 256。关闭 Replay 时，SWA 需要边界前的 128 个 Token，即 [B − 128, B)。按页读取需要 ⌈128 / 256⌉ = 1 页，每个 SWA Store 各读一次该页。

| 已命中的完整页数 | 最后一页的范围 | 恢复时的 SWA 窗口 | 实际读取 |
|---:|---|---|---|
| 9 | P9 [2048, 2304) | [2176, 2304) | P9 整页 |
| 10 | P10 [2304, 2560) | [2432, 2560) | P10 整页 |

![输入 2590 个 Token，恢复 P10 后半页的窗口，补算 30 个 Token 后窗口跨入 P11](../_static/sglang_swa_boundary.svg)

输入 **2590 = 10 × 256 + 30**。如果前 10 页命中，GET 时 P11 的 30 个 Token 还没算。补算后，GPU 上的窗口变成 [2462, 2590)，由 P10 末尾 98 个和 P11 新算的 30 个 Token 组成。无需再向 ASU 读取 P11。

如果输入总长是 **258** 个 Token，则只有 P1 完整，P2 有 2 个 Token。假设命中 P1，恢复窗口为 [128, 256)。

## 2. DeepSeek V4.1 Flash 如何卸载和加载 SWA

以 SGLang v0.5.23、CUDA、DSpark、关闭两种 Replay 为例。**GET 只需要尾页，PUT 可以写多页。** 图中假设冷请求一次 Prefill 完成，`max_tokens=1`，首个输出 Token 生成后请求立即结束，之前没有回收或卸载 SWA。

![单次 Prefill 直接结束，各 SWA 组可写 10 页，恢复 P10 时各读 1 页](../_static/sglang_ds_swa_io.svg)

1. **卸载（PUT）**。请求已结束，跳过入树前的窗口外回收。若 P1～P10 都驻留并提交，C1、C2（NS 102、103）和两组 SWA（NS 100、101）各写 10 页，共 40 个 Block。P11 未满。
2. **查询（LOOKUP）**。C1、C2 必须连续命中到 P10，两个 SWA 组也都要有 P10。若缺少其中一个对象，继续检查更早的可用边界。
3. **加载（GET）**。恢复到 P10 时，四组共读 10 + 10 + 1 + 1 = **22 个 Block**。随后补算 30 个 Token。

### 哪些情况下会提前释放 SWA？

[调度器处理首个输出](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L379-L394)时区分结束和继续运行。[入树前回收](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L1211-L1221)要求请求尚未结束，且 `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` 开启（默认开启）。此时可在入树前直接释放窗口外的槽位，无需等显存紧张。

在普通页键、无额外保护的冷请求中，回收边界为 `max(0, floor((len(radix_key) − 1 − 256) / 256) × 256)`。该公式只适用于执行上述回收的那一次入树。

| 2590 Tokens 的入树时机 | 每组 SWA 可提交的页 |
|---|---|
| 单次 Prefill，首个输出后结束 | P1～P10 |
| 单次 Prefill，后续还要 Decode，执行回收 | 回收至 2304，仅剩完整页 P10 |
| 分块 2048 + 542，首个输出后结束 | 若首块按 2048 个键入树，回收至 1536，保留 P7、P8。末块结束跳过该回收，新增 P9、P10 |

[启动脚本](../../../examples/sglang_asu_deepseek_v41_mix.sh)默认分块 2048。[中间分块](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L3772-L3776)可能在请求结束前就入树。表中是可写页推算，若键长、实际分块或已保护范围不同，需按实际节点核算。最终写入量以各节点成功 PUT 为准。

**开启 Encoder Replay** 后，主模型和 Draft 的 SWA 都不写入 ASU，也不参与远端查询与加载。命中后由 GPU 重放重建窗口。上述 10 页只需 C1、C2 各 10 个 Block。只开启 Decoder Replay 仍会导出 SWA，实际复用长度还受尾窗重算影响。

## 3. GLM-5.3-Flash 如何卸载和加载 KDA

以 CUDA、MTP、输入 2445 = 9 × 256 + 141、`max_tokens=1` 为例。KDA 快照包含该边界上全部 34 个 KDA 层的递归状态，不能把它理解成最后半页的 KV。

![GLM 冷写仅有 P9 快照时，共享八页无法恢复，共享九页可以加载两组 DSA 和一个快照](../_static/sglang_glm_kda_io.svg)

1. **卸载（PUT）**。两个 DSA Store（NS 100、101）各写 P1～P9。每个有 KDA 状态且需要卸载的树节点只在末页写一个快照（NS 102）。若只有 P9 有快照，共写 9 + 9 + 1 = **19 个 Block**。
2. **查询（LOOKUP）**。若另一个请求只共享 P1～P8，两个 DSA 组虽命中 8 页，但 P8 没有快照，P1～P7 也没有，最终可恢复 **0 页**。若另存了 P8 快照，则可恢复 8 页。
3. **加载（GET）**。相同请求命中 P9 时，两组 DSA 各读 9 页，KDA 只读 P9 的一个快照，随后补算 141 个 Token。即使同时存有 P8 快照，也无需先读 P8。

`--hybrid-cache-checkpoints-level 2` 可在符合条件的分支点和请求结束时保存状态。Level 3 还可在 Prefill 分块等位置保留状态。若 2048 分块处的 P8 和 P9 都形成可卸载快照，冷写为 9 + 9 + 2 = **20 个 Block**，恢复 P9 仍只读 19 个。

本次实测 GET 的三组页数为 **9、9、1**，外部命中 2304 个 Token。图中的冷写数量是条件推算，GET 日志无法证明此前只写过一个快照。

## 4. 排查命中时看什么

| 阶段 | DeepSeek 关闭 Replay | GLM 开启 MTP |
|---|---|---|
| PUT | 查看每次卸载时仍保留的 SWA 完整页 | 统计带状态且实际卸载的节点 |
| LOOKUP | C1、C2 连续，候选边界的两组 SWA 尾页齐全 | 两组 DSA 连续，候选边界有 KDA 快照 |
| GET | 每组 SWA 读选中边界的尾页 | 只读选中边界的一个 KDA 快照 |

用 CacheMatch 和 Prefill 日志核对实际复用长度。一个 Block 是一个 Store 下的一个对象，一次批量 PUT 或 GET 可以传多个 Block。

### 源码与布局

- [DeepSeek 布局和 Replay 示例](sglang_ucm_deepseek_v41_flash.md) · SGLang v0.5.23 [窗口回收](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/common.py#L108-L138) · [SWA 选页](https://github.com/sgl-project/sglang/blob/v0.5.23/rust/sglang-radix-tree/src/components/swa.rs#L1027-L1053)
- [GLM 布局和实测日志](sglang_ucm_glm53_flash_linker.md) · SGLang d743c277c5 [KDA 节点卸载与加载](https://github.com/sgl-project/sglang/blob/d743c277c5/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1233-L1263)
- [UCM Adapter 的连续前缀和尾页筛选](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L949)
