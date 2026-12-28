# SGLang External Linker 缓存层号与保存内容

[打开交互网页，切换启动选项并查看每层缓存](../_static/sglang_cache_layers.html)

表中按缓存项分别统计，同一层可出现在多行。层号从 0 开始，区间包含两端。每层的 KV 和 Indexer 各计一个片段。

## GLM-5.3-Flash

**45 层，共 90 个片段。**

| 缓存项 | 保存层数 | 主模型层号 | 片段数 |
| --- | ---: | --- | ---: |
| DSA KV | 11 | 3、7、11、15、19、23<br>27、31、35、39、43 | 11 |
| DSA Indexer | 11 | 3、7、11、15、19、23<br>27、31、35、39、43 | 11 |
| KDA Temporal | 34 | 0～2、4～6、8～10、12～14<br>16～18、20～22、24～26、28～30<br>32～34、36～38、40～42、44 | 34 |
| KDA Conv | 34 | 0～2、4～6、8～10、12～14<br>16～18、20～22、24～26、28～30<br>32～34、36～38、40～42、44 | 34 |

DSA 按页保存，KDA 在前缀边界保存状态快照。

当前版本的混合池不支持打包 MTP Draft。[将 Draft 与 L43 打包的示例](sglang_ucm_glm53_flash_linker.md)使用了另一个 Nightly 版本。

## DeepSeek V4.1 Flash

**40 层，共 48 个片段。**

| 缓存项 | 保存层数 | 主模型层号 | 片段数 |
| --- | ---: | --- | ---: |
| SWA | 40 | 0～39 | 40 |
| C1 KV | 1 | 20 | 1 |
| C1 Indexer | 1 | 20 | 1 |
| C2 KV | 3 | 2、8、14 | 3 |
| C2 Indexer | 3 | 2、8、14 | 3 |

- **开启 Packed DSpark** 后，Draft 0、1、2 的 SWA 分别与主模型 L0、L1、L2 一起保存，共 **51 个片段**。L37、L38、L39 负责提供前向特征。
- **开启 Encoder Replay** 后，主模型和 Draft 都不导出 SWA，只保存 C1 和 C2 的 **8 个片段**。

## GLM-5.2（DSA）

**78 层，共 156 个片段。**

| 缓存项 | 保存层数 | 主模型层号 | 片段数 |
| --- | ---: | --- | ---: |
| KV | 78 | 0～77 | 78 |
| Indexer | 78 | 0～77 | 78 |

### 为什么只有 21 层独立计算 Top-K，却保存了 78 层 Indexer？

**计算时**，21 层独立计算 Top-K，其余 57 层复用结果。例如 L3～5 复用 L2 的结果，L6 重新计算。

**保存时**，开启 External Linker 会让 SGLang 为全部 78 层分配并导出 Indexer Buffer。UCM 按这份映射存储。

![L1 至 L6 的 Top-K 计算和缓存保存对照，L3 至 L5 复用 L2，但六层都保存 KV 和 Indexer](../_static/sglang_glm52_topk.svg)

**独立计算 Top-K 的层号**

- L0～25 内为 0、1、2、6、10、14、18、22
- L26～49 内为 26、30、34、38、42、46
- L50～77 内为 50、54、58、62、66、70、74

**可选的 NextN**

仅当 SGLang 传入单层 NextN Draft 池时，Draft 的 KV 和 Indexer 才会随 L0 一起保存，共 **158 个片段**。Draft 没有独立分片。

## 核对范围与源码

按 SGLang 提交 `168f85b3a1` 的 CUDA 路径静态核对，未实测传输。表中按 PP=1、DCP=1、关闭 Encoder Replay、Indexer 与 Scale 合存统计。片段数表示完整缓存布局，每次读写的数据量取决于命中范围和快照位置。

以下路径相对 `python/sglang/srt/`。

- [模型配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)的 `kda_layers`、`configs/glm5_next.py:243–255` 和 `mem_cache/hybrid_cache/linker_pool_assembler.py:529–579,635–715`。
- [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)的 `kv_source_layer_ids` 和 `compress_ratios`、`mem_cache/kv_cache_configurator.py:2162`、`mem_cache/hybrid_cache/hybrid_pool_assembler.py:600–656` 和 `mem_cache/hybrid_cache/linker_pool_assembler.py:237–348`。
- [模型配置](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json)的 `indexer_types`、`configs/model_config.py:597–605`、`mem_cache/kv_cache_configurator.py:140–154,2518–2525`、`mem_cache/memory_pool.py:5567–5572,5621` 和 `mem_cache/hybrid_cache/linker_pool_assembler.py:237–253,404–453`。
