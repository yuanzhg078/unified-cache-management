# SGLang v1.0.0 逐层卸载设计：UCLinker 与 UcmLayerWiseLinker

**在 Prefill 期间，每层缓存写入后即可异步提交 PUT，与后续计算重叠。** SGLang 的 `UnifiedCacheLinker` 定义逐层保存接口，UCM 的 `UcmLayerWiseLinker` 继承 `UcmDirectLinker` 并实现这三个接口。普通 `UcmDirectLinker` 保持按节点卸载。两种方式共用同一套 Store 布局、缓存键和 GET 路径。

本文描述当前工作区的逐层卸载设计，基于 SGLang [v1.0.0](https://github.com/sgl-project/sglang/tree/v1.0.0/python/sglang/srt)（`168f85b3a1`）与 UCM `opt_layerwise_put`（`c8d35e76`）。UCLinker 是下文对 SGLang 原生 External Linker 的简称。**首版逐层 PUT 只适配 ASU Store（`store_pipeline: "ASU"`）。** 运行范围为 CUDA、PP1、DCP1、分页缓存、普通及分块 Prefill，覆盖 Eager 和 Breakable CUDA Graph（BCG）。

**阅读导航**　[启动配置](#12-启动时选择实现) · [类图与接口](#2-类关系与职责) · [Wrapper](#23-wrapper-只管理一次-forward-和一条回收队列) · [同一请求的 GET 与 PUT](#13-同一请求逐层-get-与-put) · [逐层 PUT 时序](#31-一次-forward-的时序) · [ASU 完成与超时](#35-asu-put-的完成与超时) · [索引回传与 Save 时机](#33-按-save_layer-调用时机评估优化) · [Block Key 匹配](#41-按-block-key-匹配回执) · [补写与逐层提交](#节点补写如何让出提交线程) · [MAMBA 延迟入树](#43-mamba-延迟入树与多-future) · [批次回收](#42-save-回收复用原生首轮归约) · [模型 Hook](#5-三个模型在哪里触发-save_layer) · [图内事件](#61-kda-图内逐层通知) · [源页保护](#7-跨批次源数据生命周期) · [Patch 清单](#82-运行时补丁清单) · [性能验收](#85-性能验收顺序)

**评审结论**

- **启动脚本保持原样，UCM 在 Worker 初始化时选类。** ASU YAML 顶层 `use_layerwise: true` 启用逐层 PUT，`false` 或省略时按节点 PUT。Hook 和 SGLang 原生工厂共用同一选类结果。
- **Scheduler 准备，最外层 Worker 执行。** `run_batch()` 入口由 Wrapper 筛选 Prefill 请求并调用 Linker 创建 `_SavePlan`。Worker 只绑定本批、调用原 Forward 并结束提交，节点确认仍走 `commit_completed_offloads()`。
- **每个有效 Forward 一个 `_SavePlan`。** 在 `UnifiedCacheLinker` 新增 `save_layer()` 接口，由 `UcmLayerWiseLinker` 实现。模型 Hook 直接调用该方法，后台任务通过 `work.plan` 持有本批计划。
- **同一请求可以逐层 GET 前缀、计算后缀并逐层 PUT 新增完整页。** `inflight_load_rids` 沿用原生 GET 逻辑，不参与 Save 筛选。每层缓存写入后即可入队，无需等待整个 GET 批次确认。
- **物理页号管源数据，Block Key 管节点确认。** 首次 Save 前用 `copy_stream` 和 `async_d2h()` 回传原生完整索引。复制提交后 CPU 立即计算 Block Hash。后台和调度线程共用这批索引。节点入树时用 `PoolTransfer.keys` 查回执，匹配路径不再对 GPU 索引做 `.tolist()`。
- **每个 rank 为每个保存批次创建一个 Future。每个节点只有一次确认（ACK）。** GLM-5.3 Flash 默认的 MAMBA 策略可能把多个 Chunk 留到请求结束时一起入树。一个节点可以依赖多个批次，缺少的状态单独补写。
- **Save 回收不增加通信轮次。** 在原生节点数后追加两个计数，首轮 MIN 同时确认队首连续完成和连续成功的批次数。只有节点结果需要第二轮归约，详见[第 4.2 节](#42-save-回收复用原生首轮归约)。
- **KDA 快照提前写，替换槽由 SGLang 在 checkpoint 时分配。** Worker 返回前登记旧槽的读保护。原生分配成功直接交接，最终失败时只等待仍引用该物理槽的本地批次。常规路径没有额外取槽、复制状态或跨 rank 通信。

**后台 PUT 的两项决定**

| 优先级 | 采用的设计 | 保持不变 |
|---|---|---|
| P0　[ASU 句柄回收](#35-asu-put-的完成与超时) | 独立等待线程按提交顺序直接 Wait，每个已发句柄只等一次。超时按 PUT 失败结算 | 原有批次 Future、跨 rank 回收和分配器读引用 |
| P1　[节点补写与逐层提交](#节点补写如何让出提交线程) | 节点先在 `nodes` 占位。GPU 事件未就绪时让出提交线程，让此前暂存、现已就绪的层先提交 | 原提交线程和 FIFO 节点确认顺序。沿用三个保存接口，不新增线程或独立补写队列 |

**计算与回收路径的四项取舍**

| 位置 | 首版决定 | 验收依据 |
|---|---|---|
| [首次 Save 前](#33-按-save_layer-调用时机评估优化) | **先提交索引复制，再计算 Block Hash。** 复用 SGLang 的 `async_d2h()` 和调度器的 `copy_stream` | 同源索引只复制一次。哈希只读 CPU 上的 token 和前缀信息，无需等 GPU 复制完成 |
| [每层 Save](#31-一次-forward-的时序) | **保留轻量 Hook。** 先筛本地有效层，只传写入依赖并入队 | 空层无批次事件、无任务。有效层在模型线程上没有地址计算、Store 等待或跨 rank 通信 |
| [Worker 返回前](#c-worker-返回与源页回收) | **保留一次索引确认，单独计时。** 源保护登记完即可返回 | 人为延迟 PUT 不应延长索引等待。延迟索引时，分别看后台首次提交和调度线程返回受到的影响 |
| [归还物理页](#71-kv-与-swa) | **节点接管后按键清理关联，PUT 全局完成后再解除读保护。** | 两类记录均空时直接调用原生释放，分池统计 GPU 页号读回次数。保留未入树块的回执 |

以上是源码审查后的实现取舍。实际吞吐和尾延迟按[第 8.5 节](#85-性能验收顺序)对照测量。

## 1. 先看卸载时机

**本文的 Save 指单层 `save_layer()`。** 调用中将 `_LayerPut` 放入队列。后台可以立即取走任务。调用返回只表示已入队，源页的释放条件见[第 3.5 节](#35-asu-put-的完成与超时)和[第 7.1 节](#71-kv-与-swa)。

| 相对时机 | 发生频率 | 谁做什么 |
|---|---|---|
| `Scheduler.run_batch()` 入口 | 每个候选批次一次 | Wrapper 选取 Prefill 请求的新增完整页，异步回传索引（GPU 缓存池的 Slot ID），CPU 计算 Block Hash，Linker 创建 `_SavePlan` |
| 当前层 Save 前 | 每个候选层 | Hook 过滤无任务的层，确认写入及跨流依赖已提交。KDA 图回调另在通知流记录本批事件 |
| Save 调用中 | 每个有效逻辑层一次 | Linker 按需记录事件，把计划引用、层号和事件入队。计算线程无需逐层获取 `_save_lock` |
| 首个有效层入队后 | 每个有本地任务的计划一次 | 后台确认索引可读后计算页位置、准备 Store 分片信息，保存在 `plan.prepared` |
| 各层入队后 | 每个有效层 | 提交线程确认本层事件就绪后向 ASU 提交 PUT，随后可处理下一层。等待线程负责回收已发句柄 |
| 最外层 Worker 返回前 | 每个有效计划一次 | 调度线程确认索引就绪，分配器适配层登记源引用。`finish_layer_wise_saving()` 封闭提交、登记回执并返回本地 Future。这里不等 PUT |
| MAMBA checkpoint | 仅在原生替换槽分配最终失败时 | 旧槽仍归请求持有。若 `pending_saves` 中有引用该槽的未完成批次，等待对应本地 Future 后保留原生失败结果 |
| 节点实际触发卸载时 | 每个受理的节点一次 | `offload()` 按 Store 和 Block Key 匹配，合并去重后的 Future 与缺项补写，排入一个 ACK。普通 Direct 路径从这里开始按节点 PUT |
| 批次或节点完成后 | 调度轮询时 | 首轮计数确认可出队的批次后解除源保护，节点确认后更新树并解锁。两者可能发生在不同调度步 |

例如 L0 入队后，模型可以继续执行 L0 剩余计算和 L1，后台此时才开始为本批准备地址。**相对 L0，这是 Save 后的工作。相对 L1，它可能在 L1 调用 Save 之前就已完成。** 是否实际重叠要看设备时间线。

### 1.1 当前分支已有的能力

| 位置 | 已有实现 | 本次要补齐 |
|---|---|---|
| [SGLang UnifiedCacheLinker](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L155) | 逐层加载、节点 `offload()`、节点结果 FIFO | 可选的逐层保存协议 |
| [UnifiedCacheLinkerWrapper](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L282) | 组织节点传输、加锁、跟踪待确认节点 | 按请求在 Batch 中的位置选取新增完整页，绑定本批上下文，保存 Future 与源引用 |
| [UcmDirectLinker](../../../ucm/integration/sglang/ucm_direct_linker.py#L130) | 组池、分片、地址生成、节点 PUT 和 GET | 保留行为，向子类提供已有方法 |
| [UcmLayerWiseLinker](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L82) | 已继承 DirectLinker，已有 `_SavePlan`、层任务、后台提交、等待线程、回执 | 对接新增协议，修正单 KV 池、固定写入 rank、整模型层数和单回执假设 |

### 1.2 启动时选择实现

**三个模型只需改现有 ASU YAML 并重启服务。** `use_layerwise` 是与 `ucm_connectors` 同级的布尔字段。启动脚本、命令行参数和脚本传入的 `linker` 都保持原样。

```yaml
# 仅展示开关位置，保留部署中已有的 ASU 参数
use_layerwise: true

ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "ASU"
      # 其余 ASU 配置沿用原文件
```

| YAML 顶层配置 | Worker 内实际创建的类 | PUT 时机 | 逐层保存 Hook |
|---|---|---|---|
| `use_layerwise: true` | `UcmLayerWiseLinker` | Prefill 期间逐层提交，入树时按缺项补写 | 捕获前安装 |
| `use_layerwise: false` 或省略 | `UcmDirectLinker` | 节点触发 `offload()` 时提交 | 不安装 |

沿用 `ENABLE_UCM_PATCH=1`、`--enable-unified-cache-external-linker` 和 `--unified-cache-external-linker-backend dynamic`。前者允许加载 UCM 补丁，后两项启用 SGLang 外部 Linker。**只有 YAML 中的 `use_layerwise` 决定是否逐层保存。** SGLang 的 [`load_mode`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/linker_config.py#L22) 继续控制 GET。

[GLM 启动脚本](../../../examples/sglang_asu_glm53_flash_mix.sh#L76) 和 [DeepSeek 启动脚本](../../../examples/sglang_asu_deepseek_v41_mix.sh#L65) 继续传入 `UcmDirectLinker` 和 `linker_extra_config.UCM_CONFIG_FILE`。即使开启逐层 PUT，命令行仍显示 `UcmDirectLinker`。检查实际模式时看 Worker 的 `type(self.tree_cache.linker.cache_linker).__name__`。

v1.0.0 的 [`_select_linker()`](../../../ucm/integration/sglang/patch/v100/__init__.py) 读取[现有 ASU YAML](../../../examples/ucm_config_asu.yaml#L63)，同时选定模块路径和类名。关闭时不安装逐层保存协议和源槽保护。启动顺序见[第 8.1 节](#81-版本入口和启动顺序)。

字段名沿用 [vLLM 的 `UCMConnector`](../../../ucm/integration/vllm/ucm_connector.py#L5306)。SGLang 首版默认关闭，以保持现有 ASU 脚本行为。内部仍由 [SGLang 原生工厂](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/linker_factory.py#L35) 按模块名和类名创建实例，部署者无需手选类名。

**模型验证条件**

- GLM-5.3 Flash 在 v1.0.0 验证时使用 [示例脚本](../../../examples/sglang_asu_glm53_flash_mix.sh) 的 `ENABLE_MTP=0`。该版本的 [FULL + MAMBA 组池](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L635) 拒绝非空 Packed Draft，Nightly 的 L43 打包布局不属于本版基线。
- 示例脚本默认每个 Prefill Chunk 最多 2048 个 token，`--disaggregation-mode null`，未显式设置 `--hybrid-cache-checkpoints-level`。沿用 v1.0.0 的默认值 2。级别 2 和 3 均沿用原生 checkpoint 策略。开启逐层 PUT 无需修改这个参数。

### 1.3 同一请求逐层 GET 与 PUT

**A 命中前缀时，本轮就可以逐层保存 A 的新增完整页。** 沿用当前分支 [`prepare_layerwise_save()`](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L28) 的选页方式。保留所有 Prefill 请求，按页范围排除由 GET 加载的前缀页、受保护的页和仍未填满的尾页。即使本批只有 A，也可以启动保存。

以页长 64、A 共 8192 个 token 为例。前 4096 个 token 全部来自 ASU，后 4096 个 token 由本轮 Prefill 算出。页号从 0 开始，表示请求内的位置。

| 请求 | 每层 GET | 本轮计算 | 每层 PUT |
|---|---|---|---|
| A，命中一半 | 读取前缀页 0～63 | 计算后 4096 个 token，注意力读取本层前缀 | 只写新增页 64～127 |
| B，无命中 | 无 | 计算本轮输入 | 写本轮新增完整页 |

对 A 的第 L 层，读取前缀前沿用原生逐层等待。新增缓存达到第 5 节规定的写入点后，Hook 调用 `save_layer(L)` 入队。后台按写入事件提交 PUT，模型可以继续执行。GET 下一层、计算当前层和 PUT 上一层有机会重叠，实际时间取决于加载进度、Hook 位置和 ASU 吞吐。

[`load_back()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L640) 为外部命中分配请求私有槽，调用 [`UcmDirectLinker.load()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L914) 暂存任务，把请求 ID [加入 `inflight_load_rids`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L715)。随后 [`ready_to_load_host_cache()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4593) 通过 Wrapper 调用 [`start_layer_wise_loading()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1024)，把 GET 任务送入 `_load_queue`。模型可以按层继续计算，但 [`wait_until()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L114) 在失败时也会返回。直到 [Worker 返回后](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5678)，[`finish_loads()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L857) 才汇总各 rank 的 GET 成败。

`inflight_load_rids` 只跟踪原生 GET。Wrapper 不再构造过滤用的 RID 集合，也不为 GET 请求建立第二份 Save 计划。没有合格传输的批次沿用原 Forward。

**时序图读法**　【原】表示该方法完全沿用 SGLang v1.0.0 的实现，直接调用，也不对该方法打 Patch。标记只描述箭头指向的方法。调用方可以是新增或修改过的代码。返回值、标准库和 GPU 事件通常省略标记。

| 标记 | 对现有实现的处理 | 本次是否增加或修改代码 |
|---|---|---|
| 【原】 | 直接复用 SGLang v1.0.0 方法 | 否 |
| 【已有】 | 直接复用当前分支的 UCM 方法 | 否 |
| 【新】 | 新增接口、辅助方法或流程 | 是 |
| 【改】 | 包装或调整已有方法，保留原入口 | 是 |
| 【重写】 | 在子类新增或调整覆盖实现 | 是，仅改子类，父类方法保持不变 |

文中的 Worker 指 `scheduler.model_worker`，Wrapper 指 `UnifiedRadixCache.linker`（`UnifiedCacheLinkerWrapper`），它的 `cache_linker` 在逐层模式下是 `UcmLayerWiseLinker`。线程列用入口函数名，队列列用实际字段名。带【新】的辅助调用是设计伪代码。

【新】`save_layer(layer_id, ready_event=None)` 是本方案拟新增的 UCLinker 接口。`UcmLayerWiseLinker` 直接负责记录或接收事件，并将层任务入队。`active_plan` 已标识当前批次，因此不再需要 `LayerwiseSaver` 转发批次号。

#### 图 1　A 取前缀，A 和 B 一起保存新增页

**只看 A**，沿着「请求 A」列读，先 GET 前缀页 0～63，再把新增页 64～127 交给本批保存。**只看 B**，从「请求 B」列开始，没有 GET，直接把本轮新增完整页交给同一个批次。

A、B 两列标示数据归属。两条请求在同一次 Forward 中计算，共用每个 rank 上的一个 [`_SavePlan`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1449)。下面以普通逐层 Hook 和有本地写入任务的 rank 为例。

```mermaid
sequenceDiagram
    participant G as 仅 A 的 GET<br/>Wrapper / 加载线程
    participant A as 请求 A<br/>命中前缀
    participant B as 请求 B<br/>无命中
    participant M as Scheduler 与外层 Worker<br/>共用 Wrapper
    participant P as A+B 共用<br/>Linker / PUT 线程

    Note over G,A: 请求 A 逐层 GET 前缀缓存
    A->>G: 【原】load_back() 经【已有】load() 登记 A
    G->>G: 【已有】start_layer_wise_loading() 启动 A 的 GET
    Note over B: B 没有 GET 任务

    Note over A,P: Scheduler 为本批准备一个 _SavePlan
    M->>M: 【新】prepare_layerwise_save() 选取 Prefill 请求
    A-->>M: A 的 PUT 范围为页 64～127
    B-->>M: B 的 PUT 范围为新增完整页
    M->>P: 【新】start_layer_wise_saving() 合并 A、B
    P->>P: active_plan 包含 A、B 的传输
    M->>M: 【原】resolve_forward_inputs() 后由 Worker 绑定 Linker

    loop 每个有效层 L
        G-->>A: 【原】complete(index, L) 通知前缀就绪
        Note over A: 读取前缀前执行【原】wait_until(L)
        Note over B: 请求 B 无需 GET 前缀缓存
        Note over A,M: 同一次批量计算，写入 A、B 本层新增 KV
        M-)P: 【新】save_layer(L) 本层只入队一次
        P->>P: 【改】_try_submit_layer() 等写入事件就绪
        P-)P: 【已有】submit_prepared_offload_layer()<br/>写 A 的页 64～127 和 B 的新增页
    end
    M->>P: 【新】finish_layer_wise_saving(success)
    P-->>M: 共享一个 plan.completion，不等 PUT
```

**图中一次入队指一次层通知。** 后台可以按 Store 和分片发出多个 I/O。A 的下一层 GET 可以提前进行。B 没有自己的 GET，但批量算子需要 A 的前缀时，B 也随同一批次等待。

#### 图 2　Worker 返回后，A 的 GET 和整批 PUT 分别确认

本例假设 Forward 正常返回。`inflight_load_rids` 里只有 A，`pending_saves` 中这一项同时覆盖 A 和 B。下图将原生调度和树操作合并在同一列。

```mermaid
sequenceDiagram
    participant A as 请求 A<br/>有 GET
    participant B as 请求 B<br/>无 GET
    participant S as Scheduler<br/>UnifiedRadixCache
    participant L as Wrapper / Linker<br/>A+B 共用

    Note over A,L: 先确认 GET，只涉及 A
    S->>S: 【原】finish_external_linker_loads()
    S->>L: 【原】finish_loads() 仅检查 A
    L->>L: 【已有】finish_layer_wise_loading()
    L->>S: 【原】_all_reduce_attn_groups() 汇总 GET 结果
    alt A 的 GET 成功
        S-->>A: A 可按原生条件入树
    else A 的 GET 失败
        S-->>A: 跳过入树，执行【原】request_discard()
    end
    S-->>B: B 不在 GET 失败列表，照常处理
    Note over A,B: 各自符合入树条件时，按各自的块键匹配回执

    Note over S,L: 调度轮询回收 A+B 的共享 PUT
    S->>S: 【改】check_hicache_events() 检查共享 Future
    S->>S: 【原】_all_reduce_attn_groups() 首轮 MIN 确认可回收批次
    opt 本批可出队
        S->>S: 【新】sources.release(refs) 解除 A、B 的读保护
    end
```

- **GET 成功。** 节点入树后按第 4.1 节匹配已提交的新增页，缺项按节点补写。原生 GET 确认与第 4.2 节的 Save 回收各自独立。
- **GET 失败。** 复用 [原生失败处理](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4477)中止 A 并跳过入树。A、B 已经提交的 PUT 仍按批次排空并释放源引用。`finish_layer_wise_saving(success=True)` 只表示 Forward 正常退出。
- **已知风险。** 后续层算出的 KV 可能依赖失败的前缀。[ASU 提交路径](../../../ucm/store/asu/cc/asu_store.cc#L573) 调用 `StoreAsync()`，未见与 `finish_loads()` 绑定的回滚机制。即使分片齐全，错误内容也可能被后续请求命中。跳过入树或清除本地回执无法撤销远端写入。第 8.3 节单独验证这一点。

## 2. 类关系与职责

**启动时由 UCM 选类，SGLang 原生工厂创建实例。** `Scheduler.init_model_worker()` 的 UCM 包装逻辑在图捕获前读取 YAML，按需调用 `RuntimeContext.override()`。工厂在缓存构建阶段读取生效配置。选类只在启动时发生，类的继承关系不变。

**Wrapper 协调批次，UCM 管写入与回执，分配器适配层管理物理来源。** `UnifiedCacheLinker` 新增三个可选方法，`UcmLayerWiseLinker` 实现它们。普通 `UcmDirectLinker` 保持按节点卸载。

| 图中标记 | 含义 |
|---|---|
| 原生 | SGLang v1.0.0 成员直接复用，方法不打 Patch |
| 已有 | UCM 当前分支成员直接复用 |
| 新增 | 本次拟增加的接口、内部状态或操作 |
| 调整 | 修改已有字段或方法，含追加可选参数 |
| 包装 | 在已有方法前后加逻辑，保留原方法执行顺序 |
| 实现 | `UcmLayerWiseLinker` 实现基类新增的逐层接口 |
| 重写 | 子类覆盖父类方法。`offload()` 已有覆盖，本次调整匹配规则。`_submit_node_offload()` 拟在逐层子类覆盖，保留普通 Direct 的提交方式 |

```mermaid
classDiagram
    direction TB
    class UnifiedCacheLinker {
        <<abstract>>
        +原生 start_layer_wise_loading()
        +原生 offload()
        +原生 num_completed_offloads()
        +原生 pop_completed_offload()
        +新增 start_layer_wise_saving(request_transfers, indices_ready)
        +新增 save_layer(layer_id, ready_event)
        +新增 finish_layer_wise_saving(success)
    }
    class UcmDirectLinker {
        +已有 load()
        +已有 offload()
        #已有 _partition_offload()
        #已有 _page_transfers()
        #已有 _submit_node_offload()
        #已有 _poll_node_offload()
    }
    class UcmLayerWiseLinker {
        +实现 start_layer_wise_saving(request_transfers, indices_ready)
        +新增 active_plan
        +新增 packed_layers
        +实现 save_layer(layer_id, ready_event)
        +实现 finish_layer_wise_saving(success)
        +重写 offload()
        #调整 _offload_worker()
        #重写 _submit_node_offload()
        -调整 _try_submit_layer()
        -调整 _put_wait_worker()
        -调整 _finish_save_layer()
        -调整 _save_result()
        -新增 _block_receipts
        +调整 invalidate_failed_receipts(completion)
    }
    class OuterWorker["scheduler.model_worker"] {
        +包装 forward_batch_generation()
    }
    class UnifiedCacheLinkerWrapper {
        +原生 cache_linker
        +原生 inflight_load_rids
        +原生 pending_offloads
        +新增 pending_saves
        +原生 offload_nodes()
        +原生 num_completed_offloads()
        +原生 take_completed_offloads()
        +原生 commit_completed_offloads()
        +原生 check_prefetch_events()
        -新增 _prepared_save
        +新增 prepare_layerwise_save(batch, copy_stream)
        +新增 layerwise_saving()
        +包装 prefetch_size(pool)
        -包装 _clear_state()
    }
    class Scheduler {
        +包装 init_model_worker()
        +包装 run_batch()
    }
    class RuntimeContext {
        +原生 override(source, fields)
    }
    Scheduler ..> RuntimeContext : UCM 按 use_layerwise 更新运行时配置
    Scheduler ..> OuterWorker : 逐层模式包装实例
    note for UcmDirectLinker "默认入口，关闭时沿用"
    note for UcmLayerWiseLinker "开启时由原生工厂创建"
    UnifiedCacheLinker <|-- UcmDirectLinker
    UcmDirectLinker <|-- UcmLayerWiseLinker
    Scheduler ..> UnifiedCacheLinkerWrapper : prepare_layerwise_save()
    OuterWorker ..> UnifiedCacheLinkerWrapper : layerwise_saving()
    UnifiedCacheLinkerWrapper --> UnifiedCacheLinker : cache_linker
```

空心三角指向父类。本节类图按 [UML 类图](https://support.huaweicloud.com/usermanual-codeartsmodeling/modeling_ug_0003_2.html) 标注成员的预期访问范围。Python 不强制这些访问限制。

| 标记 | 访问范围 | 本方案中的调用关系 |
|---|---|---|
| `+` | 公开，类外可以访问 | Scheduler 调用 `wrapper.prepare_layerwise_save()`，外层 Worker 调用 `wrapper.layerwise_saving()`。调度补丁读取并弹出 `wrapper.pending_saves` 队首，失败时调用 UCM 子类的 `invalidate_failed_receipts()` |
| `#` | 受保护，供本类和子类复用 | `UcmLayerWiseLinker` 复用父类的 `_partition_offload()` 和 `_page_transfers()` |
| `-` | 私有，由所属类管理 | Wrapper 在 `reset()` 和 `close()` 中调用 `_clear_state()`。UCM 子类维护 `_block_receipts`，分配器适配层按池维护 `_pinned_pages` 引用计数和 `_deferred_free` 集合 |

`+` 只说明成员在所属类上的可见性。例如，下文的 `_SavePlan` 是模块内部类型，Linker 可以读取它的 `completion` 字段。Wrapper 的公开方法和这些字段都不计入 UCLinker 新增的三个接口。 `active_plan` 和 `packed_layers` 供 UCM 模型 Hook 读取，仅在逐层子类提供。

**类图 1　一次 Forward 的层任务共用哪个计划？**

同一批的各层任务都指向一个 `_SavePlan`。例如 L0 和 L1 各有一个 `_LayerPut`，两者的 `plan` 指向同一对象，共用 `plan.completion`。

```mermaid
classDiagram
    direction TB
    class Linker["UcmLayerWiseLinker"] {
        +新增 active_plan
    }
    class Work["_LayerPut"] {
        +已有 layer_id
        +调整 plan
    }
    class Plan["_SavePlan"] {
        +已有 transfers
        +已有 completion
    }
    Linker --> "0..1" Plan : 当前批次
    Work --> "1" Plan : 所属批次
```

Forward 结束后，Linker 清空 `active_plan`。已入队的层任务仍通过 `work.plan` 访问原批次，下一批可以开始计算。

**类图 2　一个节点要等哪些写入？**

对已提交的逐层 PUT，`_NodeAck` 等待对应批次的 Future。若有尚未提交的块，还要等待补写的 PUT 完成。

```mermaid
classDiagram
    direction TB
    class Ack["_NodeAck"] {
        +调整 dependencies
        +新增 missing
        +新增 to_submit
    }
    class Result["Future[bool]"] {
        +已有 result()
    }
    class Pending["_PendingOffload"] {
        +已有 tasks
        +已有 result
    }
    Ack --> "0..*" Result : 已提交的逐层 PUT
    Ack --> "0..1" Pending : 需要补写的 PUT
```

类图 2 的 `Future[bool]` 就是类图 1 的 `plan.completion`。一个节点跨两个 Chunk 时，可能要等两个 Future。同一批已提交多页时，只需等待一次该批的 Future。详见[第 4.3 节](#43-mamba-延迟入树与多-future)。

| 其他实现细节 | 对应章节 |
|---|---|
| `PoolTransfer` 共享索引视图，`indices_ready` 标记复制完成 | [3.2 传输与索引](#32-wrapper-如何构造传输) |
| `_block_receipts` 按块键查找批次 Future | [4.1 匹配回执](#41-按-block-key-匹配回执) |
| `SourcePages.release(refs)` 解除物理页或槽的读保护 | [第 7 节 源页保护](#7-跨批次源数据生命周期) |

**两个模块都有 `_PendingOffload`。** 类图 2 使用 UCM 的 I/O 任务。

| 所属模块 | 保存位置 | 记录的内容 |
|---|---|---|
| SGLang [`unified_cache_linker._PendingOffload`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L276) | `wrapper.pending_offloads` | `lock_node_id`、`lock_params`、`publish_node_ids`，由 `commit_completed_offloads()` 发布或回退节点并解锁 |
| UCM [`ucm_direct_linker._PendingOffload`](../../../ucm/integration/sglang/ucm_direct_linker.py#L100) | 新版逐层后端在本 rank 有整节点或补写任务时放入 `_NodeAck.missing` | `transfers`、`ready_events`、`tasks`、`result` 等本地 I/O 状态 |

全未命中时，`UcmDirectLinker.offload()` 负责整节点入队。命中至少一块时，`_NodeAck` 归并结果，补写内嵌一个 `_PendingOffload`。两种节点在逐层后端都只占一个 FIFO 位置。`_NodeAck.to_submit` 仅在等待提交时持有选中的物理传输，提交后清空。公共 `_PendingOffload` 保持不变。

### 2.1 UCLinker 新增的三个接口

方法名与原生 [start_layer_wise_loading() / finish_layer_wise_loading()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L214) 对齐。保存路径的结束方法立即返回 Future，后续计算可以继续。

```python
class UnifiedCacheLinker(ABC):
    # 仅列新增方法。普通 Linker 继承默认实现，跳过逐层 PUT。
    def start_layer_wise_saving(
        self, request_transfers: list[list[PoolTransfer]], *, indices_ready=None
    ) -> bool:
        return False

    def save_layer(self, layer_id: int, ready_event=None) -> None:
        pass

    def finish_layer_wise_saving(self, success: bool) -> Future[bool]:
        raise NotImplementedError  # 仅创建了计划的实现才会被调用
```

| 调用 | 触发位置 | 约定 |
|---|---|---|
| `start_layer_wise_saving` | Wrapper 在请求筛选后调用 | 接收按请求分组的传输和可选的 `indices_ready`。返回是否已建计划。全局无可写块时返回 `False`，本 rank 单独无任务时仍返回 `True`，保持跨 rank 批次顺序 |
| `save_layer` | 普通 Hook 或 BCG 图段回调直接调用 | 每次提交一个逻辑层。省略事件时在当前流记录，传入时沿用已记录的事件。计划只在 UCM 内部可见 |
| `finish_layer_wise_saving` | 最外层 Worker 退出时，每个有效计划一次 | `success` 表示 Forward 是否成功。封闭提交并立即返回已有的 `plan.completion`。本 rank 所有在途 PUT 结束后，Future 才给出本地成败 |

三个方法均有默认实现，其他后端无需实现逐层 PUT。`start` 返回 `False` 时直接执行原 Forward，不调用 `save_layer` 和 `finish`。返回 `True` 后同一外层 Worker 成对调用一次 `finish`，包括 Forward 抛错的情况。

**为什么连 finish 的编号也能去掉。** [原生 GET](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L853) 把加载编号存在 Wrapper 中，稍后用它确认指定批次。这里 `finish_layer_wise_saving` 在本次 Worker 返回前就封闭当前计划，后续异步结果由返回的 Future 标识。Wrapper 解除 Hook 绑定后，Linker 仍持有 `active_plan`，直到 `finish` 取走。GET 的计数器及其 API 完全保留。

### 2.2 谁负责确认和回收

| 对象 | 何时结束 | 谁处理 |
|---|---|---|
| UCM 的 `_SavePlan` | Forward 已封闭，且本地所有 PUT 都已结束 | 子类完成 [已有 Future](../../../ucm/integration/sglang/ucm_direct_linker.py#L1449)，最后一个任务释放计划引用。节点依赖仍可持有同一个 Future |
| Wrapper 的 `pending_saves` | 原生首轮 MIN 确认队首连续成功的批次，以及紧随其后的首个已完成失败批次（若有） | 调度补丁按序出队，失效失败回执并解除对应源引用。后续批次留在队列 |
| UCM 的 `_block_receipts` | 单一来源的键被节点接管、最后来源归还、对应批次全局失败或重置 | 只清目标键及其反向关联。已排队 ACK 持有 Future，晚入树的其他键仍可查。回执本身不占页锁 |
| Wrapper 的原生 `pending_offloads` | 节点所需的提前 PUT 和补写都已有全局结果 | 原生 [commit_completed_offloads()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L844) 更新树状态并解除节点锁 |

调度补丁只对已完成的 Future 读取结果，复用原生节点计数归约。**UCLinker 不新增 `num_completed_saves()`、`peek_save_results()` 或 `commit_completed_saves()`。** 批次回收见第 4.2 节。

### 2.3 Wrapper 只管理一次 Forward 和一条回收队列

| Wrapper 中的改动 | 谁使用 | 职责 |
|---|---|---|
| 新增 `prepare_layerwise_save(batch, *, copy_stream)` | `Scheduler.run_batch()` 入口 | 筛选 Prefill 请求，发起索引回传、计算块键，调用 Linker 的 `start_layer_wise_saving()` |
| 新增 `_prepared_save` | Wrapper 内部 | 仅在启动成功时暂存 `(transfers, ready)`，分别是本批逻辑传输和索引事件。Worker 入口取走并清空，`_SavePlan` 由 Linker 持有 |
| 新增 `layerwise_saving()` | 最外层 Worker | 绑定 Linker。退出前登记源引用、结束提交并把 `(completion, refs)` 加入 `pending_saves` |
| 新增 `pending_saves` | 调度补丁 | 一个 `deque`，每批只留 `(completion, refs)`。不保留整个请求、索引张量或 Store 地址表 |
| 包装 `_clear_state()` | 原生 `reset()` 和 `close()` | 后端排空后解除残留引用并清理回执。保留原生节点和预取清理 |
| 包装 [`prefetch_size(pool)`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L508) | 原生三个保护量查询入口 | 返回原值加该池额外占用。只读已有计数，不在每步扫描物理页，见第 7.1 节 |

[原生 `pending_offloads`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L276) 每项都需要节点 ID 和锁。批次可能未入树就完成，也可能因取消永不入树，所以保留单独的批次队列。第 4.2 节的调度补丁直接出队，Wrapper 不增加公开回收方法。页引用计数和延迟释放集合只保留在分配器适配层。

**Scheduler 准备，Worker 执行。** 在 PP1 的普通和重叠调度中，`run_batch()` 入口已有请求页表和 Prefill 范围。Wrapper 使用 `prefix_lens`、`extend_lens` 和请求的 CPU token 准备数据，不依赖随后解析的 `batch.input_ids`。原生 `resolve_forward_inputs()` 保持不变。

```python
# 逐层模式下，包装两个已绑定的实例方法。
def run_batch(batch, *args, **kwargs):
    if batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        batch.tree_cache.linker.prepare_layerwise_save(
            batch, copy_stream=scheduler.copy_stream
        )
    return original_run_batch(batch, *args, **kwargs)

def forward_batch_generation(batch, *args, **kwargs):
    if batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return original_forward(batch, *args, **kwargs)
    with batch.tree_cache.linker.layerwise_saving():
        return original_forward(batch, *args, **kwargs)
```

只包装 `scheduler.model_worker` 选定的最外层实例。内部 Target 和 Draft 不重复准备或结束提交。PP1 下两个入口由同一调度线程顺序调用，Wrapper 用一个临时字段交接即可，无需批次编号或查表。

这里显式列出两种模式。[is_extend()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/forward_mode.py#L46) 还涵盖 `TARGET_VERIFY`。按 `len(batch.reqs) - len(batch.decoding_reqs or ())` 取前面的 Prefill 请求，用原始位置读取长度和 MAMBA tracking 数据。

| 批次示例 | 原生表示 | Wrapper 实际处理 |
|---|---|---|
| 普通 Prefill，8 行 | `EXTEND`，没有 Decode 尾行 | 8 行均参与选页，包括正在 GET 的请求 |
| [混合批](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L4984)，5 行 Prefill、3 行 Decode | `MIXED`，尾部 3 行在 `decoding_reqs` | 保留原行 0～4，即使行 1 有 GET 也参与选页 |
| [DP Attention 将 Decode 转成 Extend](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L2865) | `EXTEND`，`decoding_reqs = reqs` | 没有 Prefill 请求，直接执行原 Forward，跳过 D2H、哈希和 `_SavePlan` |

`run_batch()` 包装函数在调用时读取 `scheduler.copy_stream`。它在 [`init_overlap()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1796) 才初始化，不能在更早的 `init_model_worker` 安装 Hook 时取值。

### 2.4 从 Scheduler 准备到 Worker 结束提交

[Wrapper 实现](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py)把准备工作放在 `Scheduler.run_batch()` 入口。`_ranges()` 先选 KV 和有效 SWA 页，再单独判断当前请求能否追加 MAMBA。**这里只读取原生跟踪槽号，不查询或占用 MAMBA 空闲槽。** 第 7.2 节说明哪些快照可以提前写。

`_copy_indices()` 按数据类型合并 GPU 槽号，用 `async_d2h()` 异步回传。`_hash_pages()` 同时用 CPU 上的 token 和前缀哈希填充 `PoolTransfer.keys`。Worker 返回前只等待索引可读，不等待 PUT。

```python
from contextlib import contextmanager

def prepare_layerwise_save(self, batch, *, copy_stream):
    count = len(batch.reqs) - len(batch.decoding_reqs or ())
    rows = [row for i in range(count) if (row := _ranges(self, batch, i))]
    if not rows:
        return
    linker = self.cache_linker
    transfers = [[t for t, _, _ in ranges] for _, _, ranges in rows]
    if self.pending_saves and not linker.sources.has_headroom(self.cache, transfers):
        return
    ready = _copy_indices(transfers, copy_stream)
    for req, key, ranges in rows:
        _hash_pages(self.cache, req, key, ranges)
    if linker.start_layer_wise_saving(transfers, indices_ready=ready):
        self._prepared_save = transfers, ready


@contextmanager
def layerwise_saving(self):
    prepared, self._prepared_save = self._prepared_save, None
    if prepared is None:
        yield
        return
    transfers, ready = prepared
    linker = self.cache_linker
    token = _active_linker.set(linker)
    success = False
    try:
        yield linker
        success = True
    finally:
        _active_linker.reset(token)
        if ready is not None:
            ready.synchronize()
        refs, blocks = linker.sources.pin(transfers)
        completion = linker.finish_layer_wise_saving(success)
        linker.sources.link_sources(blocks, completion)
        self.pending_saves.append((completion, refs))
```

`_prepared_save` 只在 `start_layer_wise_saving()` 成功后赋值。准备失败无需退槽。Forward 抛错时也通过 `finally` 登记源引用并调用 `finish_layer_wise_saving(False)`。后台排空已发出的 PUT，调度器沿用正常回收流程。

#### 当前 Forward 和在途 PUT 如何分开

Wrapper 在进入 Forward 时通过 `ContextVar` 绑定 `_active_linker`，在 `finally` 中解除绑定。模型 Hook 从当前上下文读取 Linker，未绑定时直接跳过。打包层的处理见第 5.3 节。

| 状态 | 谁持有 | 何时解除 | 保留原因 |
|---|---|---|---|
| `wrapper._prepared_save` | 当前 Wrapper | 最外层 Worker 入口取走并清空 | 让 Worker 能用完整逻辑传输登记源保护，避免从本 rank 的局部写入任务反推全部来源 |
| `_active_linker` | 当前 CPU 上下文 | 外层 Forward 的 `finally` | 类级模型 Hook 需要找到这次调用的 Linker。未绑定时直接跳过 |
| `linker.active_plan` | 当前 Linker | `finish_layer_wise_saving(success)` 取出后清空 | 使三个方法共享一次 Forward 的计划，Wrapper 无需了解 UCM 内部结构 |
| `work.plan` | 提交队列、暂缓队列或等待线程 | 该层提交失败且无句柄，或所有已发句柄完成 | 按引用找回原批次。各层共享同一对象，不复制索引和地址表 |
| `(completion, refs)` | Wrapper 的 `pending_saves` | 跨 rank 一致确认后出队 | 排序、确认成功与释放来源。不持有 `_SavePlan` |

例如 A 已封闭、B 正在计算，此时 `linker.active_plan` 指向 B。后台仍用 A 任务中的 `work.plan` 准备地址、更新计数和完成 A 的 Future。B 不必等 A 的 PUT。即使 A 的所有任务都先于 Forward 结束，`forward_success` 仍未设置，必须等封闭才能完成 Future。

依据是 [PP1 调度线程调用外层 Worker](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5436) 和 [图段回调在 replay 内同步执行](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L388)。同一 Linker 同时只有一个尚未封闭的 CPU Forward。该结论允许多批 GPU 计算和 PUT 在途，范围限定在本文的 PP1 路径。

## 3. 从 Prefill 到后台 PUT

### 3.1 一次 Forward 的时序

图 A、B1、[C1 和 C2](#c-worker-返回与源页回收) 跟踪同一批 Prefill。`Scheduler.run_batch()`、`model_worker.forward_batch_generation()`、`wrapper.layerwise_saving()` 和 `cache_linker.save_layer()` 在同一条调度线程上执行。GPU 流、UCM 提交线程和等待线程可以独立推进。图中开口箭头表示异步提交，`par` 表示并行分支，`alt` 表示二选一，`opt` 表示满足条件才执行。

| 信号 | 谁产生 | 谁使用 | 就绪说明 |
|---|---|---|---|
| `plan.indices_ready` | GPU 复制流，每批至多一个 | 后台准备地址、Wrapper 登记源保护 | CPU 可以读取索引，KV 仍在显存中 |
| `work.ready_event`（`_LayerPut`） | 已汇合本层写入的 GPU 流 | UCM 提交线程 | 本层的 KV、Indexer 或状态可以读取 |
| `plan.completion` | `_SavePlan` 已封闭且本地所有层均已结算时，由 UCM 完成 | 调度轮询、节点 ACK、MAMBA 替换槽分配失败时的旧槽检查 | 本地批次成败已确定。成功和失败都经过第 4.2 节的跨 rank 确认 |

#### A　Scheduler 在输入解析前准备 `_SavePlan`

**先回传 Slot ID，再用 CPU 上的 token 计算 Block Hash。** 后台用 Slot ID 计算各层 PUT 的 GPU 源地址，调度线程用同一份编号登记源页保护。每批只回传一次，KV 数据留在设备上。复制完成前可以切分视图，不能读取编号。

**提前的是 GPU 索引操作的提交时机。** [调度循环](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L2225)构建批次后，在调度流上进入 `run_batch()`。把索引合并放在这里，可避免它在 Forward 流上排到上一批计算之后。[原生流依赖与输入解析](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5399)保持不变。本批 Forward 仍需等调度流上已提交的索引合并，但不主动等 D2H 完成。

```mermaid
sequenceDiagram
    participant S as Scheduler / 外层 Worker
    participant W as UnifiedCacheLinkerWrapper
    participant G as schedule_stream
    participant C as scheduler.copy_stream
    participant L as UcmLayerWiseLinker
    S->>W: 【改】run_batch() 入口调用【新】prepare_layerwise_save()
    W->>W: 选出 Prefill 请求，保留正在 GET 的请求
    W->>W: 【新】_ranges() 选 KV、SWA 和原生跟踪的 MAMBA 快照
    opt 有在途批次
        W->>W: 【新】has_headroom() 仅检查 KV 和 SWA
    end
    Note over W,L: 以下仅画有可写数据且 KV 和 SWA 余量足够的批次
    opt 有 GPU 索引
        W-)G: 【新】_copy_indices() 按数据类型合并槽号
        W-)C: copy_stream.wait_stream(schedule_stream)
        W-)C: 【原】async_d2h() 提交复制
        W-)C: indices_ready.record() 排在所有复制之后
    end
    par CPU 无需等索引
        W->>W: 【原】get_storage_hash_str() 计算 Block Hash
        W->>W: 按池填入 PoolTransfer.keys
        W->>L: 【新】start_layer_wise_saving() 传入索引视图与事件
        L->>L: 【已有】_expand() 展开池并复用视图
        L->>L: 【已有】_partition_offload() 选本地任务
        L->>L: 按完整的 Store 组记录 coverage 和本地层号
        alt 有全局覆盖
            L->>L: 设置 active_plan，本地无任务时计数为 0
            L-->>W: True
            W->>W: 暂存 _prepared_save = (transfers, ready)
            W-->>S: 返回原 run_batch() 流程
            S->>S: 【原】流间等待和 resolve_forward_inputs()
            S->>W: 【改】外层 Worker 调用【新】layerwise_saving()
            W->>W: 取走 _prepared_save，绑定 _active_linker
            W-->>S: 执行原 Forward
        else 无全局覆盖
            L-->>W: False
            W-->>S: 原生输入解析和 Forward，不绑定 Linker
        end
    and GPU 按流顺序执行
        opt 已提交索引复制
            G-->>C: 索引已生成
            C->>C: 复制槽号到页锁定 CPU 内存
            C->>C: indices_ready 就绪，允许读取 CPU 索引
        end
    end
    Note over W,L: 首层发射无需等 indices_ready，后台首次读取见图 B1
```

#### B1　逐层提交与后台回收分开

以普通 DSA 的一层为例。模型线程入队后继续发射计算。`plan.indices_ready` 控制何时可以读取索引，`work.ready_event` 控制何时可以读取本层缓存。**`UcmDirectStoreAdapter` 返回 `_StoreTask` 列表后，提交线程可以接下一层。** ASU 句柄由[图 B2](#35-asu-put-的完成与超时) 中的等待线程接手。

```mermaid
sequenceDiagram
    participant M as 模型 Hook<br/>KVLayer.store_mla() 返回后
    participant L as UcmLayerWiseLinker
    participant G as GPU 计算流
    participant B as UCM 提交线程<br/>【改】_offload_worker()
    participant S as UcmDirectStoreAdapter<br/>ASU
    participant T as 【改】_put_wait_worker()
    M-)G: 提交本层缓存写入，汇合相关流
    alt 本层无本地任务
        M->>M: 不建批次事件，不入队
    else 本层应在此处保存
        M->>L: 【新】save_layer(layer_id)
        L-)G: ready_event.record() 在当前流记录一次
        L-)B: _offload_queue.put(_LayerPut(plan, layer_id, ready_event))
        L->>L: plan.remaining_layers.remove(layer_id)
        L-->>M: 已入队，继续计算
        par 模型继续
            M-)G: 提交本层剩余计算及后续层
        and 后台独立推进
            B->>B: 【改】_try_submit_layer(work)
            opt plan.prepared 为空
                B->>B: 有事件时调用 plan.indices_ready.query()<br/>未就绪先放入 layers
                B->>B: 就绪后【已有】_page_transfers()
                B->>S: 【已有】prepare_offload(transfers)
                S-->>B: 返回 plan.prepared 所需的分片信息
            end
            B->>B: work.ready_event.query() 未就绪则暂存
            B->>S: 经【已有】submit_prepared_offload_layer()<br/>事件就绪后提交 ASU PUT
            S-->>B: 返回 tasks, error
            B-)T: put_wait_queue.put((work, tasks, error is None))
            B->>B: 继续处理其他就绪层
        end
    end
```

沿用当前 [Adapter 配置](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L292)。GPU 事件由 UCM 提交线程查询，ASU 只接收就绪的任务。`plan.indices_ready` 或 `work.ready_event` 未就绪时复用 `layers`，其他已就绪层可以先提交。打包层按第 5.3 节择时补发。

#### C Worker 返回与源页回收

**图 C1　Worker 返回前，谁来保护源页？**

Scheduler、最外层 Worker 和 Wrapper 在同一 CPU 线程上顺序执行。图中从模型 Forward 返回开始，此时后台可能已经收齐了所有结果，也可能还在等第一层的 GPU 事件。

```mermaid
sequenceDiagram
    participant W as 最外层 Worker
    participant R as Wrapper
    participant C as GPU 复制流
    participant P as SourcePages
    participant L as UcmLayerWiseLinker
    opt 已生成 Draft 数据且仍有打包层待提交
        W->>L: save_layer(layer_id) 补发剩余打包层
    end
    W->>R: 退出 layerwise_saving()，执行 finally
    R->>R: _active_linker.reset(token)<br/>解除 Hook 绑定
    opt 本批有索引回传事件
        R->>C: indices_ready.synchronize()
        C-->>R: Slot ID 已可读
    end
    R->>P: pin(transfers) 登记源页和槽
    P-->>R: refs 和 blocks
    R->>L: finish_layer_wise_saving(success)
    L->>L: 清空 active_plan<br/>Forward 成功时按块键登记回执
    L->>L: 锁内扣除未发层，漏层判失败
    opt 本地层已结算
        L->>L: 锁外完成 plan.completion
    end
    L-->>R: 返回 plan.completion
    R->>P: link_sources(blocks, completion)
    R->>R: pending_saves.append((completion, refs))
    R-->>W: 收尾完成，不等 PUT
    Note over W,R: Worker 交还控制权，异常路径继续抛出
```

- [Worker 补发打包层](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L293) 要求 `result.next_draft_input` 存在，只处理 `packed_layers` 与 `remaining_layers` 的交集。普通模型直接进入 Wrapper 的 [`finally`](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L181)。
- [`pin()`](../../../ucm/integration/sglang/patch/v100/layerwise_source_patch.py#L97) 返回的 `refs` 是本批需要保护的物理页和槽，`blocks` 是从块键到物理来源的映射。`link_sources()` 只关联仍指向本批 Future 的回执。无本地 PUT 的 rank 也按全局覆盖登记本地源保护，保留相同的批次顺序。
- [`finish_layer_wise_saving()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L138) 结束本批入队，后台通过 `work.plan` 继续处理已入队的任务。Forward 抛错时传入 `False`，跳过成功路径的回执登记，已发任务仍需收齐结果。

**图 C2　Worker 已返回，页什么时候能复用？**

下图选取一条慢写路径。Scheduler 已收到释放页 10 的请求，此时最后一层 PUT 仍在读取它。图中省略独立的节点确认流程，见[第 4.2 节](#42-save-回收复用原生首轮归约)。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant P as SourcePages
    participant L as Linker
    participant T as PUT 等待线程
    Note over S,T: Worker 已返回，页 10 仍受本批保护
    S->>P: 分配器请求释放页 10
    P->>P: 记入延迟释放集合，暂不归还
    S->>S: check_hicache_events()<br/>本批 Future 尚未完成，本轮保留
    T->>T: adapter.wait(tasks) 收齐最后一层结果
    T->>L: _finish_save_layer(work.plan, success)
    L->>L: 完成本地 Future
    S->>S: 后续轮询做跨 rank MIN<br/>确认本批可以出队
    opt 本批确认失败
        S->>L: invalidate_failed_receipts(completion)
    end
    S->>P: release(refs) 解除本批读保护
    alt 页 10 已无其他读者
        P->>P: 归还页 10，分配器可以复用
    else 仍有其他批次在读
        P->>P: 保留到最后一个读者释放
    end
```

若回收批次时还没有收到释放请求，[`release(refs)`](../../../ucm/integration/sglang/patch/v100/layerwise_source_patch.py#L133) 只减引用，页仍归原持有者使用。**分配器收到释放请求且读引用归零，两个条件缺一不可。** MAMBA 替换槽分配失败时对旧槽的额外检查见[第 7.2 节](#72-mamba-复用-ping-pong-和-donate_tracking_slot)。

### 3.2 Wrapper 如何构造传输

进入 `Scheduler.run_batch()` 时，`alloc_for_extend()` 已分配请求页并提交页表更新，模型输入尚未解析，新增的 Radix 节点尚未产生。复用 Wrapper 的 [`_components` 和 `_skipped_windows`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L308) 确定参与的逻辑池。按第 1.3 节选取新增页，保留原行号准备传输，入树后仍由原生 [build_external_linker_offload_transfers()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L3139) 确认实际范围。

| 逻辑池 | 本批取哪些数据 | 生成的 PoolTransfer |
|---|---|---|
| FULL / KV | 本次首次填满的页，剔除受保护前缀、由 GET 加载的前缀页和未满尾页 | 一页一个前缀哈希，索引来自请求页表，使用完整页语义 |
| SWA | 仍驻留且本次可确定的完整窗口页，记录当时的物理映射 | 页与相应的尾部哈希逐一对应，使用 `TRAILING_PAGES`。以[节点实际持有的页](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/swa.py#L1237)为最终依据 |
| MAMBA | 本次跟踪且符合原生 checkpoint 策略的快照 | 一个 tracking slot 配一个快照边界的末页哈希，遵循[原生状态传输语义](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1135) |

**例子。** 页长 256，进入本次 Prefill 时已有 300 个 token，结束时共 800 个。前 256 个已缓存，本次新填满第 2、3 页，保存区间为 `[256, 768)`。第 2 页包含上次留下的 44 个 token，不能从 512 开始。若快照只在 512 处有效，MAMBA 用第 2 页的键，不能直接拿本批最后一页的键。

**先提交索引回传，再在 CPU 上生成 Block Hash。** 沿用 `RadixKey`、`extra_key`、`cache_salt` 和 EAGLE bigram 规则。参考原生 [`_tail_hashes()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L617)，从已确认的节点取得 [最后一个 Hash](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L2613)，向后调用 [`get_storage_hash_str()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/utils.py#L121)。锚点和本批起始页之间有间隔时，先续算中间页，再截取要写的页。若没有可用锚点，从请求起点计算，避免把尾段当成独立请求。

### 3.3 按 save_layer 调用时机评估优化

#### 首次 Save 前，哪些索引需要回传

**只回传槽位编号，KV 数据留在设备上。** 复用原生 [PoolTransfer](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hicache_storage.py#L177)。逐层路径新建的逻辑传输用 `device_indices` 表示设备槽号，张量本身可以在 CPU。物理传输的 `host_indices` 引用同一视图。原始请求页表、节点卸载和 GET 传输均不改写。

两个消费者需要的范围可能不同。

| 消费者 | 需要哪些索引 | 首次读取 CPU 数值的时机 |
|---|---|---|
| UCM 提交线程 | 本 rank 实际写入的页和槽 | 首个有效层出队、`plan.indices_ready` 就绪后。执行 [`prepare_locations() / _rows()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L136) 和 `prepare_offload` |
| 调度线程 | 本地需要登记源保护和回执关联的全部页和槽 | 交还 Scheduler 前，确认同一个 `indices_ready` 后执行 `sources.pin(transfers)`，再将已解析的来源与返回的 Future 关联 |

**ASU 的写入 rank 和索引范围**

逐层 PUT 和节点补写都复用 Direct 的 [`_dump_ranks` 初始化](../../../ucm/integration/sglang/ucm_direct_linker.py#L227) 和 [`_partition_offload()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1201)。使用 ASU 时，CP1 和 CP8 都保留[初始写入方](../../../ucm/integration/sglang/ucm_direct_linker.py#L368)，不按 CP 数切页。

| 池布局 | 谁提交 PUT | 索引和事件 |
|---|---|---|
| `rank_replicated=True` | 当前 TP 缓存组的 rank 0 | 写入方使用选中传输的完整索引。其他 rank 同序登记和解除本地源保护，跳过空层事件与提交 |
| `rank_replicated=False` | 各 rank 写自己的分片 | 各自使用本地传输的完整索引，同一来源只复制一次 |

启用 [DSA 层分片](../../../ucm/integration/sglang/ucm_direct_linker.py#L170) 时，有效层还受本地 `_owned_layers` 限制。全局块覆盖与批次回收顺序沿用同一套规则。

#### 如何复用 SGLang 的复制机制

1. **先合并索引。** 在当前生产流上固定物理索引，按来源、映射和范围去重，再按设备和 dtype 合批。KV 与 Indexer 共用同一份逻辑来源。SWA 用实际窗口物理页，MAMBA 用原生跟踪槽。
2. **排入原生复制流。** 复用 [`Scheduler.copy_stream`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1847)。它等待当前生产流已提交的工作。在该流上调用 [`async_d2h()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/utils/device.py#L651)，由 SGLang 分配页锁定内存、发起非阻塞复制并调用 `record_stream()`。最后记录一个批次事件 `indices_ready`。已有稳定 CPU 索引直接使用，全在 CPU 时省去事件。
3. **复制期间算哈希。** CPU 执行第 3.2 节的哈希续算，再填入各池的 `keys`。此时可以按长度 `split` 出 CPU 视图。首次读取内容、执行 CPU 合批或 `.tolist()` 必须等事件完成。
4. **共享完整索引。** 在本文的 PP1、DCP1 范围内，[DCP 映射关闭](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L659)。[`resolve_transfers()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L193) 通过 [`translate_indices()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L87) 复用已准备好的视图。`_SavePlan.transfers` 保留本地写入所需的视图，Wrapper 持有全部逻辑传输直到源保护登记完毕。无需单独的索引类、复制线程或第二次 D2H。

**可重叠的部分有多长要实测。** 例如原生 [`req_to_token` 为 INT32](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/memory_pool.py#L425)，16,384 个槽号只占 64 KiB。异步方案主要减少 CPU 在计算 Block Hash 前的等待。页锁定内存不可用时，`async_d2h()` 会同步复制，不能假定仍有重叠。

[原生结果回传](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5797)也使用 `copy_stream`。上一批结果尚未回传时，本批索引复制仍可能排队。CPU 哈希仍占用调度线程，不能据此推断 GPU 空闲时间一定缩短。

#### 为什么在 Worker 返回前确认一次

下一次调度可能先[暂存分块请求](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L4333)，进而入树或释放重复页。若只把登记任务交给后台，调度线程可能先归还源页。`indices_ready.synchronize()` 只确认本批复制事件。CPU 视图已就绪时直接通过，否则仅等待该事件，不同步整个设备，也不等待层事件或 PUT。

本版三个模型的 CUDA 路径使用[独立复制流](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1782)。该流也承担[上一批结果回传](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5783)，还可能等待索引生产流。测量时需要分别记录复制排队、复制本身、Worker 返回前剩余等待和物理来源登记。若等待已被计算覆盖，继续复用原生流。只有排队持续推迟下一步发射时，才对比专用流。

普通节点与缺项补写继续用 [`record_transfer_ready()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L172) 和 [`_record_transfer_events()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L977)。它们与本批 D2H 完成事件用途不同。

**索引的类型取决于调用位置。** v1.0.0 的 [请求表](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/memory_pool.py#L425) 和 [另一种请求表实现](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv/requests.py#L136) 使用 INT32。[FULL 节点卸载](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/full.py#L507) 和 [SWA 节点卸载](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/swa.py#L1247) 会转为 INT64。保留各自原生格式，传输量以实际张量为准。

#### 哪些工作值得保留

| 相对时机 | 第一版做法 | 从源码能确认的作用 |
|---|---|---|
| 首次 Save 前 | `run_batch()` 入口准备，Worker 入口绑定 | 在 overlap 下让索引合并有机会与上一批计算重叠。保留原生输入解析，实测首层发射和调度开销 |
| 首次 Save 前 | 先发起 `async_d2h()`，再按已确认的前缀锚点续算 Block Hash | 分块请求可跳过锚点之前已计算过的页。无锚点时按完整请求计算，保持 Store 键一致 |
| 每层 Save 前 | 先按本地有效层过滤，再记录事件 | 无写入任务时跳过批次 Event 和层任务。旧代码已对非写入 rank 跳过 Event，但[仍会入队](../../../ucm/integration/sglang/ucm_direct_linker.py#L1539)，这里进一步省去空任务 |
| Save 调用中 | 一个逻辑层通知一次，复用已有队列 | DeepSeek L2 的 SWA 和 C2 可由一次通知触发，实际各分片仍分别提交。模型线程不做 Store 等待 |
| Save 调用中 | 任务直接引用本批计划，提前确定本地应写层数 | 对照[旧入队逻辑](../../../ucm/integration/sglang/ucm_direct_linker.py#L1539)，每个有效层少一次 Saver 转发、一次计划表查询和一次 `_save_lock` 获取。队列内部锁、事件记录和实际 PUT 仍在 |
| Save 后 | 提交和完成线程直接使用 `work.plan` | 去掉[每次尝试提交](../../../ucm/integration/sglang/ucm_direct_linker.py#L1584)及[结算](../../../ucm/integration/sglang/ucm_direct_linker.py#L1573)时的计划表查询。对象会被队列持有到任务结束，需要验证最后一批的引用释放 |
| 首个有效层入队后 | 复用 [`_try_submit_layer()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1580) 的 `plan.prepared` | 对本批共享信息只准备一次。[`_page_transfers()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L685) 在同一次调用内按张量对象复用 CPU 索引，各池仍各自换算位置 |
| 各层入队后 | 保留 [按分片生成地址](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1213) 和 [等待线程](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L366) | 按需生成当前层的地址，避免一次性构造全模型的地址数组。ASU 按第 3.5 节回收任务 |
| 入树后 | 用已有 `keys` 和 Store 布局查回执 | 删除 [按物理页号匹配的 `.tolist()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1732)。全命中不准备地址，部分命中只为缺项准备地址 |
| 批次回收时 | 在原生首轮 MIN 中多传两个 INT32，第二轮只传节点结果 | Save 不增加通信轮次。测队首扫描耗时、失败后延迟回收的批次数和保护页峰值 |

#### 同步开销按调用位置区分

| 位置 | 与当前分支相比如何判断 |
|---|---|
| 首次 Save 前 | [旧补丁](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L56) 的 `torch.cat(slices).cpu()` 可能阻塞调用线程。随后 [`begin_layerwise_save()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1495) 的 `tolist()` 使用 CPU 张量，不重复计作设备同步。v1.0.0 [跳过该旧补丁](../../../ucm/integration/sglang/patch/apply_patch.py#L72)，这里只对照代码路径 |
| 节点匹配时 | 直接使用 `PoolTransfer.keys`。全命中无需读取 GPU 页号。仅缺项补写可能另取索引 |
| 归还物理页时 | 哪些页由这次 free 归还，要看分配器的实参。第 7.1 节单独处理这次读取 |

#### 每层 Save 前的过滤示例

GLM-5.3 Flash 本批没有符合提前写入条件的 MAMBA 快照时，仅考虑本地涉及的 DSA 层，跳过 34 个 KDA 层的批次通知。KDA 图内固定事件仍随图执行，省去的是图外转交和批次事件。

```python
# 普通 DSA、SWA、Eager KDA。当前流已汇合本层写入。
linker = _active_linker.get()
if linker is not None and layer_id in linker.active_plan.remaining_layers:
    if layer_id not in linker.packed_layers:
        linker.save_layer(layer_id)
```

筛选在 UCM 的模型 Patch 内完成。`remaining_layers` 初始只含本批本 rank 有任务的逻辑层，入队后移除。`packed_layers` 在初始化时按池映射确定，仅用来推迟关联层，普通模型为空。首次有效通知后同层不再创建事件。KDA 图内事件的固定成本单独测量，见第 6 节。

### 3.4 UcmLayerWiseLinker 如何实现

| 子类方法 | 具体改动 | 直接复用 |
|---|---|---|
| `start_layer_wise_saving` | 改造 [begin_layerwise_save](../../../ucm/integration/sglang/ucm_direct_linker.py#L1495)，接收带 CPU 索引视图的请求传输和 `indices_ready`。逐请求展开、沿用 Direct 的写入 rank。仅在事件就绪后合并同池同策略的数据 | [`_expand`](../../../ucm/integration/sglang/ucm_direct_linker.py#L791)、[`_partition_offload`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1201)、`_SavePlan` |
| `save_layer` | 将 [`_enqueue_save_layer`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1539) 的事件和入队逻辑移到协议实现。取一次 `active_plan`，记录或转交事件，任务持有计划引用 | `_LayerPut`、`_offload_queue` |
| `_try_submit_layer` | 首个本地层任务出队后，沿用 [`plan.prepared is None`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1586) 分支。只提交本批本 rank 负责的层 | [`_page_transfers(lazy_addresses=True)`](../../../ucm/integration/sglang/ucm_direct_linker.py#L685)、[`prepare_offload`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1198)、[`submit_prepared_offload_layer`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1203) |
| `finish_layer_wise_saving` | 沿用 [finish_forward](../../../ucm/integration/sglang/ucm_direct_linker.py#L1552) 的封闭逻辑，将返回值从 `None` 改为 `plan.completion`。按全局覆盖登记在途回执。用 `remaining_layers` 识别漏层，扣除未入队层后等待实际在途任务完成 | `pending_layer_count`、`forward_success`、`failed`、`completion` |
| `offload` | 用 `(store_group, page_key)` 匹配节点。全未命中调用父类，命中时将去重后的批次依赖和可选补写合并为一个结果 | `_NodeAck`、`_PendingOffload`、原有 FIFO |
| `_save_result` / `_finish_save_layer` | 封闭提交和最后一层完成均可触发结算。锁内判断是否已封闭且计数归零，锁外完成 Future。保留回执中的 Future 引用 | [已有完成判定](../../../ucm/integration/sglang/ucm_direct_linker.py#L1560) 和等待线程 |

0.5.21 旧实现的 [offload()](../../../ucm/integration/sglang/ucm_direct_linker.py#L1721) 按物理页号查回执，要求全部 KV 页命中同一 Future。[旧单测](../../../test/test_sglang_layerwise_put.py#L285) 明确要求跨批或部分命中时返回 `False`。此时 [原生 Wrapper](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L801) 立即解锁，既不排队确认，也不自动补写。第 4 节修改这两种情况的处理。

[`DevicePoolGroup.resolve_transfers()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L193) 会按池名组织输入。因此同时包含请求 A 和 B 的两个 KV 不能直接塞进一次展开调用，否则同名条目会相互覆盖。每条请求使用 `allow_partial=True`，仅处理确实存在的组件。若补写仅包含没有 KV 锚点的辅助池，使用已展开的物理传输或明确允许缺少 KV。

```python
def start_layer_wise_saving(self, request_transfers, *, indices_ready=None):
    selected, coverage, layers = [], set(), set()
    for request in request_transfers:
        if not request:
            continue
        expanded = self._expand(request, allow_partial=True, allow_missing_kv=True)
        by_name = {t.name: t for t in expanded}
        local = self._partition_offload(expanded)
        owned = {t.name for t in local}
        for bundle in self._bundles:
            name = bundle.entries[0].name
            # resolve_transfers fans out a single logical source to every
            # physical member of its bundle, with identical page keys.
            if not all(entry.name in by_name for entry in bundle.entries):
                continue
            coverage.update((bundle.name, k) for k in by_name[name].keys)
            if name in owned:
                layers.update(bundle.layers)
        selected.extend(local)
    if not coverage:
        return False
    self.active_plan = _SavePlan(selected, layers, coverage, indices_ready)
    return True

def save_layer(self, layer_id, ready_event=None):
    plan = self.active_plan
    if layer_id not in plan.remaining_layers:
        return
    plan.remaining_layers.remove(layer_id)
    if ready_event is None:
        ready_event = device_module.Event()
        ready_event.record()
    self._offload_queue.put(_LayerPut(plan, layer_id, ready_event))

def finish_layer_wise_saving(self, success):
    plan, self.active_plan = self.active_plan, None
    # 本地漏层也保留一致的节点依赖，失败批次经共享 MIN 回收。
    if success:
        for key in plan.coverage:
            self._drop_receipt(key)
            self._block_receipts[key] = plan.completion
        self._receipt_keys[plan.completion] = plan.coverage
    with self._save_lock:
        plan.forward_success = success and not plan.remaining_layers
        plan.pending_layer_count -= len(plan.remaining_layers)
        result = self._save_result(plan)
    if result is not None:
        plan.completion.set_result(result)
    return plan.completion

@staticmethod
def _save_result(plan):
    if plan.forward_success is not None and not plan.pending_layer_count:
        return plan.forward_success and not plan.failed
    return None

def _finish_save_layer(self, plan, success):
    with self._save_lock:
        plan.failed |= not success
        plan.pending_layer_count -= 1
        result = self._save_result(plan)
    if result is not None:
        plan.completion.set_result(result)

```

**为什么入队时不用拿计划锁。** 本地任务在首次 Save 前就能从选中的池映射确定。一个逻辑层即使写多个 Store，也只结算一次。把原来每层递增的计数改成批首赋值。封闭前它包含未发层和已发未完成层，封闭后只剩未完成层。集合只由 Forward 修改，后台只在锁内更新计数及结果。队列仍用原有线程安全实现。

| 例子，计划 3 层 | 后台已完成 | 封闭时还没发 | 扣除后计数 | 最终行为 |
|---|---:|---:|---:|---|
| 三层在 Forward 返回前完成 | 3 | 0 | 0 | 封闭时结算 |
| 三层都发出，仅一层完成 | 1 | 0 | 2 | 最后两层完成后结算 |
| 只发两层，第三层漏发或 Forward 中止 | 1 | 1 | 1 | 只等剩余一个已发任务，最终失败 |
| 本 rank 无任务，其他 rank 有任务 | 0 | 0 | 0 | 本地成功的 Forward 直接完成空计划，仍参与跨 rank 确认 |

`finish` 只调用一次，每个已提交层恰好结算一次。锁内只有封闭和最后一次完成中较晚的一方能看到两项条件同时满足，去掉旧的 `settled` 和全模型层集合比较。部分提交的句柄按第 3.5 节收齐后再结算。Forward 成功但漏层时仍按全局覆盖登记同序依赖，该 rank 的 Future 返回失败，避免各 rank 自行选择不同补写路径。

`sources.link_sources` 沿用 `sources.pin` 解析出的物理来源，按 Store 布局和页键找到本批已登记的条目。只在条目中的 Future 与 `completion` 一致时，才填入 `origins` 和 `_receipts_by_source`。全组按相同的逻辑覆盖登记，不能按本地是否负责写入决定键是否存在。完成后只留 Future 和来源标识，不保留计划、GPU 张量或地址表。[提交线程](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L320) 和[等待线程](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L377) 在再次阻塞取任务前释放局部引用，避免空闲时最后一个 `_LayerPut` 一直持有地址表与索引。

[`_offload_worker`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L285) 混合处理层任务与节点任务。`plan.prepared is None` 时先查询索引事件，未就绪就沿用 `layers` 稍后重试，首次成功准备后全批复用。随后通过 [`work.ready_event.query()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L244) 确认本层已写完再提交。[`_put_wait_worker`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L366) 按下节处理 ASU 句柄，部分提交时也保留已经发出的任务。

**已知缺项与执行失败分开处理。** 建计划时明确无法提前写的块不进入 `coverage`，留给节点补写。已列入计划却漏掉的层属于本地失败，封闭后等现有任务排空即可结算。其他 rank 仍按同一逻辑范围匹配回执，跨 rank 确认失败后统一失效。不能只在漏层的 rank 上临时补写，也不在本批自动重试。

### 3.5 ASU PUT 的完成与超时

**逐层 PUT 只用 Wait。** 提交线程将本层已发句柄放入 `put_wait_queue`，随后继续提交其他就绪层。独立等待线程按入队顺序取出每层的任务，直接调用 [`adapter.wait(tasks)`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1398)。等待期间不持有 `_save_lock`。队首慢写会推迟后续层的结果回收，已提交的传输仍可并行执行。

**超时按 PUT 失败处理。** 本方案依赖 [KV Client 的缓冲区复用约定](../../../kv_semantics/docs/zh/guide/kv-client-user-guide.md#L252)，即使任务仍在排队时达到[客户端等待时限](../../../ucm/store/asu/cc/asu_store.cc#L558)，`Wait()` 超时返回后该任务也不得再访问源页。客户端会[移除句柄](../../../kv_semantics/src/client/task/task_manager.cc#L110)，等待线程不重试。其他已发任务仍须收齐结果，调度线程按第 4.2 节确认失败、清理回执并解除读保护。

#### 图 B2　从拿到 ASU 句柄到解除源保护

图中假设计划已经封闭。即使某个分片失败，也要收齐本层其他已提交分片的结果。

```mermaid
sequenceDiagram
    participant B as _offload_worker()
    participant T as 等待线程<br/>【改】_put_wait_worker()
    participant S as UcmDirectStoreAdapter<br/>ASU
    participant L as UcmLayerWiseLinker
    participant Q as UnifiedRadixCache
    B-)T: put_wait_queue.put((work, tasks, error is None))
    par 其他任务
        B->>B: 继续处理 _offload_queue
    and 当前层回收
        T->>S: 【已有】直接调用 adapter.wait(tasks)
        S->>S: 依次等待本层每个已发句柄，记录首个错误
        S-->>T: 正常返回或抛出首个错误
        T->>L: 【改】_finish_save_layer(work.plan, success)
        L->>L: 更新 plan.failed，递减 plan.pending_layer_count
        L->>L: 【改】_save_result(plan) 判断本批是否结算
    end
    opt 最后一层已结算
        L->>L: 锁外调用 plan.completion.set_result(result)
        Q->>Q: 【改】check_hicache_events() 首轮 MIN 确认回收范围
        opt 本批可出队
            opt 本批是首个已确认失败的批次
                Q->>L: 【改】invalidate_failed_receipts(completion)
            end
            Q->>Q: 【新】sources.release(refs) 解除读引用
        end
    end
```

- **一个句柄只有一个消费者。** 逐层任务由等待线程直接 Wait，每个句柄只等一次。普通节点卸载及缺失块补写由提交线程沿用 [`_poll_node_offload`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1324) 的 Check → Wait 顺序。
- **部分提交也要收完。** [`submit_prepared_offload_layer`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1203) 返回 `(tasks, error)`。只要有句柄，Adapter 就会遍历全部句柄后再抛出首个错误。提交或执行任一失败，该层只结算一次失败。没有发出任何任务的提交失败可直接结算。

## 4. 从节点入树到释放资源

### 4.1 按 Block Key 匹配回执

**物理页号回答“后台还在读哪一页”，Block Key 回答“节点要存的内容由哪批负责”。** 请求入树时，SGLang 按实际节点重新构造传输，可能拆分前缀、截短窗口或选定状态边界。不能拿整个 Prefill 批次的页号列表当作节点页号。

| 用途 | 查什么 | 何时使用 |
|---|---|---|
| 防止源数据提前复用 | `(分配器实例, 物理页号或槽号)` → 在途引用数 | Worker 返回前登记，批次全局完成后解除 |
| 匹配逐层 PUT | `(store_group, page_key)` → `(completion, origins)`，`origins` 为物理来源集合 | 封闭时登记 Future，Wrapper 在同一调度线程补齐来源。节点按键匹配，无需 GPU 同步 |
| 确认节点 | `_NodeAck.dependencies` 和可选的 `missing` | 后台按 FIFO 输出一个本地结果，`UnifiedRadixCache` 汇总各 rank 后由 Wrapper 提交一次 |

#### Block Key 从哪里来

在同一个 Linker 的固定模型和布局下，用 `(store_group, page_key)` 作内存查找键。[`UcmLayerTransfer.store_group`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L164) 取自 [`bundle.name`](../../../ucm/integration/sglang/ucm_direct_linker.py#L776)，`page_key` 是 `PoolTransfer.keys` 中的一项，组装后对应 `UcmLayerTransfer.page_keys` 中的同一页。远端 [`_block_ids()`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L948) 仍使用原有的身份前缀、Store 组和页键，分片仍由 [`remote_shard`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1219) 指定。无需修改存储格式或重新计算一遍远端 ID。

| 原生传输 | 取键范围 | 匹配规则 |
|---|---|---|
| [FULL](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/full.py#L499) | `node.hash_value` 的全部页键 | 依照布局分别检查所需 Store 组。KV 和 Indexer 共用页键时，仍须覆盖组内所有分片 |
| [SWA](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/swa.py#L1237) | 节点实际持有的最后 `num_pages` 个键 | 仅检查实际窗口。C1/C2 等物理池按各自 `indices_from_pool` 使用来源池的键 |
| [MAMBA](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1135) | 只取 `node.hash_value[-1]` | 仅匹配这个节点结束位置的状态。早一个边界的快照不能替代它 |

**完整覆盖才登记。** 计划按全局 Store 布局判断该块所需的池、层和分片是否全部安排，再划分本 rank 的写入任务。回执代表一项待验证的写入承诺。一个 Store 组内缺少分片时不能当作整块命中。不同 Store 即使用同一页键也要各查一次。各 rank 都按同一份逻辑覆盖查表，不能凭本地 `future.done()` 或本地成败决定是否补写。命中后按第 4.3 节移交依赖。已移交的节点由原生 pending 状态去重。未移交的失败键在全局确认后再失效。

#### offload() 只做一次匹配和一次排队

```python
# 设计伪代码。required_blocks 只读池布局和 CPU 上的 keys。
def offload(self, transfers, session_id=None):
    dependencies, matched, missing = {}, {}, []
    for block in required_blocks(transfers, self._bundles):
        key = (block.store_group, block.page_key)
        receipt = self._block_receipts.get(key)
        if receipt is None:
            missing.append(block)
        else:
            future, origins = receipt
            dependencies[future] = None      # ACK 按批次去重
            if len(origins) == 1:
                matched[key] = future        # 清理按块，多个来源仍可复用

    if not dependencies:
        return super().offload(transfers, session_id)

    # 保留缺项的原始位置，切片完成后记录节点就绪事件。
    jobs = prepare_missing_only(transfers, missing) if missing else []
    pending = None
    if jobs:
        pending = _PendingOffload(0, [], [], self._record_transfer_events())
    self._offload_queue.put(_NodeAck(tuple(dependencies), pending, jobs or None))
    for key, future in matched.items():
        self._drop_receipt(key, future)       # 队列已接管依赖，不解除读保护
    return True
```

- **全命中**时只排入依赖。去掉 [原来的页号转换](../../../ucm/integration/sglang/ucm_direct_linker.py#L1731)，匹配无需 GPU 页号的 `.tolist()`、`.cpu()` 或重新构建物理地址。
- **部分命中**时按缺失 Store 和块在原传输中的位置切出缺项。仅缺 MAMBA 时允许缺少 KV 锚点。补写与批次 Future 可以并行推进，不能再调用一次会独立排队的 `super().offload()`。
- **全未命中**时由父类受理整节点。父类拒绝时原生 Wrapper 立即解锁。受理后进入同一条逐层后端队列，无本地写入任务的 rank 也保持节点结果顺序。

```mermaid
sequenceDiagram
    participant T as UnifiedRadixCache
    participant W as UnifiedCacheLinkerWrapper
    participant L as UcmLayerWiseLinker
    participant B as _offload_worker()
    T->>W: 【原】offload_nodes() 按节点处理
    W->>T: 【原】tree_core.build_external_linker_offload_transfers()
    W->>W: 按需调用【原】_drop_offload_skip_prefix()
    W->>T: 【原】_offload_node() 内调用 inc_lock_ref()
    W->>L: 【重写】offload(transfers)
    L->>L: 【新】_block_receipts.get() 查块，按 Future 去重
    alt 全命中
        L-)B: _offload_queue.put() 放入仅含依赖的 _NodeAck
    else 部分命中
        L->>L: 【已有】_expand() 和 _partition_offload() 筛出本 rank 的补写任务
        L-)B: _NodeAck 入队，to_submit 只暂存本 rank 的补写任务
    else 全未命中
        L->>L: 【已有】super().offload() 受理整节点
        opt 已受理
            L-)B: _offload_queue.put() 放入整节点传输
        end
    end
    opt _NodeAck 已入队且有单来源命中键
        L->>L: 【新】_drop_receipt(key, future) 清双向关联
        Note over L,B: ACK 持有 Future，物理页读保护保持不变
    end
    L-->>W: 返回是否受理，不等 I/O
    alt 已受理
        W->>T: 【原】tree_core.mark_external_linker_offload_pending()
        W->>W: pending_offloads.append() 保存节点锁
        B->>B: 【改】_offload_worker() 按序占位，按就绪情况提交
        B->>B: _offload_results.put() 按序输出一项
        T->>W: 【原】num_completed_offloads() 读取本地数量
        T->>T: 【原】_all_reduce_attn_groups() 首轮 MIN 对齐 n、k、s
        Note over T,W: 以下展示 n 大于 0 的节点路径，Save 回收见第 4.2 节
        T->>W: 【原】take_completed_offloads(n)
        W->>L: 【已有】pop_completed_offload() 逐项取结果
        T->>T: 【原】_all_reduce_attn_groups() 第二轮仅汇总节点成败
        T->>W: 【原】commit_completed_offloads()
        W->>T: 【原】tree_core.finish_external_linker_offload()
        W->>T: 【原】dec_lock_ref() 解锁一次
    else 未受理
        W->>T: 【原】dec_lock_ref() 立即解锁
    end
```

#### 节点补写如何让出提交线程

**P1 在 `UcmLayerWiseLinker._offload_worker` 内做。** 逐层任务已经能在事件未就绪时[推迟提交](../../../ucm/integration/sglang/ucm_direct_linker.py#L1637)。整节点任务出队后却会[立即调用提交方法](../../../ucm/integration/sglang/ucm_direct_linker.py#L1667)。[`_wait_transfer_events`](../../../ucm/integration/sglang/ucm_direct_linker.py#L998) 先同步索引事件，再按需同步 Forward 事件。若补写在这里阻塞，同一个线程就无法重试已暂存的层。

**节点按出队顺序进入 `nodes`，事件就绪后提交 PUT，结果按原顺序返回。** 暂未就绪的逐层任务放在 `layers`，可以先于等待补写的节点提交。

##### 图 E　B 批已发射，A 批补写期间继续提交 B 的层

SGLang 的[重叠调度](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L2269)在未提前处理上一批结果时，先发射 B 批，再处理 A 批的结果。假设 A 此时入树，只缺 MAMBA。因为 [Linker 持有模型的 Forward 流](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/registry.py#L248)，A 的节点事件可能排在 B 已提交的计算之后。B 的某层事件却可能更早就绪。

**这个优化让 B 已入队的层能及时重试。** 如果 A 的事件先完成，或[调度器先处理 A](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L2248)，同一流上未必有可提前的工作。图中另一个节点 C 用于说明确认顺序。

```mermaid
sequenceDiagram
    participant Q as Scheduler 与 Wrapper
    participant B as _offload_worker()
    participant G as GPU 事件
    participant S as UcmDirectStoreAdapter
    participant R as _offload_results
    Q-)B: 【新】save_layer(layer_id) 入队 B 的 DSA 层
    B->>G: work.ready_event.query() 检查 B 的层事件
    G-->>B: 暂未完成
    B->>B: layers.append(work)
    Q-)B: 【重写】offload() 处理上批节点 A，需补写 MAMBA
    B->>B: nodes.append(item) 保留 A 的 _NodeAck
    B->>G: 逐个查询 A 的 pending.ready_events
    G-->>B: 未就绪，保留原位
    Q-)B: 节点 C 的依赖已完成，排在 A 后面
    B->>G: 【改】_try_submit_layer() 重查 B 的层事件
    G-->>B: 本层已就绪，A 仍未就绪
    B->>S: 【已有】submit_prepared_offload_layer()<br/>先提交 B 的逐层 PUT
    S-->>B: 交回句柄，按图 B2 回收
    B->>G: 再查 pending.ready_events
    G-->>B: 已就绪
    B->>B: 【重写】_submit_node_offload() 处理 A
    B->>S: 【新】submit_node_into() 仅补写 MAMBA
    S-->>B: 将任务追加到 pending.tasks
    B->>B: node.to_submit = None，后续只轮询
    B->>B: 【已有】_poll_node_offload() 轮询补写
    Note over B,R: A 的依赖和补写均已结束
    B->>R: _offload_results.put() 输出 A 的结果
    B->>R: 再输出 C 的一个结果
    Q->>Q: 首轮 MIN 确认 n 后调用【原】take_completed_offloads(n)
    Q->>R: 经【已有】pop_completed_offload() 依次取结果
    R-->>Q: 返回 A 和 C 的结果
    Q->>Q: 第二轮 MIN 只汇总节点结果，经【原】commit_completed_offloads() 解锁
```

**提交前检查哪些事件**

沿用 [`record_transfer_ready()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L172) 和 [`_record_transfer_events()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L977)。这些事件在节点传输准备好后记录，由 `TransferReady.events` 传给 `pending.ready_events`。它们与图 A 的 `plan.indices_ready` 是不同批次阶段的事件，不能互换。

| 节点依赖 | 提交线程的动作 |
|---|---|
| 没有本地传输 | 本地写入部分直接完成。仍须等已有 Future，节点保留 FIFO 位置 |
| `pending.ready_events[0]`（原生局部变量 `indices_ready`） | 先 `query()` 确认节点索引准备完成。未就绪时暂不计算地址 |
| `pending.ready_events[1]`（可选的 `forward_done`） | 存在时也要 `query()`。未就绪则让出提交线程，先处理其他已就绪层 |
| 所需事件已就绪 | 只提交一次，保留任务句柄、地址和事件。随后走已有的节点完成轮询 |

新版 [`_offload_worker()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L285) 用 `_NodeAck.to_submit` 保存待提交的传输。全部有回执或本 rank 无需写入时，`missing` 和 `to_submit` 均为 `None`，只按顺序检查批次依赖。

```python
for node in nodes:
    pending = node.missing
    if pending is None:
        continue
    if node.to_submit is not None:
        if not all(e.query() for e in pending.ready_events):
            continue
        self._submit_node_offload(
            pending, node.to_submit, pending.ready_events, pending.observation
        )
        node.to_submit = None
    if pending.result is None or pending.tasks:
        self._poll_node_offload(pending)

while nodes:
    node = nodes[0]
    pending = node.missing
    if pending is not None and (pending.result is None or pending.tasks):
        break
    if not all(f.done() for f in node.dependencies):
        break
    ok = pending is None or pending.result
    self._offload_results.put(ok and all(f.result() for f in node.dependencies))
    nodes.popleft()
    queue.task_done()
```

- **轮询**。新到的层任务立即尝试提交。`next_poll` 按 [`_LAYERWISE_POLL_INTERVAL_S`](../../../ucm/integration/sglang/ucm_direct_linker.py#L56) 控制重试，先处理 `layers`，再检查 `nodes`。节点事件未就绪时直接跳过，提交线程可以处理其他层。
- **部分提交失败**。[`submit_node_into()`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1381) 逐个追加已提交的句柄。后一个 Store 报错时，即使 `pending.result` 已为 `False`，前一个 Store 仍可能在读源页。复用 [`_poll_node_offload()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1324) 收回所有句柄，避免提前解锁。
- **按序确认**。队首节点的本地 I/O 已结束、所有批次 Future 都已完成，才返回一项结果。没有本地 I/O 的 rank 也保留节点顺序，不额外创建 `_PendingOffload`。

### 4.2 Save 回收复用原生首轮归约

**Save 不增加通信轮次。** [`Scheduler._process_hicache_events()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L4299) 仍按原时机调用 [`UnifiedRadixCache.check_hicache_events()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4513)。仅在逐层 External Linker 分支，把原生首轮的 `[n]` 扩为 `[n, k, s]`。第二轮仍由 `n > 0` 触发，只传节点结果。

| 首轮 MIN 的字段 | 每个 rank 如何计算 | 归约后能确定什么 |
|---|---|---|
| `n` · `num_completed_offloads()` | 原生可取的节点结果数 | 本轮可提交前 `n` 个节点 |
| `k` · `completed_save_count` | 从 `pending_saves` 队首数到第一个未完成的 Future，成功和失败都算完成 | 前 `k` 批的本地写入在所有 rank 上都已结束 |
| `s` · `successful_save_count` | 从同一队首数到第一个失败或未完成的 Future | 前 `s` 批在所有 rank 上都成功 |

**如何定位首个失败批次？** `s < k` 时，按队首起算的第 `s + 1` 批在所有 rank 都已完成，但至少一个 rank 没有把它计入连续成功的批次，所以它一定失败。后面的批次即使已完成，首轮计数也无法分辨各自的成败，留到下一步轮询。各 rank 保持相同入队顺序，无本地 PUT 的 rank 也保留本批 Future。

| 首轮结果 | 本轮出队和解除读保护 | 回执处理 |
|---|---|---|
| `k = 0` | 无 | 保持原样 |
| `s = k > 0` | 前 `k` 批全部成功，一次回收 | 保留未移交的成功键 |
| `s < k` | 前 `s` 批成功，随后再回收首个失败批次 | 只清理仍指向该失败 Future 的键及反向关联 |

#### 调度线程如何确认节点和回收 Save

```mermaid
sequenceDiagram
    participant C as UnifiedRadixCache<br/>【改】check_hicache_events()
    participant W as UnifiedCacheLinkerWrapper
    participant G as Attention 通信组
    participant L as UcmLayerWiseLinker
    participant P as SourcePages
    C->>W: 【原】num_completed_offloads() 取本地节点数
    C->>C: 【新】扫描 pending_saves 队首，统计连续完成和连续成功
    C->>G: 【原】_all_reduce_attn_groups() 首轮 MIN，输入扩为三个计数
    G-->>C: n 个节点，k 批完成，s 批连续成功
    opt n 大于 0，沿用原生节点分支
        C->>W: 【原】take_completed_offloads(n)
        W->>L: 【已有】pop_completed_offload() 取 n 次
        C->>G: 【原】_all_reduce_attn_groups() 第二轮 MIN，仅节点成败
        C->>W: 【原】commit_completed_offloads() 更新树并解锁
    end
    Note over C,P: 以下只用首轮结果，即使 n 为 0 也执行
    loop 队首 s 个成功批次
        C->>C: 【新】pending_saves.popleft()
        C->>P: 【新】release(refs) 解除本批读引用
    end
    opt s 小于 k，下一批已确认失败
        C->>C: 【新】pending_saves.popleft() 取首个失败批次
        C->>L: 【改】invalidate_failed_receipts(completion)
        C->>P: 【新】release(refs) 解除失败批次读引用
        Note over C,W: 其余批次保留到下次轮询
    end
    C->>W: 【原】check_prefetch_events()
```

#### `check_hicache_events()` 逐层分支伪代码

```python
wrapper = self.linker
minimum = torch.distributed.ReduceOp.MIN
completed_save_count = successful_save_count = 0

for completion, _ in wrapper.pending_saves:
    if not completion.done():
        break
    # 首次失败后仍统计已完成批次，但不再读取后续批次的成败。
    if successful_save_count == completed_save_count and completion.result():
        successful_save_count += 1
    completed_save_count += 1

# 复用原生首轮归约，仅扩展输入。各 rank 都传相同形状的向量。
finish_counts = torch.tensor(
    [wrapper.num_completed_offloads(), completed_save_count, successful_save_count],
    dtype=torch.int, device="cpu",
)
self._all_reduce_attn_groups(finish_counts, minimum)
n, k, s = finish_counts.tolist()

# 原生节点路径保持不变。n 为 0 时返回空列表，跳过第二轮。
local_successes = wrapper.take_completed_offloads(n)
if local_successes:
    successes = torch.tensor(local_successes, dtype=torch.int, device="cpu")
    self._all_reduce_attn_groups(successes, minimum)
    wrapper.commit_completed_offloads([bool(v) for v in successes.tolist()])

# Save 回收不再通信。成功回执仍可供晚到的节点匹配。
for _ in range(s):
    _, refs = wrapper.pending_saves.popleft()
    wrapper.cache_linker.sources.release(refs)

if s < k:
    completion, refs = wrapper.pending_saves.popleft()
    wrapper.cache_linker.invalidate_failed_receipts(completion)
    wrapper.cache_linker.sources.release(refs)

wrapper.check_prefetch_events()
```

[`invalidate_failed_receipts()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1760) 调整为接收单个已确认失败的 `completion`。各 rank 用相同的队列位置找到本地 Future，即使本地成功也要清理。已接管回执的节点仍持有依赖，通过原生节点结果 MIN 阻止失败节点发布。若仅补写失败，其他成功批次的回执继续有效。

**示例**　同一轮没有节点完成，三个 Save 均已结束。

| 队列顺序 | A | B | C | 本地 `[n, k, s]` |
|---|---|---|---|---|
| Rank 0 | 成功 | 成功 | 成功 | `[0, 3, 3]` |
| Rank 1 | 成功 | 失败 | 成功 | `[0, 3, 1]` |

首轮 MIN 得到 `[0, 3, 1]`。本轮回收 A、B，只失效 B 的回执，C 的读保护仍在。若无新增任务，下轮得到 `[0, 1, 1]`，再回收 C。两轮调度各执行一次原生计数归约，都跳过节点结果归约。

### 4.3 MAMBA 延迟入树与多 Future

**SGLang 按实际入树的范围卸载节点，UCM 按 Forward 批次提前写入。** 普通分块 Prefill 会尝试在每个 Chunk 后做 checkpoint。是否真的插入节点取决于组件允许发布的长度。GLM-5.3 Flash 的 FULL + MAMBA 路径能说明为什么需要多个 Future。

#### 原生路径如何决定入树时间

1. [Scheduler.stash_chunked_request()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L4201) 在混部路径调用 [checkpoint_kv_cache()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/common.py#L235)。即使本次没有入树，下一个 Chunk 仍从 `extend_end` 继续。
2. [默认级别 2](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/exec_.py#L572) 下，无 SWA、未结束、没有命中状态分支点的混部请求会被 [`_defers_checkpoint()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L961) 推迟。[`prepare_for_caching_req()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L981) 返回 0。[统一树取各组件有效长度的最小值](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L1636)，因此这一段 FULL KV 也暂不入树。
3. [请求结束时](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/common.py#L409) 再次 checkpoint。若有可用状态，按[实际有效快照边界](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L939) 截取前缀。树在已有路径后为[剩余后缀创建叶节点](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1554)。无中间分支时，该叶节点就可能包含多个批次的完整页。

| 场景 | 对本方案的影响 |
|---|---|
| GLM-5.2，FULL / DSA | 正常逐 Chunk 入树时，新增后缀通常只引用一个批次。仅凭请求被切成多段，不能断定单个节点需要多个 Future |
| GLM-5.3 Flash，FULL + MAMBA，级别 2 | 普通混部、无分支且无 SWA 时，请求运行中的各个 Chunk 都可先写 DSA。最后一个 Prefill Chunk 也不自动发布 MAMBA。节点实际入树后，再按缺项补写状态 |
| 级别 2 的例外 | 命中状态分支点或 PD Prefill 已完成整个提示词时允许发布。带 SWA 的混合树也不走这条延迟判断 |
| 级别 3 | 中间和最后一个 Prefill Chunk 都可尝试提前 PUT 该边界的 MAMBA。需有有效跟踪快照且边界落在新增完整页内。替换槽由 SGLang 在 checkpoint 时申请 |
| DeepSeek V4.1 Flash，窗口池 | [SWA 分支边界](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/swa.py#L1024) 可能缩短有效长度。用节点返回的各池键确定覆盖，不套用 MAMBA 的延迟条件 |

原生[单元测试](https://github.com/sgl-project/sglang/blob/v1.0.0/test/registered/unit/mem_cache/test_hybrid_cache_checkpoints_level.py#L131)分别覆盖了级别 3、级别 2 延迟到结束、分支点、PD 完整提示词和带 SWA 的情况。下面的 Future 对应关系是 v1.0.0 逐层后端的行为。

#### 两批 DSA，一次节点确认

取混部、级别 2、无分支、两批各 2048 个 token、页长 256 的例子。假设无前缀命中，结束时可用快照恰好在 4096，节点不含额外 Decode 页。`K1…K16` 表示 16 个前缀页键，`F1`、`F2` 表示同一 rank 上两个批次各自的 Future。这里选取一个 DSA Store 组简写，其他组按相同规则匹配。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant T as UnifiedRadixCache<br/>UnifiedCacheLinkerWrapper
    participant L as UcmLayerWiseLinker
    participant B as _offload_worker()
    S->>L: 【新】save_layer(layer_id) 入队，第一批写 DSA 的 K1 至 K8
    L-)B: _LayerPut 入队，F1 为第一批的 plan.completion
    S->>T: 【原】checkpoint_kv_cache() 检查 2048 处快照
    T-->>S: 【原】prepare_for_caching_req() 返回 0，暂不入树
    opt 仅 F1 已成功，尚无节点结果
        S->>T: 【改】check_hicache_events() 首轮 MIN 得到 n=0，k=1，s=1
        T->>T: 【新】sources.release(refs) 解除第一批保护，跳过第二轮
        L->>L: _block_receipts 保留 K1 至 K8 对 F1 的引用
    end
    S->>L: 【新】save_layer(layer_id) 入队，第二批写 DSA 的 K9 至 K16
    L-)B: _LayerPut 入队，F2 为第二批的 plan.completion
    S->>T: 【原】release_kv_cache() 请求结束
    T->>T: 【原】checkpoint() 有效快照在 4096
    T->>T: 【原】offload_nodes() 调用 _offload_node() 加锁
    T->>L: 【重写】offload(transfers)
    L->>L: 16 个 DSA 页键归并为 F1 和 F2
    L-)B: _NodeAck.dependencies 包含 F1 和 F2<br/>missing 仅补写 MAMBA 的 K16
    L->>L: 【新】_drop_receipt() 仅清理已移交的单来源 DSA 键
    L-->>T: 已受理，持有一把节点锁
    B->>B: 事件未就绪可先处理其他层，见图 E
    B->>B: 两个 Future 和补写均结束
    B->>B: _offload_results.put() 输出一项
    S->>T: 【改】check_hicache_events() 首轮 MIN 同时确认节点数和 Save 进度
    T->>T: 【原】_all_reduce_attn_groups() 有节点结果，第二轮仅汇总节点成败
    T->>T: 【原】commit_completed_offloads() 发布并解锁
    T->>T: 【新】按首轮结果回收当前可出队的 Save
```

如果最新快照早于 4096，只匹配实际入树的页。若还包含未提前写的 Decode 页，这些页也进入缺项列表。**批次完成可以先解除源保护，但不能随 `pending_saves` 出队删除尚未移交的成功回执。** 否则晚到的节点会重复写第一批。

#### 回执何时清理

**节点拿到依赖、后台读完源页、树确认成功是三个时点。** [原生树](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1282) 只为未存储且没有 pending 标记的节点发起卸载。[原生 Wrapper](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L801) 在 `offload()` 返回成功后标 pending。这里利用调度线程串行执行的顺序，在 `_NodeAck` 入队成功后、返回 Wrapper 之前清理已经交接的单来源键，无需给节点提交方法再打 Patch。

| 时点 | Block Key 关联 | 源页或槽 |
|---|---|---|
| Forward 成功，节点尚未出现 | 每个键保存 `(completion, origins)`。反向表 `_receipts_by_source[source]` 只记关联的键 | `_pinned_pages` 按批次登记读者 |
| 节点先接管 | ACK 持有去重后的 Future。清理本次命中的单来源键，同一 Future 下其他键照常保留 | 不减引用。此时发生 free 仍须延迟 |
| PUT 先完成 | 未移交的成功键继续等待晚到节点。全局失败只失效对应 Future | 通过第 4.2 节的归约后解除本批保护 |
| 同键多个来源 | 按键匹配不读取 GPU 页号，不能区分物理来源。保留关联到来源逐一归还，最后一个归还时清键 | 各物理来源独立计数 |
| 同键被另一批覆盖 | 移除旧反向关联再登记新 Future。旧 ACK 继续持有旧 Future | 新旧批次独立释放 |
| 补写失败 | 原生节点不标记已存。下次按剩余键重新匹配，已消费的键可能需要重写 | 不能提前解锁或批量失效其他成功键 |

`source` 是分配器实例与物理页号或槽号的组合。反向表在对应分配器上。下面的 `unlink_source` 表示在该表删除一个键并移除空集合。所有修改在调度线程完成，入队失败不消费键。

```python
def _drop_receipt(self, key, future):
    receipt = self._block_receipts.get(key)
    if receipt is None or receipt[0] is not future:
        return
    del self._block_receipts[key]
    for source in receipt[1]:
        unlink_source(source, key)
```

实际归还某个来源时，先移出它的反向表项，再从相应 `origins` 中删除该来源，只在集合为空时移除该键。失败清理和同键替换复用 `_drop_receipt`。这些操作都不遍历其他物理页。批次失败时可沿用当前分支的失败扫描，成功时不扫描回执表。

**性能取舍。** 增加每个有效键的 CPU 来源关联和入队后定向删除，换取空表时直接放行原生 free。原生 pending 只保护同一节点，不能保证另一个同键节点不再写。验收时同时观察重复写入字节和 free 的页号回传次数，见第 8.5 节。

### 4.4 通信轮次与失败时的回收延迟

按同一调度步、相同节点完成数比较。下表只统计卸载分支调用 [`_all_reduce_attn_groups()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L424) 的次数。一次调用可能依次经过 CP 和 TP 组。GET 和 `check_prefetch_events()` 沿用各自的原生通信。

| 本轮已完成的任务 | 原生节点卸载 | 开启逐层 PUT | 第二轮内容 |
|---|---:|---:|---|
| 无 | 1 | 1 | 跳过 |
| 只有 Save，含失败 | 1 | 1 | 跳过 |
| 只有节点 | 2 | 2 | `n` 个节点结果 |
| 节点和 Save 都有 | 2 | 2 | `n` 个节点结果 |

首轮输入从 1 个 INT32 增至 3 个，每个 rank 的输入张量增加 **8 B**，长度与积压批次数无关。沿用[当前分支合并计数的做法](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L65)，GET 仍由 v1.0.0 的 `finish_loads()` 处理。

正常成功路径一次回收所有连续完成的 Save。出现失败时，每步最多确认一个失败批次，后续批次的回执和源保护可能多保留若干步。复用下一次正常轮询，不在本步追加通信或等待 I/O。

## 5. 三个模型在哪里触发 save_layer

只在绑定了主模型 Prefill 计划时触发。模型侧传原始 `layer.layer_id`，由 [`_build_pool_bundles()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L503) 和 Adapter 将层号映射到一个或多个 Store 内的分片。层号从 0 开始，下表用于核对布局，代码读取 `DevicePoolEntry.layer_mapping`。

| 模型与层 | Hook 位置 | 写入依赖和可重叠计算 |
|---|---|---|
| GLM-5.2，78 层 DSA | [KVLayer.store_mla()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv/router.py#L108) 返回后 | KV 和该层映射的 Indexer 写入已提交。可与本层 Attention、FFN 重叠 |
| GLM-5.3 Flash，11 层 DSA，L3、7、11、15、19、23、27、31、35、39、43 | 同一个 `store_mla()` 返回 Hook | 使用原始层号，混合池内部下标由路由器转换 |
| GLM-5.3 Flash，其余 34 层 KDA | [KDAAttnBackend.forward_extend()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/linear/kda_backend.py#L1091) 返回后 | Conv 和 Temporal 都已更新，才能保存该层状态。可与输出投影、FFN 和后续层重叠 |
| DeepSeek V4.1 Flash，L0～39 的 SWA，L20 的 C1，L2、8、14 的 C2 | [DeepseekV4AttnBackend.forward()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4372) 入口或返回，二选一 | 常规 CUDA 路径在入口发出 SWA 和来源层压缩 KV、Indexer 的就绪信号。需后端写缓存或提交窗口时改用返回点 |

### 5.1 DSA 共用一个写入 Hook

[DSA Prefill](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/dsa_backend.py#L2755) 和 [TRT-LLM 分支](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/dsa_backend.py#L4750) 都会先调用 `store_mla()`，再读取 KV。这个入口内部调用 `set_mla_kv_buffer()`，同时处理普通池与混合池，不再给底层 setter 重复打补丁。

独立计算 Indexer 的层先执行 Indexer。[CP interleave 路径](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/cp/interleave.py#L567) 返回前把 KV 通信流汇入当前流。复用 Top-K 的层按实际导出的池保存，不能以“是否算 Top-K”推断是否有 Indexer 分片。已知会绕过该写入点的路径应在建计划时排除相应块，交给节点路径。计划内漏层按第 3.4 节判失败。

### 5.2 DeepSeek 在 Backend 入口判定一次

[普通 CUDA 调用](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L2960) 传入 `save_kv_cache=False`，且[多流准备路径](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L2054) 已汇合 KV 与压缩来源流。此时`self.token_to_kv_pool.request_window` 为空 就可以在入口记录事件。若 `save_kv_cache=True` 或需要 `window.commit()`，等 `DeepseekV4AttnBackend.forward()` 完成 `_forward_attention()` 和适用的 `window.commit()` 后再触发。

不使用 `get_swa_key_buffer_radix()` 做通知。Sparse Prefill 会在[准备缓存视图](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4414)和[反量化](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4739)时两次读取同一层。读取次数与写入完成次数并不相同。

### 5.3 Packed Draft 只延迟关联层

从原生[打包映射](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L237)识别包含 Draft 的逻辑层。当前实现按逻辑层一次提交其全部 Store，因此第一版将该层整体延迟，避免把同层某个分片提前读走。其他层照常逐层提交。

| 场景 | Target 计算期间 | 最外层 Worker 返回前后 |
|---|---|---|
| 无 Draft | 每个有效层按表中时机提交 | 直接调用 `finish_layer_wise_saving` |
| GLM-5.2 单层 Packed NextN | 暂留 L0，L1～77 正常提交 | Draft Extend 完成写入提交后补发 L0 |
| DeepSeek DSpark 打包三层的示例 | 暂留 L0～2，L3～39 正常提交 | [inject_prefill()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L873) 之后补发 L0～2，包括 L2 对应的 C2 |

补发事件要排在 Draft 写入及必要的跨流依赖之后。最外层 Worker 负责封闭整个计划，内层 Target Worker 返回时不能提前封闭。未生成对应 Draft 数据的层不得确认成功。

`submit_packed_layers(linker)` 表示外层返回处的一段循环。只遍历已确认完成写入提交的打包层，在 `plan.remaining_layers` 中才调用 `linker.save_layer(layer_id)`。无 Draft 时省掉循环。Target 和 Draft 内部同层 Hook 都跳过打包层，Draft 专有后端不注册 Target 通知。若某条路径无法确认 Draft 是否写入，在建计划时将关联块留给节点路径。

## 6. 保留已有 CUDA Graph 切图点

**Eager 和 BCG 走同一套保存接口。** 区别在于由哪个执行点记录事件并通知当前计划。以下结论针对实际进入 BCG 的批次。完整静态图不能靠 Python Hook 在 Replay 时逐层执行。

| 路径 | 每次 Replay 如何触发 |
|---|---|
| DSA | [RadixAttention._eager_attention()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/radix_attention.py#L198) 是已有切图点，内部进入 DSA Backend 并执行 `store_mla()` |
| DeepSeek | 复用 [deepseek_v4_attention_with_output()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L804) 内的 [`attn_backend.forward()` 调用](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L831) |
| KDA 已走 eager 分支 | [RadixLinearAttention._eager_linear_attention()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/radix_linear_attention.py#L159) 调用 Backend，返回 Hook 正常执行 |
| KDA 录在图内 | [`_linear_extend_in_graph()` 为真](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/radix_linear_attention.py#L115)时，Replay 直接执行 GPU 图。捕获时固定每层的外部事件，Replay 在现有图段发射后通知当前计划 |

### 6.1 KDA 图内逐层通知

默认 Triton KDA 满足[捕获条件](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/linear/kda_backend.py#L641)时，L0、L1、L2 可能在同一段 GPU 图内。这些层在 Replay 时不会再次执行 Python 的 `forward_extend()`。要让 L0 的 PUT 与 L1 计算重叠，必须在 L0 状态写完的位置留下 GPU 信号。

| 方案 | 新增切图 | 同段内的重叠 | 推荐用途 |
|---|---|---|---|
| 复用已有图段末尾，整段共用一个完成事件 | 0 | L0 要等同段 L1、L2 算完 | 最小实现和性能对照，缺少外部事件支持时使用 |
| **图内固定层事件，段发射后用独立流转交** | **0** | **L0 的事件一完成就具备传输条件** | **推荐的逐层实现** |
| 捕获后查找 Record 节点，每批重绑 | 0 | 同样可在 L0 就绪后传输 | 需要保留原图、扫描节点、维护执行实例和绑定。当前方案不采用 |

**复用 SGLang 的三个位置。**

1. [DecodeCudaGraphRunner 的图内标记](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L741) 已使用持久外部事件。沿用 [make_external_event()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_utils/shared_read_event.py#L15) 创建事件，参考它只在真实捕获时 record 的做法。每个捕获图、图段和 KDA 层拥有各自的事件，不能直接挪用 Decode 的共享读完成事件。
2. [BreakableCUDAGraph.replay()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L380) 在 `seg.replay()` 后检查 `i < len(_break_fns)`，有对应回调才调用 `_break_fns[i]()`。利用这个 CPU 回调发出逐层通知，无需重写 Replay 循环，也不在每个 KDA 层再加 `eager_on_graph`。
3. 通过 [runtime_context.get_stream()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/runtime_context.py#L1671) 在捕获开始前取得专用通知流。该流只执行 event wait 和 record，不执行拷贝，不放在 Forward 流或调度流上。

### 6.2 同一个事件为什么不能直接交给后台

假设批次 A 已把固定事件 `graph_event`（L0） 的句柄放进后台队列。后台还未消费，批次 B 已经 Replay 同一张图并重新记录 `graph_event`（L0）。后台此时查询的是最近一轮记录，A 的任务就可能多等一批。固定三组轮转也不能保证慢存储在第三批前已消费完句柄。

CUDA 允许重复记录同一事件。已经提交的 `wait_event` 绑定调用时最近一次记录，之后的重新记录不会改变这次等待。每次图发射都会重新记录图内事件。参见 [CUDA Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) 和 [CUDA Graph Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html)。

所以必须在**图段发射后、下一次复用同一图之前**，由发射线程立刻把依赖转交给批次独立事件。不能让后台线程延后执行这次转交。

```mermaid
sequenceDiagram
    participant G as BreakableCUDAGraphCapture<br/>BreakableCUDAGraph
    participant K as KDAAttnBackend<br/>GPU 计算流
    participant N as notify_stream
    participant L as UcmLayerWiseLinker
    participant B as _offload_worker()
    Note over G,B: 捕获阶段，仅登记图内事件，不发 PUT
    G->>K: 捕获 L0、L1、L2
    K->>K: 【改】forward_extend() 后记录各层 graph_event
    G->>G: 【改】BreakableCUDAGraphCapture.__exit__()<br/>原捕获结束后包装回调，末段按需补通知
    Note over G,B: 批次 A，原图段数量不变
    G-)K: 【原】replay() 中发射 seg.replay()
    G->>G: 【原】图段 i 如有回调则调用 self._break_fns[i]()
    G->>G: 【新】回调读取 _active_linker.get()
    loop 【新】遍历 captured_layers 中的有效 layer_id
        G-)N: notify_stream.wait_event(graph_event)
        G-)N: ready_event.record(notify_stream)
        G->>L: 【新】save_layer(layer_id, ready_event)
        L-)B: 入队 _LayerPut，保留 A 的计划引用与事件，不重录
    end
    G->>G: 若有原 eager 回调，最后执行它
    par GPU 执行图内各层
        K-->>N: L0 写完，满足该层 graph_event
        N-->>B: L0 的 work.ready_event.query() 返回真
        K->>K: 继续计算 L1 和 L2
    and CPU 可继续发射
        G->>G: 后续图段或下一批
    end
    Note over G,B: B 批重录 graph_event，不影响 A 批已提交的等待
```

```python
# 每次 Replay 的图段回调内取当前绑定。原 eager 回调仍由外层照常执行。
linker = _active_linker.get()
if linker is None:
    return
remaining = linker.active_plan.remaining_layers
for layer_id, graph_event in captured_layers:
    if layer_id not in remaining or layer_id in linker.packed_layers:
        continue
    notify_stream.wait_event(graph_event)
    ready_event = device_module.Event()
    ready_event.record(notify_stream)
    linker.save_layer(layer_id, ready_event)
```

`graph_event` 随图存活，`ready_event` 由本批层任务持有，提交线程用 `query()` 确认它已就绪。按层执行顺序在同一通知流提交。不要对每层调用 `wait_stream(forward_stream)`，否则会等到整个已发射的图段结束。这里假设同一执行实例由调度线程串行发射。新增成本是每个活跃 KDA 层的一次流等待和一次普通事件记录，是否值得以第 8 节的 A/B 结果为准。

### 6.3 如何只改一个 BCG 位置

- **登记层。** 在现有 KDA 返回 Hook 中，通过 [get_breakable_capture_recorder()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L87) 取得当前捕获器。仅在目标模型且当前流真实捕获时，记录 `(段序号, layer_id, 固定事件)`。当前段序号取已结束段数 `len(recorder.cuda_graph._segments)`。捕获和 warmup 不创建保存计划。
- **安装回调。** 包装 [BreakableCUDAGraphCapture.__exit__()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L454)。原函数成功结束最后一段后，仅对包含 KDA 的段包装对应的 `_break_fns[i]`，先执行第 6.2 节的通知，再执行原回调一次。末段没有后继回调时在相同下标补一个纯通知回调，覆盖末层 L44。不可在中间插入元素导致后续回调错位。
- **运行时。** 回调只持有不可变的层号与图事件，动态获取当前计划。无计划或无 MAMBA 快照时跳过通知，原回调照常执行。使用了 v1.0.0 的两个私有字段，升级时需复核段和回调的下标关系。
- **段末对照。** 同一套回调也能实现最小版本。在图段发射后、调用原回调之前，在计算流记录一个普通事件，供本段待写层共享。这个版本连图内事件和通知流也不需要，但不能报告同段内的逐层重叠。

### 6.4 HiCache 可以复用到什么程度

[HiCacheGraphEvents](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/hicache_graph_events.py#L56) 解决的是 **GET 完成后图内计算才能读取状态**，每批 GET 的数据来源不同，所以需要改变图里等待的事件。PUT 方向相反，图内写入位置固定，变化的是图外消费者。使用固定事件和通知流就能把批次差异放在图外。

[HiCache 的启用逻辑](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend/utils.py#L49) 只检查 `enable_hierarchical_cache`。不能为了复用这段逻辑同时开启 HiCache 和 External Linker。保留原 GET 的执行次序，单独验证**外部命中且 KDA 在图内**时第一层读状态之前已等待对应层的 GET 完成。若实际分支缺少这条等待，优先在回放前接入已有 [wait_for_layer_loads()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/hicache_graph_events.py#L46) 验证正确性。它可能让计算等待整批 GET 完成，不能当成逐层 GET 的性能结果。

## 7. 跨批次源数据生命周期

**`SourcePages` 按物理来源记账。** `sources.pin(transfers)` 返回本批逻辑传输覆盖的物理页和槽集合 `refs`，以及块键到来源的映射 `blocks`。`sources.link_sources(blocks, completion)` 只关联仍属于该批次的回执。Wrapper 队列只保存 `(completion, refs)`。调度线程确认批次完成后，调用 `sources.release(refs)` 解除读保护。

原生 [`_offload_node()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L801) 要有节点才能加锁。两个请求共享前缀时，树可保留一份并[释放另一份物理页](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1513)。已入树节点的锁保护不了另一份还在读的来源。[静态池的 `record_host_transfer()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/static_kv_storage.py#L466) 也不登记页引用。

### 7.1 KV 与 SWA

交回调度器前，按 `(分配器实例, 物理页号)` 登记引用。共享同一 FULL 页的 KV、Indexer、C1/C2 在本批只记一次。不同批次持有同一页时累加引用。**归还物理页需要同时满足两个条件，原持有者已调用 free，且最后一个 PUT 读者已经退出。**

#### 为什么节点匹配省掉了回传，free 还可能需要

节点匹配已有 CPU 上的块键。`free` 的实参是本次实际返回的物理页号，可能混有其他请求的页、重复前缀页和窗口页。`refs` 只记录这次保存读了哪些页，不能据此推断将来哪一批页会一起释放。

[旧补丁](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L113) 在 [`has_saved_pages()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1792) 为真时先 `torch.cat(page_ids)`，再执行 `ids.tolist()`。如果输入在 GPU 上，读取这些值可能阻塞调度线程。成功回执在批次出队后仍可能存在。

**首版先减少进入慢路径的次数。** 复用原生 [`free_group_end()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L397) 和 [SWA 子分配器合批](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/swa.py#L661)。在实际分页分配器的 [`_release_page_ids(*page_ids)`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L382) 入口处理。以下判断只看该分配器的记录。

| 当前状态 | 处理 | 是否需要为本次检查读回 GPU 页号 |
|---|---|---|
| 无读引用，且没有需要清理的来源关联 | 原样调用原方法。其他池有读者也不影响该池 | 否 |
| 无读引用，尚有未移交的回执关联 | 删除本次归还来源对应的反向项，其他来源仍有效时保留键。整组原样放行 | 输入在 GPU 上时需要 |
| 仍有读引用 | 区分可归还和待归还页，只有实际命中的页延迟复用 | 输入在 GPU 上时需要 |

慢路径按一次入口调用处理。单个张量直接用，多个张量需要合并时只合并一次。已有 CPU 页号时直接读，GPU 页号合批后至多读回一次。全部可归还时沿用原参数，全部命中保护时暂不归还，只有混合组需要构造可归还的子集。同一批释放中已接管且没有读者的页可立即交回。只有仍在被读的页进入 `_deferred_free`，不为等待节点确认而扣留物理页。

#### D　处理一次 free，何时能把页交回原生分配器

图中处理对象是同一分配器的一组物理页。原生 free 和调度轮询都在调度侧运行。后台只报告 I/O 完成。

```mermaid
sequenceDiagram
    participant X as FULL 或 SWA 调用方
    participant A as 分页子分配器
    participant P as 分配器适配层
    participant R as 【原】_release_page_ids()
    participant Q as UnifiedRadixCache
    opt 归还分页 SWA
        X->>X: 【原】_free_swa_pages_cuda() 取物理页并清映射
    end
    X->>A: 【原】free_page_ids() 或原生合批释放
    A->>P: 【改】_release_page_ids() 归还一组物理页
    alt 该池无读引用且无回执关联
        P->>R: 原样传入 *page_ids，不取 CPU 页号
    else 该池需要核对来源
        P->>P: 合批取页号，查询 _pinned_pages
        opt 有可归还的页
            P->>P: 按 _receipts_by_source 清理旧关联
            P->>R: 归还可用页，整组放行时复用原参数
        end
        opt 有正在读取的页
            P->>P: 记入 _deferred_free，暂不归还
        end
    end
    P-->>A: 返回，不等待 PUT
    opt 上面有延迟归还的页
        Q->>Q: 【改】check_hicache_events() 首轮 MIN 确认本批可出队
        Q->>P: 【新】sources.release(refs) 递减引用
        opt 已收到 free 且最后一个读者退出
            P->>P: 清理旧关联，移出 _deferred_free
            P->>R: 合批归还一次，避免重新进入过滤
        end
    end
```

**例子。** 一组归还页为 `[7, 8, 9]`，只有 8 仍在被两批 PUT 读取。先归还 7、9，两个批次依次完成后，8 的引用从 2 降到 1，再降到 0，最后才归还 8。若节点已经接管这些单来源键，最后一个 PUT 读者退出后，该池两张表均空，下一次 free 便无需回传页号。

#### 适用范围

- **SWA。** 保留原生[解析并清除映射](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/swa.py#L591)和[传递物理页号](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/swa.py#L563)的顺序。延迟复用的是物理页，逻辑映射按时清除。按请求持有的环形槽不经过该路径。环形槽不走这套生命周期，不能当作分页 SWA 提前读出。
- **FULL 与 SWA 各包一次实际子分配器的 `_release_page_ids`。** [`free_segment()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L347) 与 [`free_group_end()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L397) 继续使用原实现。[SWA 合批](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/swa.py#L661) 交出的是清映射前解析的页号，后台不再从 FULL 索引反查。无需另外包装 `free`、`free_page_ids` 或创建映射副本。
- **不增加分片分配器分支。** [v1.0.0 参数校验](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/kv_shard_hook.py#L188) 已禁止 External Linker 配合 KV Cache Sharding。CP 的 `interleave` 不等同于该配置。
- **保护和计量。** 保留原生 [`set_reuse_guard_event()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L172) 对计算流的保护。它只覆盖相应写入，后台读源还需单独跟踪。

#### 保护量只接一个统计入口

[三个原生保护量查询](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4823) 都调用 [`UnifiedCacheLinkerWrapper.prefetch_size(pool)`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L508)。仅在逐层实例上包装此方法，返回 `original_prefetch_size(pool) + sources.deferred_size(pool)`。原生预取量照算，额外部分只统计池外仍被占用且原生未计入的资源。

| 池 | 额外占用 |
|---|---|
| FULL / SWA | 各池 `len(_deferred_free) × page_size` 个 token |
| MAMBA | `len(_deferred_free[PoolName.MAMBA])` 个槽，仅统计已收到 free 但尚未归还的槽 |

读保护仍落在请求或树持有的页上时不再加一次。回执、重复引用和原生已分配给请求的槽均不单独计费。统计只读集合长度。该适配扩大了 `prefetch_size` 在本实例上的含义，仅用于 v1.0.0 这三个保护量入口，不把返回值当作纯 GET 指标。升级时核对调用方。

### 7.2 MAMBA 复用 Ping-Pong 和 donate_tracking_slot

**SGLang 决定何时申请和交接槽，UCM 保护异步 PUT 正在读取的快照。** 例如请求的当前跟踪槽是 S7。Prefill 期间每个 KDA 层写完快照，后台即可从 S7 读取这一层的 Conv 和 Temporal。直到原生 checkpoint，SGLang 才尝试申请替换槽 S12。

#### `_ranges()` 按请求选择快照

1. **先保留 KV 和 SWA。** [`_ranges()`](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py) 按 Prefill 请求在 Batch 中的位置选新增完整页和有效窗口。没有完整页或指定了 `skip_radix_cache_insert` 的请求直接跳过。
2. **沿用原生的快照策略。** 启用 extra buffer 且本批有跟踪信息时，检查 [`mamba_prefill_track_mask_cpu[i]`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L2603)。对未结束且不属于 Session 的请求，调用 [`checkpoint_takes_state_slot(req)`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L872)。该方法处理空边界和 [Level 2 / 3 的延迟发布条件](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L961)。流式 Session 可能绕开[原生清理](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/common.py#L400)，因此其 MAMBA 不提前写入。INT8 checkpoint 的兼容性由原生 [Linker 池组装逻辑](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L544) 处理。
3. **匹配快照和页键。** 用 `req.kv.mamba_last_track_seqlen` 确定快照边界。仅当边界页对齐且位于新增页范围内，才追加 `PoolName.MAMBA`，读取 `batch.mamba_track_indices[i : i + 1]` 指向的 S7，使用该边界最后一页的键。分支快照可以早于当前 Chunk 末尾，因此不能一律取最后一个键。

#### 为什么 Lazy + Overlap 的最后一个 Chunk 也能提前 PUT

中间 Chunk 在下一次 Extend 之前由 [Scheduler 暂存](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L4340)。最后一个 Chunk 后，即使调度器先发射下一步，原生 Lazy 跟踪也保留当前快照 S7。

| 下一步 | SGLang v1.0.0 对跟踪槽的处理 |
|---|---|
| 普通 Decode | [`mamba_lazy_prealloc_at_boundary()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L3127) 在跟踪边界尝试使用另一位置。拿不到时清除跟踪标记，本步不写新快照 |
| 投机 Verify | [`mamba_lazy_spec_prepare()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L3176) 可能跨越边界时为另一位置准备槽，分配失败时记为 `-1`，跳过本次快照 |

上述行为保护了最后一个 Chunk 到首次 Decode / Verify 之间的快照。**连续 Prefill 的选槽规则不同。** 如果 checkpoint 拿不到替换槽，S7 仍属于请求，下一次跟踪可能直接覆盖它，期间不会调用 `free()`。

#### 为什么有 Ping-Pong 仍要保护 S7

以连续三次都跟踪快照、替换槽均分配失败为例。表中的 S7、S9 是物理槽号。

| Prefill 配置 | 第一次 | 第二次 | 第三次 |
|---|---|---|---|
| `extra_buffer`，开启 Overlap | S7 | S9 | S7 |
| `extra_buffer`，关闭 Overlap | S7 | S7 | S7 |
| `extra_buffer_lazy`，开启 Overlap | S7 | S7 | S7 |

[原生配置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/model_overrides/glm5_next.py#L24) 对支持 extra buffer、混部、开启 Overlap 且 PP=1 的 Glm5Next，在策略为 `auto` 时选择 Lazy。[Prefill 更新跟踪位置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L2721) 时，Lazy 保持原位置。普通模式仅在有两个跟踪位置时交替使用。交接成功时，原生 [donation](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv/requests.py#L342) 会更换该位置对应的物理槽。

#### 图 F　原生 checkpoint 如何处理 S7

[`prepare_for_caching_req()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1056) 只在需要交接时申请替换槽。若 Level 2 主动推迟 checkpoint，流程在分配前就返回，不进入下图。图中的 `_try_alloc_mamba_slot` 只在开启逐层 PUT 且启用 extra buffer 的组件实例上包装。

```mermaid
sequenceDiagram
    participant M as MambaComponent
    participant P as SourcePages 实例补丁
    participant S as SGLang 原生分配与交接
    participant F as 本地 plan.completion
    Note over M,F: Worker 已返回，pending_saves 中登记了源槽 S7
    M->>P: 【改】_try_alloc_mamba_slot(req)
    P->>S: 【原】先运行原方法，必要时淘汰并重试
    alt 分配成功，包括重试成功
        S-->>P: 替换槽 S12
        P-->>M: 直接返回 S12
        M->>S: 【原】donate_tracking_slot(..., req, S12)
        S-->>M: 请求改用 S12，返回 S7 供入树
    else 最终分配失败
        S-->>P: None
        opt 仍有受保护的 MAMBA 槽
            P->>P: 【新】用 mamba_last_track_idx 取旧槽号 S7
            loop pending_saves 中每个引用 S7 的未完成批次
                P->>F: 【新】completion.result()
                F-->>P: 本地 PUT 已结束，返回 True 或 False
            end
        end
        P-->>M: 保留原返回值 None
        M->>M: 【原】prepare_for_caching_req() 返回 0
    end
```

**分配成功。** [原生分配方法](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L842) 自行处理空闲表、释放可回收引用、淘汰和重试。只要返回了 S12，补丁直接透传。此路径不读取旧槽号，不遍历 `pending_saves`，不等待 PUT。SGLang 调用 [`donate_tracking_slot()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/static_kv_storage.py#L639) 交接，无需复制整份状态。

**最终失败。** 只在传入 `req` 且有 MAMBA 读保护时，取 `req.kv.mamba_last_track_idx` 指向的物理槽，与 `refs` 中的 `(PoolName.MAMBA, 7)` 匹配。KV 页 7、其他 MAMBA 槽和已完成批次均不触发等待。无请求的加载分配沿用原逻辑。原方法返回 `None` 时，补丁处理后仍返回 `None`，本次 checkpoint 跳过入树，不主动再试一次。

#### 源槽保护与批次回收

```mermaid
classDiagram
    direction TB
    class UnifiedCacheLinkerWrapper {
        +新增 pending_saves
    }
    class SourcePages {
        -新增 _pinned_pages
        -新增 _deferred_free
        -新增 _wrap_mamba_allocation(pending_saves)
        +新增 pin(transfers)
        +新增 release(refs)
    }
    class MambaComponent {
        +原生 prepare_for_caching_req()
        -包装 _try_alloc_mamba_slot(req)
        +原生 cleanup_after_caching_req()
    }
    class MambaSlotAllocator {
        +原生 alloc(need_size)
        +包装 free(free_index, owned)
    }
    UnifiedCacheLinkerWrapper --> SourcePages : 共用 pending_saves
    SourcePages ..> MambaComponent : 观察原生分配结果
    SourcePages ..> MambaSlotAllocator : 延迟归还在读槽
```

[`SourcePages._wrap_mamba_allocation()`](../../../ucm/integration/sglang/patch/v100/layerwise_source_patch.py#L45) 捕获 Wrapper 已有的 `pending_saves`。以下是实例包装的核心逻辑。

```python
def _wrap_mamba_allocation(self, pending_saves):
    allocate = self.mamba._try_alloc_mamba_slot
    pinned = self._pinned_pages[PoolName.MAMBA]

    @wraps(allocate)
    def take(req=None):
        slot = allocate(req)
        if slot is None and req is not None and pinned:
            kv = req.kv
            old_slot = kv.mamba_ping_pong_track_buffer[kv.mamba_last_track_idx]
            source = (PoolName.MAMBA, old_slot.item())
            for completion, refs in pending_saves:
                if source in refs and not completion.done():
                    completion.result()
        return slot

    self.mamba._try_alloc_mamba_slot = take
```

| 时点 | 等待或释放的条件 |
|---|---|
| Worker 返回前 | `sources.pin(transfers)` 登记物理槽，`finish_layer_wise_saving()` 返回本地 Future。Wrapper 追加 `(completion, refs)`，此处不等 PUT |
| 原生替换槽分配失败 | 等待旧槽关联的未完成本地 Future，避免同一请求原地覆盖。`True` 和 `False` 都表示本地 I/O 已结束。这里不出队、不改回执、不调用集合通信 |
| 原生请求释放、插入冲突或树淘汰 | 包装 [`MambaSlotAllocator.free()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/mamba.py#L87)，仅延迟归还仍受保护的槽。原生 `cleanup_after_caching_req()` 保持不变 |
| 调度轮询 | 第 4.2 节的首轮 MIN 确认批次可以回收后，`sources.release(refs)` 解除保护。只有已收到 free 且没有读者的槽才归还分配器 |

**性能取舍。** 调度线程的常规路径省去逐请求提前分配、替换槽额度计算和归还管理。最终分配失败且仍有受保护的 MAMBA 槽时，`old_slot.item()` 可能触发一次设备同步。`plan.completion` 是本地批次级 Future，可能连同批次内的 DSA 或其他请求一起等待。双槽模式下这次等待可能早于实际覆盖，换取 Prefill、Decode 和 Verify 无需额外的写前 Hook。可按第 8 节测量失败频率和等待时长。

[External Linker 与统一内存互斥](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/kv_cache_hook.py#L717)，本方案只使用静态存储。[`lease_state_slots()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/static_kv_storage.py#L618) 返回 `nullcontext()`，因此保持 `lease_checkpoint_state_slots` 原样。

### 7.3 失败、资源压力和退出

- **GET 失败。** 保留原生 `finish_external_linker_loads`、`skip_radix_cache_insert` 和分块中止流程。已发 PUT 的源引用按第 4.2 节回收。远端写入的可见性风险见第 1.3 节。
- **资源压力。** `has_headroom()` 只检查 KV / SWA。余量不足时，整个批次沿用节点卸载。MAMBA 分配失败发生在原生 checkpoint 阶段，已提交的 DSA 和 KDA PUT 继续执行。旧槽是否需要等待见第 7.2 节。
- **PUT 失败。** Forward 抛错时在 `finally` 中封闭计划。未发出任务的失败可直接结算，已发出的任务按第 3.5 节收齐结果。失败的节点不标记已存。沿用 ASU 仅允许完整块命中的约定。
- **重置与退出。** [原生 Wrapper](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L887) 先调用后端，再进入 `_clear_state()`。外层 Worker 已在 `finally` 封闭提交，无需遍历 `save_plans` 或二次封闭。复用 [`_offload_queue.join()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1421) 和 [`put_wait_queue.join()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L383)。层任务在句柄移交后才结束提交队列计数，等待线程结算后再结束等待队列计数。节点占位直到输出结果，延迟提交期间不提前 `task_done()`。两条队列排空后，`_clear_state()` 再释放残留引用并清理回执。
- 普通请求结束时不额外 Hook `release_request()`。源的实际归还、失败回执失效和退出清理覆盖回执生命周期。批次事件由任务持有，固定事件随图销毁。

## 8. 具体 Patch 点与实现顺序

本节改动限定在 UCM 的 SGLang 适配层，运行时补丁放在 `patch/v100/`。沿用现有 ASU 启动脚本、SGLang 原生配置接口和动态工厂。UCM 路径相对 [ucm/integration/sglang](../../../ucm/integration/sglang/)。

### 8.1 版本入口和启动顺序

**在现有 `Scheduler.init_model_worker()` 包装入口完成选类。** 每个 Scheduler 进程在 [`publish()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L7132) 发布运行时配置后进入初始化。UCM 从启动参数取得 YAML 路径，复用 [`_load_extra_config_from_yaml()`](../../../ucm/integration/sglang/ucm_connector.py#L30) 读取根节点。三个模型共用这个入口。

[`get_startup_linker_config()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/linker_factory.py#L31) 返回深拷贝。仅修改局部字典不会影响后续工厂。若配置与选中的实现不同，UCM 同时更新副本的 `linker_module_path` 和 `linker`，再通过 [`get_context().override()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/runtime_context.py#L1123) 写回当前进程的已解析配置。原始命令行、YAML、`linker_extra_config`、`load_mode` 和 `prefetch_policy` 保持不变。

```python
# patch/v100/__init__.py 中的启动顺序，省略配置解析细节
enabled = _select_linker()
if enabled:
    install_protocol()
    install_layerwise_hooks(self.model_config.hf_config)
result = original(self)
if enabled:
    wrap_execution(self)
```

两个 UCM 类名都按 YAML 定模式。沿用早期手填 `UcmLayerWiseLinker` 的部署也应显式设置 `use_layerwise: true`。其他动态 Linker 和内置后端跳过上述选类逻辑。[`UcmDirectStoreAdapter.from_config()`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L313) 仍按原路径读取 Store 参数，选类和 Hook 安装都不放在 Adapter 构造阶段。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant P as UCM 初始化补丁
    participant R as RuntimeContext
    participant F as linker_factory
    Note over S,F: 启动脚本不变，传入 UcmDirectLinker 和 UCM_CONFIG_FILE
    S->>P: 【改】进入 init_model_worker()
    P->>F: 【原】get_startup_linker_config()
    F-->>P: 返回当前配置的深拷贝
    P->>P: 【已有】_load_extra_config_from_yaml() 读取 use_layerwise
    alt true
        P->>R: 【原】override() 选 ucm_layerwise_linker.UcmLayerWiseLinker
        P->>P: 【新】install_protocol() 安装接口和 Wrapper 入口
        P->>P: 【新】install_layerwise_hooks() 注册写入点和捕获回调
    else false 或省略
        P->>P: 沿用 UcmDirectLinker，跳过逐层 Hook
    end
    P->>S: 调用原 init_model_worker()
    S->>S: 【原】init_all_cuda_graphs()
    S-->>P: 原方法返回，self.model_worker 已确定
    opt use_layerwise 为 true
        P->>P: 【新】wrap_execution(self) 包装调度和外层 Worker 入口
    end
    P-->>S: 完成模型初始化
    S->>F: 【原】build_kv_cache() 经 registry 调用 get_startup_linker_config()
    F->>R: 【原】get_memory() 读取生效配置
    R-->>F: 返回当前进程的配置
    F-->>S: 返回供 registry 使用的配置副本
    S->>F: 【原】registry 调用 create_unified_cache_linker()
    F-->>S: 返回所选类的实例
    S->>S: 【原】cache.init_cache_linker(linker) 创建 Wrapper
```

| 顺序 | 位置 | 操作 |
|---|---|---|
| 1 | [patch/apply_patch.py](../../../ucm/integration/sglang/patch/apply_patch.py#L72) | 在 `_has_native_external_linker()` 的提前返回前分派 v1.0.0。保留版本判断和 `ENABLE_UCM_PATCH`，复用原生动态工厂 |
| 2 | [patch/v100/__init__.py](../../../ucm/integration/sglang/patch/v100/__init__.py) | 包装 `Scheduler.init_model_worker()`。进程发布配置后再读取 `UCM_CONFIG_FILE`。仅逐层模式通过 `install_protocol()` 安装三个接口和 Wrapper 入口 |
| 3 | [`Scheduler.init_model_worker()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1201) 进入时 | 按 YAML 选类并按需调用 `get_context().override()`。仅开启逐层模式时按模型安装写入 Hook。需要 KDA 图内通知时，在 [`init_all_cuda_graphs()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1219) 之前安装捕获回调，通知流在设备初始化后、捕获前取得 |
| 4 | 同一个初始化方法返回时 | [`self.model_worker`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1280) 已选定。逐层模式下包装 `Scheduler.run_batch` 和这个实例的 `forward_batch_generation`。此时不创建 Linker，也不提前读取 `tree_cache` |
| 5 | [`build_kv_cache()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L641) 期间 | [registry](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/registry.py#L237) 调用 `get_startup_linker_config()` 读取当前进程的生效配置，原生工厂创建对应 Linker。Wrapper 仅为逐层后端建立批次队列。源保护补丁绑定实际分配器。进入 `run_batch()` 时读取当前 Wrapper 和此时已初始化的 `scheduler.copy_stream` |

**启动时安装 Hook 和每批执行 Hook 分开。** 原生捕获早于缓存构建，只在 Linker 构造函数中注册 KDA 会错过捕获。每批仅在 `Scheduler.run_batch()` 入口准备一次，最外层 Worker 负责绑定和结束提交。

### 8.2 运行时补丁清单

本节只面向 SGLang v1.0.0 的逐层 PUT。MAMBA 快照选择和源槽保护仅改动 `patch/v100/` 下的两个文件。0.5.21、普通 `UcmDirectLinker` 和启动参数保持原样。

#### 必需的公共改动

| 文件 | Patch 点 | 执行时机与行为 |
|---|---|---|
| `unified_cache_linker_patch.py` | `UnifiedCacheLinker` | 启动时安装 `start_layer_wise_saving`、`save_layer`、`finish_layer_wise_saving`。原有加载和节点接口保持原样 |
| `__init__.py` | `Scheduler.init_model_worker` | 读取 `use_layerwise`，按需更新运行时配置，在捕获前安装模型 Hook。初始化返回后包装以下两个实例入口 |
| `unified_cache_linker_patch.py` | `Scheduler.run_batch` | 原方法执行前调用 Wrapper 准备本批。保留原生输入解析、流依赖和结果处理 |
| 同上 | `model_worker.forward_batch_generation` | 只在最外层通过 `layerwise_saving()` 绑定 Linker、登记源保护并结束提交 |
| 同上 | `UnifiedCacheLinkerWrapper.__init__`、`prepare_layerwise_save`、`layerwise_saving`、`_clear_state` | 初始化 `_prepared_save = None` 和 `pending_saves`。准备时发起 D2H 后计算块键，执行时取走临时数据，结束时只入队 Future 与源引用 |
| 同上 | [`UnifiedRadixCache.check_hicache_events`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4513) | 只在逐层 External Linker 分支把原生首轮计数扩为 `[n, k, s]`。第二轮仍只汇总节点成败。回收前 `s` 个成功批次，`s < k` 时再清理并回收首个失败批次。最后沿用原生预取检查 |
| `layerwise_source_patch.py` | 实际 FULL / SWA 分页分配器的 `_release_page_ids` | 第 7.1 节按分配器维护 `_pinned_pages` 计数、`_deferred_free` 及来源关联。无关联且无读者时直接放行，其他情况复用原生合批。只延迟归还实际被读的页，空闲列表沿用原实现 |
| `unified_cache_linker_patch.py` | 只包装逐层实例的 [`UnifiedCacheLinkerWrapper.prefetch_size(pool)`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L508) | 仅将 `sources.deferred_size(pool)` 加到原生值上。MAMBA 按延迟归还的物理槽数计量。保持 `full_protected_size`、`window_protected_size`、`mamba_protected_size` 原样 |

#### 仅在对应模型或存储路径安装

| 文件 | 条件及 Patch 点 | 执行时机与行为 |
|---|---|---|
| `layerwise_put_patch.py` | GLM 两种模型的 `KVLayer.store_mla` | 当前层 Save 前，在写入返回后按原始层号过滤，再调用 `linker.save_layer(layer_id)`。底层 setter 不重复通知 |
| 同上 | DeepSeek 的 `DeepseekV4AttnBackend.forward` | 当前层 Save 前，根据 `save_kv_cache` 和窗口提交责任选择入口或返回，单层只通知一次 |
| 同上 | GLM-5.3 Flash 的 `KDAAttnBackend.forward_extend` | 当前层 Save 前，Eager 路径在快照写入后调用 `linker.save_layer(layer_id)`。真实捕获时登记固定图事件 |
| 同上 | KDA 位于 BCG 图内时的 [`BreakableCUDAGraphCapture.__exit__`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L454) | 捕获结束时包装已有图段回调并补齐末段。Replay 时在当前层 Save 前仅转交本批本地有效层的依赖。保留原生 `replay` 和图段数量 |
| `unified_cache_linker_patch.py` | `prepare_layerwise_save()`、`_ranges()` | 按原生跟踪标记、checkpoint 策略和页边界选择 MAMBA。直接使用 `batch.mamba_track_indices`，不申请替换槽 |
| `layerwise_source_patch.py` | `SourcePages.has_headroom()` | 仅核对已有在途批次的 KV / SWA 余量，不按 MAMBA 空闲槽数筛选请求 |
| 同上 | `MambaSlotAllocator.free()` | Worker 返回前登记旧槽保护。收到 free 时延迟归还正在读取的槽，最后一个读者结束后放行 |
| 同上 | [`MambaComponent._try_alloc_mamba_slot`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L842) | `SourcePages._wrap_mamba_allocation()` 只包装当前逐层实例。先完整调用原方法，若传入请求且最终返回 `None`，有受保护的 MAMBA 槽时才核对 `pending_saves` 并等待关联的本地 Future。保留原返回值 |

#### UCM 后端内部的改动

v1.0.0 的 [`UcmLayerWiseLinker`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L82) 位于 `ucm_layerwise_linker.py`。`ucm_direct_linker.py` 中的同名类继续服务于 0.5.21。多 Store 补写的部分提交处理涉及 [`ucm_direct_store_adapter.py`](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1242)。以下变更限定在逐层后端，不扩展 UCLinker 的公开协议。

| 改动位置 | 本次职责 |
|---|---|
| `layerwise_put_patch.py` 与 `UcmLayerWiseLinker` | 用 `_active_linker` 将当前 CPU 调用路由到 Linker。仅在计划生效时绑定，捕获时不绑定。子类使用 `active_plan` 和按静态打包映射确定的 `packed_layers` |
| `_SavePlan`、`_LayerPut` 与三个保存方法 | 用 `remaining_layers` 替代 `queued_layers`，每批一次初始化 `pending_layer_count`。将任务字段 `save_index` 替换为 `plan`，包括提交失败、等待完成及错误日志。日志按层号和已有请求或块信息定位，不为日志新建批次表 |
| `offload()` 和 `_NodeAck` | 删除匹配时的 GPU `.tolist()`。将单个 `receipt` 改为去重的 `dependencies` 和可选的 `missing`。入队后按键移除单来源关联，ACK 持有依赖。全未命中沿用父类 |
| `_try_submit_layer`、`_put_wait_worker` | 共享索引就绪事件，首次准备前以 `plan.indices_ready.query()` 确认 CPU 视图可读，无事件直接准备。等待线程按入队顺序调用 `adapter.wait(tasks)`，收齐本层结果后调用一次 `_finish_save_layer` |
| `_offload_worker`、`_NodeAck` | 节点先在 `nodes` 占位，`_NodeAck.to_submit` 保留就绪前的输入。新到的层任务立即尝试提交，节点结果按队首顺序返回 |
| `_submit_node_offload`、`_poll_node_offload` | 逐层子类重写前者，节点事件就绪后提交，保留 `pending.tasks` 中所有已发句柄。后者直接复用父类轮询，部分提交失败时收齐结果再确认 |
| Adapter 的节点提交分支 | 复用 `_prepare_transfers` 和 `_submit_dump`，逐层后端将已提交任务直接积累到调用方提供的 `pending.tasks`。与原 Direct 调用隔离，保留原 [整节点提交失败清理用例](../../../test/test_sglang_direct_preparation.py#L830) |
| `invalidate_failed_receipts`、源归还、`reset` | 失败时仅传入首个已确认失败的 Future，只清仍指向它的键及反向关联。正常批次出队解除读保护，保留未被节点接管的成功回执。重置时排空两个队列后清表 |

**以下位置保持原样。** ASU 启动脚本、`get_startup_linker_config()`、`create_unified_cache_linker()`、`resolve_forward_inputs`、内部 Target / Draft Worker、Wrapper 的 `reset`、`close` 和 `release_request`，以及 `finish_external_linker_loads`、`finish_loads`、`_defers_checkpoint`、`prepare_for_caching_req`、`cleanup_after_caching_req`、`donate_tracking_slot`、节点锁、节点拆分和 `commit_completed_offloads`。原生模型算子、Store 注册、`DevicePoolGroup` 和 GET 计数器均复用。

### 8.3 建议落地顺序与验收

[CPU 回归用例](../../../test/test_sglang_v100_layerwise.py)覆盖提前写入不申请槽、快照未对齐、原生分配成功、分配失败后按池和旧槽匹配、多批读取同一槽、本地 PUT 成功或失败、延迟归还计量和节点只补缺项。GPU 上的实际重叠、跨 rank 一致性和 ASU 回读仍需实机验证。

| 顺序 | 覆盖场景 | 通过条件 |
|---|---|---|
| 1a. 启动开关 | 原样运行 GLM 和 DeepSeek 的 ASU 脚本，分别省略 `use_layerwise`、设为 `false`、设为 `true` | 三次命令行均传 `UcmDirectLinker`。前两次实际实例为 `UcmDirectLinker`，无逐层 Hook。第三次捕获前完成选类与写入 Hook 注册，缓存构建后实际实例为 `UcmLayerWiseLinker` |
| 配置隔离 | 对比运行时配置和初始化前的配置，检查其他动态 Linker | 仅目标 UCM 后端按需改变 `linker`，其他字段原样保留。非 UCM 后端不读取 ASU YAML，不安装逐层 Hook |
| 1b. 首次逐层 PUT | GLM-5.2 Eager 仅切换 YAML 开关做对照 | 关闭时仍按节点写。开启时首个可写层的实际传输早于整次 Prefill 结束，节点入树不重复 PUT |
| 2. 多池和跨批次 | DeepSeek 分块 Prefill、窗口滑动、混合前缀命中、按池布局选择写入 rank | Store 键、各层分片和回读内容与节点基线一致。慢写时下一步可以发射，旧物理页不会提前重用 |
| 跨批计划引用 | 封闭 A 后立即发射 B，延迟 A 的 GPU 就绪事件，让 B 先提交并完成 PUT。覆盖先封闭、先完成、漏层、空计划与 Forward 异常 | A 只更新 `work.plan` 指向的 A，B 的计数不变。外层返回后 Hook 已解绑，`active_plan` 已清空，每个 Future 只完成一次。队列空闲且局部引用释放后最后一批计划可回收 |
| 3. KDA 快照 | GLM-5.3 Flash，分别覆盖有快照、无快照、分支快照、槽位紧张 | 只保存真实快照。记录 slot ID 和边界，确认 donation 交接，无额外状态拷贝，无覆盖或泄漏 |
| Lazy + Overlap | Level 2 普通混部、分支点、PD 完整提示词、混合 SWA 树，以及 Level 3 最后一个 Chunk。下一步分别接 Decode 和 Verify | 服从 `checkpoint_takes_state_slot()`。符合策略的跟踪快照允许提前 PUT。下一步无空槽时不覆盖 S7 |
| 原生分配与重试 | 首次分配成功、淘汰后重试成功、两次均失败、无请求的加载分配 | 前两种直接 donation。无请求时沿用原结果。最终失败仍返回 `None`，只在旧槽存在未完成的读者时等待 |
| 准备失败 | KV / SWA 余量不足、`start_layer_wise_saving()` 返回 `False` 或准备抛错 | 不从 MAMBA 空闲表取槽，`_prepared_save` 为空 |
| 旧槽覆盖 | Lazy 或单槽连续写 S7，双槽交替写 S7、S9。构造同号 KV 页、其他 MAMBA 槽、S7 的多个本地 Future 以及某个 PUT 失败 | 只等待 `(PoolName.MAMBA, 7)` 的未完成 Future。等待不移除 `pending_saves` 条目，后续正常归约、回收和失败处理 |
| 保护量 | FULL、SWA 同页号，MAMBA 成功交接或保留旧槽，同时存在预取 | 仅实际延迟归还的资源计入额外用量。回执和树锁不重复计费，清理后恢复基线 |
| 4. 图与 Draft | 同一 BCG 图连续跑两批，关闭或开启支持的投机模式 | 开关逐层 PUT 前后图段数一致。事件不串批，KDA 图内能在下一层计算期间启动传输，打包层晚于 Draft 写入 |
| 5. 级别 2 延迟入树 | 复现第 4.3 节的两批示例，让 F1 在入树前先完成并回收 | `K1…K16` 均命中，依赖去重为 F1、F2。只补写末页 MAMBA。打乱完成顺序仍只确认一次、解锁一次 |
| 6. 更新[旧拒绝用例](../../../test/test_sglang_layerwise_put.py#L285) | 同一 Future 覆盖多页、跨批命中、部分命中、全未命中、相同页键不同 Store | 分别验证一次依赖、多个依赖、仅补缺项、父类整节点卸载、Store 隔离。全命中路径不取 GPU 页号 |
| 7. 回执与回收 | 旧页归还后同键已有新回执、跨 rank 失败、补写失败、取消和 reset | 批次独立回收，旧页不误删新回执。任一依赖失败不发布节点，补写失败不失效其他成功批次。退出无残留引用和锁 |
| Save 计数与归约 | 扩展[已有轮询测试](../../../test/test_sglang_layerwise_put.py#L198)，覆盖 `[0, 2, 2]`、`[0, 3, 1]`、`[1, 2, 0]`、队首未完成、连续失败和无本地 PUT 的 rank | 所有 rank 同序出队。三例分别回收 2、2、1 批，归约次数分别为 1、1、2。第二轮只传节点结果。未完成的 Future 不取结果，后续批次不提前解除读保护 |
| 按键接管 | 同一 Future 对应 K1、K2，节点只接管 K1。覆盖多来源、入队失败、节点拆分和重试 | 单来源 K1 入队成功后双向关联消失，K2 仍可命中。入队失败不删键，多来源保留。ACK 仍等 Future，未完成的 PUT 仍占读引用 |
| 8. 同一请求 GET 和 PUT | 单独运行 A、A 与 B 混批、全批命中部分前缀、无新增完整页 | 对照第 1.3 节页号。A 的前缀不重复写，新增完整页随层入队。A、B 共用一个计划。没有有效传输时跳过保存 |
| GET 失败回读 | 注入 A 单 rank 中间层 GET 失败，记录已发 PUT。用独立请求绕开本地树缓存回读相同前缀及后缀，与重新计算结果对照 | 核对 A 中止、跳过入树、源引用最终释放。若回读命中错误 KV，记录为数据正确性缺陷，不能仅凭原生中止判定通过 |
| Decode 转 Extend | 纯转换批、混合批、首个请求有 GET 且下一个请求有快照 | 纯转换批无复制、哈希或层事件。混合批只取 Prefill 请求，使用其原始 Batch 索引 |
| 9. 索引共享与哈希 | 延迟索引复制，分别让后台、调度线程先到达使用点。对比同步版的页键、物理页和分片地址 | CPU 在复制结束前可以完成哈希。两端结果与同步版一致，同源只复制一次，未就绪不读槽号，延迟 PUT 不阻塞 Worker 返回 |
| 10. 源页保护 | 重复前缀释放、SWA 滑窗、MAMBA 槽交接、两批读同一页，分别让 free 或 PUT 先完成 | 原生映射按时清除，物理页或槽只在最后一次读取结束且收到 free 后归还一次。池用量统计不重复 |
| 11. 计划内漏层 | 对比未纳入计划的 MAMBA 与已纳入却未通知的层 | 前者只补缺项，后者在已发任务结束后判失败，所有 rank 不发布该失败节点 |
| 12. ASU 写入分工 | 分别覆盖 CP8、CP1，检查复制池、非复制池和无本地任务的 rank | 写入方和分片范围与 Direct 一致。无本地任务的 rank 跳过逐层事件和空提交，仍按同序登记和解除源保护 |
| 13. 归还物理页 | 单张量、合批、跨池同页号、仅有回执、整组命中和部分命中 | 未关联池不额外读回。其他组合每次入口至多一次页号读回，无旧回执残留、误删或重复归还 |
| 14. ASU 慢写 | [20 层等待线程用例](../../../test/test_sglang_v100_layerwise.py#L192) 阻塞首层 Wait，分别模拟成功和超时 | 其余 19 层仍能提交，批次不提前完成。按提交顺序对每个句柄 Wait 一次，逐层 Check 调用数为零。首层超时也要收齐后续结果，整批判失败 |
| 15. 部分提交与失败 | [部分提交用例](../../../test/test_sglang_v100_layerwise.py#L229) 将已发句柄和提交失败标记一起入队，随后发送退出信号 | 等完已发句柄后该层只结算一次失败，线程退出时队列计数归零。跨 rank 确认后失效回执，解除该批读引用 |
| 16. 节点 A、批次 B、节点 C | 复用[节点 FIFO 用例](../../../test/test_sglang_layerwise_put.py#L255)。先暂存 B 的层任务，分别延迟 A 的索引或 Forward 事件，让 B 层先就绪、C 节点先完成 | B 可早于 A 提交，A、C 各确认一次且顺序不变。覆盖无本地补写、部分提交失败和正常 reset，队列计数归零 |

### 8.4 KDA 的专项验收

在相同提示词、模型、batch 和 Store 下，对比 **A 按节点写、B 按图段发射后写、C 图内层事件写**。先确认实际进入 BCG 和实际提前保存的快照数。仅测默认 level 2 很可能只测到 DSA 的收益。B 和 C 使用相同的 DSA Hook、源页保护和写入范围，单独比较 KDA 事件策略。

| 检查项 | 观察什么 |
|---|---|
| 是否提前传输 | 对 L0～L2 在同一图段的样本，比较 L0 实际读源地址的时刻与 L2 完成时刻。C 有机会早于 L2，B 必须晚于 L2 |
| 事件是否串批 | 在后台消费 A 批事件前，连续 Replay 相同形状的 B、C 批。检查 A 的写入不依赖 B、C，快照内容与对应批次匹配 |
| 末段与空计划 | 核对 L44 有效时恰好提交一次，空计划不分配逐层写入事件，原有 eager 回调次数不变 |
| 是否值得保留图内事件 | 对无快照批次也测开销。固定事件仍随图执行，即使没有实际 PUT。若 C 没带来可测收益，优先部署 B，并明确只实现跨段重叠 |

### 8.5 性能验收顺序

固定模型、请求、前缀命中率、TP / CP、页长、Chunk 大小和 Store。先确认相同前缀回读的每个 Store、分片和边界状态一致。再对照普通节点 PUT 和逐层 PUT，分别跑正常写入、存储积压和有在途 GET 的混合批。当前文档没有端到端实测数据。

对同一请求按层记录 GET 就绪、缓存写入、`save_layer()` 入队、ASU 实际写入与 `finish_loads()` 的时间。分别报告首个 PUT 入队时间和实际传输重叠区间，避免把异步入队等同于硬件并行。

#### 按照时序图验收

| 对应时序 | 对照方式 | 看什么结果 |
|---|---|---|
| A　索引回传与 Block Hash | 先固定准备位置，在相同请求下对照同步 `.cpu()` 和原生 `async_d2h()`。分别标记复制提交、实际 D2H 区间、CPU 哈希起止和首层发射 | 看 CPU 哈希与 D2H 实际交集、首次发射是否提前、Worker 返回前剩余等待。另测端到端吞吐，不能仅凭提交顺序认定提速 |
| A2　Scheduler 提前准备 | **验证准备时机。** 固定异步回传方式，分别在 Worker 入口和 `run_batch()` 入口准备。开启 overlap 后对齐上一批 GPU 结束、本批索引合并与 D2H、CPU 哈希、首层发射和 Worker 退出等待时间。 | 比较两批之间的 GPU 空闲时间、TTFT 和吞吐，单独记录 `copy_stream` 被上一批结果回传占用的情况。 |
| B1　逐层提交 | 同时记录 Hook 命中数、批次 Event 数、入队数、共享地址准备次数和实际读源时刻 | 无本地任务时无空通知。正常批次共享地址只准备一次。对比首层实际读源区间与后续计算区间，排除只有 CPU 入队提前的情况 |
| B1　调度线程开销 | 统计 Hook 到入队的 CPU 耗时、`_save_lock` 获取次数和空闲后仍持有的索引及地址表 | 逐层入队时获取 `_save_lock` 的次数应为 0。封闭、后台完成和队列内部仍有锁。结合整批耗时和吞吐评估收益 |
| B2　ASU 句柄回收 | 将直接 Wait 与此前的轮询实现对比。统计等待线程 CPU 占用、PUT 实际结束至 Future 完成的间隔和峰值保护页数 | 逐层 PUT 不调用 Check。用队首慢写场景测量后续批次的回收延迟，确认其他就绪层仍可提交 |
| C　Worker 返回 | 分别延迟索引复制、延迟 PUT。独立记录 `indices_ready.synchronize()`、`sources.pin` 和下一步发射间隔的 P50 / P95 / P99 | 索引延迟可能拖慢返回。仅 PUT 变慢时，在有可调度工作且资源充足的条件下，下一步应能早于上一批最后一次 PUT 完成发射 |
| Save 批次回收 | 按第 4.4 节对照原生卸载，分别统计两轮归约的次数和输入长度，单测队首扫描耗时 | 首轮固定 3 个 INT32，第二轮仅由 `n > 0` 触发。模拟连续失败，观察源引用延迟解除的步数与峰值占用 |
| D　物理页归还 | 对照只在 free 时清理与 ACK 入队后按键清理。分池统计直接放行率、GPU 页号读回次数、释放耗时、关联表峰值及重复 PUT 字节 | 无读者且无关联时不新增 D2H。晚入树仍命中，节点重试可正确补写。比较 CPU 表维护成本与减少的同步时间 |
| F　MAMBA 原生分配 | 比较仅按节点写入和提前写 KDA。区分原生分配成功、重试成功和最终失败，覆盖 Lazy 与双槽模式 | 确认 Forward 前没有额外取槽，成功路径不读回旧槽号。分别测最终失败的频次、旧槽号读取耗时、关联批次等待时长、后续 Prefill 延迟和 KDA 传输重叠 |
| E　节点补写让出提交线程 | 在同一组延迟事件下对比原同步等待和新就绪检查。统计 B 层从就绪到实际提交的 P95 / P99、节点 ACK 延迟和提交线程 CPU 用量 | B 先就绪时能在 A 之前提交。再测无竞争的顺序执行，核对新增查询的成本。分别记录地址生成和 Store 调用时间 |

用 Nsight Systems 对齐 CPU 和 GPU 时间线。分别标记**首层写完、Store 首次实际读源、Prefill 末层完成、下一步发射、上批 PUT 全部完成**。Store 没有实际读源观测点时，只能确认提交提前，不能据此判定传输已经重叠。

#### 再按瓶颈决定是否增加机制

- 首次提交慢时，拆开页键计算、索引复制排队、后台出队和 `plan.prepared` 准备时间。只有准备工作推迟实际读源时，才测试提前准备。
- 节点确认慢时，分别看回执查表、缺项补写、重复 PUT 字节和跨 rank 归约。全命中路径不应读取 GPU 页号。只有 Save 完成时，核对卸载分支仅执行首轮计数归约。
- 结果按模型报告 Prefill tokens/s、TTFT 与 Decode 单 token 延迟的 P95 / P99、在途页峰值和测量结束时未完成的 PUT 量。持续负载下再比较排空全部写入所需的总时间，避免把后台积压当作吞吐提升。
