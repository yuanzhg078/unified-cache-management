# SGLang v1.0.0 与 UCM 逐层卸载设计 · 技术评审稿

**核心改动**　把数据写入提前到 Prefill 计算期间，把节点确认留在 SGLang 原有的卸载路径。模型每完成一层缓存写入的提交，就可以通知 UCM。等前缀树节点真正触发卸载时，UCM 复用已提交的 PUT，只补写缺项。

本文描述当前工作区的逐层卸载设计，基于 SGLang v1.0.0（`168f85b3a1`）与 UCM `opt_layerwise_put`（`c8d35e76`）。UCLinker 是下文对 SGLang 原生 External Linker 的简称。**首版逐层 PUT 只适配 ASU Store（`store_pipeline: "ASU"`）。** 运行范围为 CUDA、PP1、DCP1、分页缓存、普通及分块 Prefill，覆盖 Eager 和 Breakable CUDA Graph（BCG）。

**评审主线**　每个 rank 为一次有效 Forward 创建一个 `_SavePlan`，每个有效层提交一次通知。一个树节点可以跨越多次 Forward。[第 4.2 节的完整时序图](#42-save-回收复用原生首轮归约)用 GLM-5.3 Flash 的两批计算说明节点如何复用逐层 PUT、补写 MAMBA 并解锁。

| 评审问题 | 重点章节 |
|---|---|
| 为什么要提前写，怎么启用？ | [1. 卸载时机与配置](#1-卸载时机与配置) |
| UCLinker 和 UCM 如何分工？ | [2. 类关系与职责](#2-类关系与职责) · [3. 从 Prefill 到后台 PUT](#3-从-prefill-到后台-put) |
| 节点如何复用逐层写入？源页何时能复用？ | [4. 节点确认与批次回收](#4-节点确认与批次回收) · [7. 源页与状态槽保护](#7-源页与状态槽保护) |
| 三个模型和 CUDA Graph 如何适配？ | [5. 模型触发点](#5-模型触发点) · [6. CUDA Graph](#6-cuda-graph) |
| 改动集中在哪里，怎么验证？ | [8. 实施与验收](#8-实施与验收) |

## 1. 卸载时机与配置

按节点卸载时，UCM 要等前缀树产生可卸载节点，才拿到本次写入范围。GLM-5.3 Flash 的部分分块请求会推迟入树，即使第一批 DSA 已经算完，写入也可能等到第二批结束才启动。

**读图时分清四个时点。** `save_layer()` 返回只表示 `_LayerPut` 已入队。`submit_prepared_offload_layer()` 返回的是后台提交结果。`plan.completion.done()` 表示本 rank 已得到整批 PUT 的成败。最后，`commit_completed_offloads()` 根据跨 rank 汇总的节点结果更新树状态并解锁。批次回收和节点确认可以发生在不同调度步。

| 相对时机 | 发生频率 | 谁做什么 |
|---|---|---|
| `Scheduler.run_batch()` 入口 | 每个候选批次一次 | Wrapper 选取 Prefill 请求的新增完整页，异步回传索引（GPU 缓存池的 Slot ID），CPU 计算 Block Hash，Linker 创建 `_SavePlan` |
| 当前层 Save 前 | 每个候选层 | Hook 过滤无任务的层，确认写入及跨流依赖已提交。KDA 图回调另在通知流记录本批事件 |
| Save 调用中 | 每个有效逻辑层一次 | Linker 按需记录事件，把对 `_SavePlan` 的引用、层号和事件入队。计算线程无需逐层获取 `_save_lock` |
| 首个有效层入队后 | 每个有本地任务的 `_SavePlan` 一次 | 后台确认索引可读后计算页位置、准备 Store 分片信息，保存在 `plan.prepared` |
| 各层入队后 | 每个有效层 | 提交线程确认本层事件就绪后向 ASU 提交 PUT，随后可处理下一层。等待线程负责回收已发句柄 |
| 最外层 Worker 返回前 | 每个 `_SavePlan` 一次 | 调度线程确认索引就绪，分配器适配层登记源引用。`finish_layer_wise_saving()` 结束本批提交、登记回执并返回本地 Future。这里不等 PUT |
| MAMBA checkpoint | 仅在原生替换槽分配最终失败时 | 旧槽仍归请求持有。若 `pending_saves` 中有引用该槽的未完成批次，等待对应本地 Future 后保留原生失败结果 |
| 节点实际触发卸载时 | 每个受理的节点一次 | `UcmLayerWiseLinker.offload()` 按 Store 和块键查回执。有回执时用 `_NodeAck` 汇总依赖与补写，无回执时调用 `UcmDirectLinker.offload()` 写整个节点 |
| 批次或节点完成后 | 调度轮询时 | 首轮计数确认可出队的批次后解除源保护，节点确认后更新树并解锁。两者可能发生在不同调度步 |

例如 L0 入队后，模型可以继续执行 L0 剩余计算和 L1，后台此时才开始为本批准备地址。**相对 L0，这是 Save 后的工作。相对 L1，它可能在 L1 调用 Save 之前就已完成。** 是否实际重叠要看设备时间线。

### 1.1 当前分支已有的能力

| 位置 | 已有实现 | 本次要补齐 |
|---|---|---|
| SGLang UnifiedCacheLinker | 逐层加载、节点 `offload()`、节点结果 FIFO | 可选的逐层保存协议 |
| UnifiedCacheLinkerWrapper | 组织节点传输、加锁、跟踪待确认节点 | 按请求在 Batch 中的原始索引选取新增完整页，绑定本批上下文，保存 Future 与源引用 |
| UcmDirectLinker | 组池、分片、地址生成、节点 PUT 和 GET | 保留行为，向子类提供已有方法 |
| `UcmLayerWiseLinker` | 已继承 `UcmDirectLinker`，已有 `_SavePlan`、层任务、后台线程和回执 | 对接新增协议，按实际池映射与写入分工选层，支持一个节点依赖多个批次 |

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

沿用 `ENABLE_UCM_PATCH=1`、`--enable-unified-cache-external-linker` 和 `--unified-cache-external-linker-backend dynamic`。前者允许加载 UCM 补丁，后两项启用 SGLang 外部 Linker。**只有 YAML 中的 `use_layerwise` 决定是否逐层保存。** SGLang 的 `load_mode` 继续控制 GET。

v1.0.0 的 [`_select_linker()`](../../../ucm/integration/sglang/patch/v100/__init__.py) 同时选定模块路径和类名。关闭时不安装逐层保存协议和源槽保护。

### 1.3 同一请求逐层 GET 与 PUT

**同一轮 Prefill 可以逐层 GET 前缀，同时逐层 PUT 新增完整页。** 例如，请求 A 从 ASU 读取前缀页 0～63，只写回新增页 64～127。请求 B 无需 GET，与 A 共用一个 `_SavePlan`，各自只写新增完整页。

**图例**　【原】直接复用 SGLang，【已有】直接复用 UCM，【新】新增逻辑，【改】包装或调整原实现，【重写】子类覆盖父类方法。

```mermaid
sequenceDiagram
    participant W as UnifiedCacheLinkerWrapper
    participant L as UcmLayerWiseLinker
    participant G as _load_worker()
    participant C as LayerWiseLoadCounter
    Note over W,C: 仅请求 A 需要 GET。请求 B 无外部前缀
    W->>L: 【原】load_back(req) 内调用【已有】load(req.rid, transfers)
    W->>W: inflight_load_rids.append(req.rid)
    W->>L: 【已有】start_layer_wise_loading()
    L-)G: _load_queue.put(...) 仅含 A 的前缀页 0～63
    L-->>W: counter_index 存入 inflight_load_index
    par 请求 A 逐层 GET 前缀缓存
        G->>G: 【已有】adapter.wait() 等待本层 GET
        G->>C: 【原】complete(counter_index, layer)
    and A 和 B 共用本次 Forward
        W->>W: 【新】prepare_layerwise_save() 筛选 Prefill 请求
        Note over W,L: A 只保存页 64～127，B 保存新增完整页
        W->>L: 【新】start_layer_wise_saving() 创建一个 _SavePlan
        Note over W,C: 模型读取前缀时按层等待，逐层 PUT 见第 3.1 节
    end
    Note over W,C: Worker 返回后，原生 finish_loads() 只确认 GET
    W->>L: 【已有】finish_layer_wise_loading(index)
    L->>C: 【原】finish(index)
    L-->>W: 本 rank 的 GET 结果
```

模型按层等待 A 的前缀。Hook 调用 `save_layer()` 后，后台异步提交 PUT，详见第 3.1 节。

**GET 与 PUT 分别确认。** A 的 GET 失败不会直接判定整批 PUT 失败，但已写入 ASU 的 A 后缀可能有误，验证方法见第 8.3 节。

## 2. 类关系与职责

**启动时由 UCM 选类，SGLang 原生工厂创建实例。** `Scheduler.init_model_worker()` 的 UCM 包装逻辑在图捕获前读取 YAML，按需调用 `RuntimeContext.override()`。工厂在缓存构建阶段读取生效配置。选类只在启动时发生，类的继承关系不变。

**Wrapper 协调批次，UCM 管写入与回执，分配器适配层管理物理来源。** `UnifiedCacheLinker` 新增三个可选方法，`UcmLayerWiseLinker` 实现它们。普通 `UcmDirectLinker` 保持按节点卸载。

类图中空心三角指向父类。`+`、`#`、`-` 分别表示公开、受保护和私有成员。为便于阅读，图中仅列主要接口。

**当前分支与拟改动的对应关系**

| 当前 UCM 对象或入口 | 评审稿中的拟改动 |
|---|---|
| `begin_layerwise_save()` 返回 `save_index` | `start_layer_wise_saving()` 返回是否创建成功，子类通过 `active_plan` 持有本批 `_SavePlan` |
| `LayerwiseSaver.save_layer()` 转调 `_enqueue_save_layer()` | 模型 Hook 直接调用 `UcmLayerWiseLinker.save_layer()`，`_LayerPut.plan` 替代 `_LayerPut.save_index` |
| `finish_forward()` | `finish_layer_wise_saving()` 结束提交并返回 `plan.completion` |
| `_page_receipts` 和 `_NodeAck.receipt` | `_block_receipts` 按块键索引，`_NodeAck.dependencies` 保存去重后的多个 Future，`missing` 保存可选补写任务 |

```mermaid
classDiagram
    direction TB
    class UnifiedCacheLinker {
        <<abstract>>
        +原生 offload()
        +新增 start_layer_wise_saving(request_transfers, indices_ready)
        +新增 save_layer(layer_id, ready_event)
        +新增 finish_layer_wise_saving(success)
    }
    class UcmDirectLinker {
        +已有 load()
        +已有 offload()
    }
    class UcmLayerWiseLinker {
        +实现 start_layer_wise_saving(request_transfers, indices_ready)
        +实现 save_layer(layer_id, ready_event)
        +实现 finish_layer_wise_saving(success)
        +重写 offload()
    }
    class Scheduler {
        +包装 run_batch()
    }
    class OuterWorker["scheduler.model_worker"] {
        +包装 forward_batch_generation()
    }
    class UnifiedCacheLinkerWrapper {
        +原生 cache_linker
        +原生 pending_offloads
        +新增 pending_saves
        +原生 offload_nodes()
        +原生 commit_completed_offloads()
        -新增 _prepared_save
        +新增 prepare_layerwise_save(batch, copy_stream)
        +新增 layerwise_saving()
    }
    UnifiedCacheLinker <|-- UcmDirectLinker
    UcmDirectLinker <|-- UcmLayerWiseLinker
    Scheduler ..> UnifiedCacheLinkerWrapper : prepare_layerwise_save()
    OuterWorker ..> UnifiedCacheLinkerWrapper : layerwise_saving()
    UnifiedCacheLinkerWrapper --> UnifiedCacheLinker : cache_linker
```

### 2.1 UCLinker 新增的三个接口

方法名与原生 start_layer_wise_loading() / finish_layer_wise_loading() 对齐。保存路径的结束方法立即返回 Future，后续计算可以继续。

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
        raise NotImplementedError  # 仅在成功创建 _SavePlan 后调用
```

| 调用 | 触发位置 | 约定 |
|---|---|---|
| `start_layer_wise_saving` | Wrapper 在请求筛选后调用 | 接收按请求分组的传输和可选的 `indices_ready`。返回是否已创建 `_SavePlan`。全局无可写块时返回 `False`，本 rank 单独无任务时仍返回 `True`，保持跨 rank 批次顺序 |
| `save_layer` | 普通 Hook 或 BCG 图段回调直接调用 | 每次提交一个逻辑层。省略事件时在当前流记录，传入时沿用已记录的事件。`_SavePlan` 只在 UCM 内部可见 |
| `finish_layer_wise_saving` | 最外层 Worker 退出时，每个 `_SavePlan` 一次 | `success` 表示 Forward 是否成功。停止接收本批层任务，立即返回 `plan.completion`。本 rank 所有在途 PUT 结束后，Future 才给出本地成败 |

普通 Linker 沿用基类默认行为。`start_layer_wise_saving()` 返回 `False` 时，Wrapper 直接运行原 Forward。返回 `True` 时，最外层 Worker 在 `finally` 中调用一次 `finish_layer_wise_saving(success)`，Forward 抛错时传入 `False`。

### 2.2 谁负责确认和回收

| 对象 | 何时结束 | 谁处理 |
|---|---|---|
| UCM 的 `_SavePlan` | `finish_layer_wise_saving()` 已结束提交，且 `pending_layer_count` 归零 | `plan.completion.set_result(result)` 记录本地结果。即使 `_SavePlan` 已释放，节点仍可通过 Future 读取该结果 |
| Wrapper 的 `pending_saves` | 首轮 MIN 确认队首连续成功的批次和紧随其后的首个已完成失败批次（若有） | 调度补丁按序出队，清理失败批次的回执，解除已出队批次的读引用。其余批次留在队列 |
| UCM 的 `_block_receipts` | 单一来源的键被节点接管、最后来源归还、对应批次全局失败或重置 | 只清目标键及其反向关联。已入队的 `_NodeAck` 仍持有 Future，晚入树的其他键仍可查。回执本身不占页锁 |
| Wrapper 的 `pending_offloads` | 本轮取出的节点结果已跨 rank 汇总 | `commit_completed_offloads()` 按结果更新节点状态，无论成败都解除节点锁 |

### 2.3 Wrapper 只管理一次 Forward 和一条回收队列

| Wrapper 中的改动 | 谁使用 | 职责 |
|---|---|---|
| 新增 `prepare_layerwise_save(batch, *, copy_stream)` | `Scheduler.run_batch()` 入口 | 筛选 Prefill 请求，发起索引回传、计算块键，调用 Linker 的 `start_layer_wise_saving()` |
| 新增 `_prepared_save` | Wrapper 内部 | 仅在启动成功时暂存 `(transfers, ready)`，分别是本批逻辑传输和索引事件。Worker 入口取走并清空，`_SavePlan` 由 Linker 持有 |
| 新增 `layerwise_saving()` | 最外层 Worker | 绑定 Linker。退出前登记源引用、结束提交并把 `(completion, refs)` 加入 `pending_saves` |
| 新增 `pending_saves` | 调度补丁 | 一个 `deque`，每批只留 `(completion, refs)`。不保留整个请求、索引张量或 Store 地址表 |
| 包装 `_clear_state()` | 原生 `reset()` 和 `close()` | 后端排空后解除残留引用并清理回执。保留原生节点和预取清理 |
| 包装 `prefetch_size(pool)` | 原生三个保护量查询入口 | 返回原值加该池额外占用。只读已有计数，不在每步扫描物理页，见第 7.1 节 |

原生 `pending_offloads` 每项都需要节点 ID 和锁。批次可能未入树就完成，也可能因取消永不入树，所以保留单独的批次队列。第 4.2 节的调度补丁直接出队，Wrapper 不增加公开回收方法。页引用计数和延迟释放集合只保留在分配器适配层。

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

`EXTEND` 和 `MIXED` 都只处理 Prefill 请求。按请求在 Batch 中的原始索引读取前缀长度、增量长度和 MAMBA 快照。若 `EXTEND` 批次全部由 Decode 请求转换而来，直接执行原 Forward。

### 2.4 批次的 `_SavePlan` 与节点的 `_NodeAck`

**一个 _SavePlan 管一次 Forward 的逐层写入，一个 _NodeAck 汇总一个树节点的写入结果。** 两者通过 Future 关联。节点只需要拿到每批的 Future，不必保留整个计划。

以 GLM-5.3 Flash 为例，假设同一个节点跨两批才触发卸载。第一批写了 K2、K3 两页的 DSA 数据，第二批写了 K4。节点还需要 K4 边界的 MAMBA 快照，两批都没提前写它。下面只看负责这些写入的一个 rank。

```mermaid
flowchart LR
    A["第一批 _SavePlan<br/>DSA · K2、K3"] -->|F1| N["一个 _NodeAck"]
    B["第二批 _SavePlan<br/>DSA · K4"] -->|F2| N
    C["节点补写<br/>MAMBA · K4"] -->|补写结果| N
    N --> R["本 rank 的节点结果"]
```

#### 2.4.1 _SavePlan 记录这一批要写什么

看第一批刚创建的计划。为方便读图，只展示 L0、L1 两层。两个层任务都写 K2、K3，共用同一个计划和同一个 Future，记作 F1。

```text
① 写什么
  coverage             {(DSA, K2), (DSA, K3)}   本批覆盖的块
  transfers            [T]                      本 rank 的传输描述
  indices_ready        E                        槽号复制完成的事件

② 写到哪一步
  prepared             None                     尚未生成逐层传输映射
  remaining_layers     {0, 1}                   还缺 L0、L1 的通知
  pending_layer_count  2                        还有两层没拿到写入结果

③ 整批结果
  forward_success      None                     Forward 尚未结束
  failed               False                    还没有层写入失败
  completion           F1                       本批共用的 Future
```

当 L0、L1 都已入队，但只有 L0 写完时，**待通知集合已空，待完成层数仍为 1**。此时 Forward 可以正常返回，Linker 就能[登记回执](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L137)。节点即使现在就来查，也能找到 F1，等 L1 写完即可。

<details>
<summary>展开 _SavePlan 的完整定义和更新规则</summary>

```python
@dataclass
class _SavePlan:
    transfers: list
    remaining_layers: set[int]
    coverage: set[tuple]
    indices_ready: object
    completion: Future = field(default_factory=Future)
    prepared: dict | None = None
    forward_success: bool | None = None
    failed: bool = False
    pending_layer_count: int = field(init=False)

    def __post_init__(self):
        self.pending_layer_count = len(self.remaining_layers)
```

- [创建计划](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L104)时，coverage 记录各 rank 共同识别的块，transfers 只保留本 rank 负责的传输。T 包含池名、块键和槽号，KV 数据仍在设备上。
- 提交线程等索引事件 E 就绪后准备映射。每个层任务带有计划引用、层号和自己的数据就绪事件，后台按层号从 prepared 取出传输列表。
- 层通知到达时，从 remaining_layers 移除层号。每层收齐结果后，pending_layer_count 减一。若结束提交时仍缺通知，扣除漏层数并将 forward_success 置为 False。
- [本批结果](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L156)要等 Forward 结束且计数归零才能确定。Forward 正常返回、通知收齐且所有层都写入成功，Future 才返回 True。

</details>

#### 2.4.2 _NodeAck 记录这个节点还要等什么

**为什么 K4 的 DSA 已经写了，还要补写 MAMBA？** 本例中 SGLang 推迟了 MAMBA checkpoint。创建第二批计划时，K4 的快照还不能提前保存，所以 F2 只覆盖 K4 的 DSA 数据。

节点卸载时，[Linker 按缓存组和块键查回执](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L185)。三页 DSA 都有回执，只有 K4 的 MAMBA 快照缺回执。于是这个节点要**等两个批次，补写一份快照**。

```text
① 等哪些批次
  dependencies    (F1, F2)
                  F1 覆盖 K2、K3 的 DSA，两页只等一次
                  F2 覆盖 K4 的 DSA

② 还要补写什么
  to_submit       待提交列表，只有一项
                  把 K4 边界的 MAMBA 快照写入 ASU

③ 如何跟踪这次补写
  missing         一个 _PendingOffload 对象
                  记录快照的就绪事件、写入句柄和最终结果
```

后台等快照就绪就可以提交补写，无需等 F1、F2 完成。提交后，后台将 to_submit 置为 None，避免重复提交，随后通过 missing 检查写入结果。

如果第二批已经把这份快照纳入计划，MAMBA 和 DSA 就会共用 F2。此时仍只等 F1、F2，**无需补写**。

<details>
<summary>展开 _NodeAck 的完整定义和补写规则</summary>

```python
@dataclass(slots=True)
class _NodeAck:
    dependencies: tuple
    missing: _PendingOffload | None
    to_submit: list[tuple[list[_PoolBundle] | None, list[PoolTransfer]]] | None = None
```

- dependencies 保存 Future 引用。即使第一批的计划已释放，节点仍能读取 F1 的结果。
- to_submit 列表中的每一项都是 `(bundles, selected)`。本例中，bundles 只含 MAMBA 组，selected 是本 rank 从 K4 的快照槽读取数据所需的传输列表。
- 本 rank 无需补写时，to_submit 和 missing 都为 None。如果整个节点都查不到回执，Linker 将整节点卸载交给父类处理。

</details>

#### 2.4.3 这个节点什么时候能确认成功？

假设 F1 已成功，快照也补写成功，但 F2 仍在写。**节点还得等 F2。** 如果 F2 最终失败，节点的本地结果也失败，不会把 K4 的 DSA 数据当成缺项再写一次。

[后台线程](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L333)等依赖全部完成、补写句柄全部收齐后，按节点入队顺序交付结果。本例中只有 F1、F2 和快照补写三者都成功，本 rank 才报告成功。SGLang 汇总各 rank 的结果后再更新树状态并解锁，见[第 4.2 节](#42-save-回收复用原生首轮归约)。

## 3. 从 Prefill 到后台 PUT

### 3.1 一次 Forward 的时序

以开启 overlap 的 GLM-5.2 为例，只展开 L0。Scheduler 在 `run_batch()` 入口准备本批，最外层 Worker 在输入解析后绑定 Linker。两者在同一 CPU 线程上顺序执行。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as model_worker<br/>与 Wrapper
    participant M as 模型 Hook
    participant L as UcmLayerWiseLinker
    participant B as UCM 后台线程
    S->>W: 【改】run_batch() 入口调用【新】prepare_layerwise_save()
    W->>W: 【新】_ranges() 选完整页，按请求追加符合原生策略的快照
    W->>W: 【新】_copy_indices() 在 schedule_stream 上合并 Slot ID
    W->>W: copy_stream.wait_stream(schedule_stream)
    W->>W: 【原】async_d2h() 异步回传 Slot ID
    W->>W: 记录 indices_ready，CPU 计算 Block Hash
    W->>L: 【新】start_layer_wise_saving() 创建 _SavePlan
    L-->>W: True，本批有可写块
    W-->>S: 暂存 _prepared_save = (transfers, ready)，继续原 run_batch()
    S->>S: 【原】forward_stream.wait_stream(schedule_stream)
    S->>S: 【原】resolve_forward_inputs()
    S->>W: 【改】model_worker.forward_batch_generation()
    W->>W: 【新】layerwise_saving() 取走准备数据并绑定 Linker
    W->>M: 执行原 Forward，到达 L0 写入点
    M->>L: 【新】save_layer(0)
    L-)B: _offload_queue.put(work)
    L-->>M: L0 已入队
    par 后续计算
        M->>M: 继续 L0 剩余计算与后续层
    and 后台处理 L0
        B->>B: 【改】_try_submit_layer(work) 就绪后提交 PUT
    end
    Note over M,B: 后续有效层同样调用 save_layer(layer_id)
    M-->>W: 原 Forward 返回
    W->>W: indices_ready.synchronize() 确认 Slot ID 可读
    W->>W: 【新】sources.pin(transfers) 保护源页
    W->>L: 【新】finish_layer_wise_saving(success)
    L-->>W: plan.completion，可能尚未完成
    W->>W: 【新】sources.link_sources(blocks, completion) 关联回执
    W->>W: pending_saves.append((completion, refs))
    W-->>S: Worker 返回，不等待 PUT
    Note over S,B: 后台收齐已发任务，调度线程按第 4.2 节回收
```

`model_worker.forward_batch_generation()` 内由 `wrapper.layerwise_saving()` 绑定当前 Linker。下文按同一批次的三个执行阶段展开。图中的开口箭头表示异步入队，`par` 表示可重叠执行，`alt` 表示分支，`opt` 表示满足条件才执行。

| 信号 | 谁产生 | 谁使用 | 就绪说明 |
|---|---|---|---|
| `plan.indices_ready` | GPU 复制流，每批至多一个 | 后台准备地址、Wrapper 登记源保护 | CPU 可以读取索引，KV 仍在显存中 |
| `work.ready_event`（`_LayerPut`） | 已汇合本层写入的 GPU 流 | UCM 提交线程 | 本层的 KV、Indexer 或状态可以读取 |
| `plan.completion` | `finish_layer_wise_saving()` 已结束本批提交且 `pending_layer_count` 归零时，由 UCM 设置结果 | 调度轮询、`_NodeAck`、MAMBA 替换槽分配失败时的旧槽检查 | 本地批次成败已确定。成功和失败都经过第 4.2 节的跨 rank 确认 |

#### 阶段一　Scheduler 在输入解析前准备 `_SavePlan`

**为什么要回传索引？** CPU 需要用同一份 Slot ID 计算 PUT 源地址和保护源页。每批异步回传一次，各层共用。KV 数据留在 GPU 上。

以普通 KV 池为例，每页 4 个 token，Slot ID `[40, 41, 42, 43]` 对应物理页 `40 ÷ 4 = 10`。

- **计算 PUT 源地址。** UCM 后台线程根据物理页 10 在各层缓存池中的位置，算出 ASU 读取每层 KV 的 GPU 地址。
- **保护源页。** 调度线程在 Worker 返回前登记对物理页 10 的引用，防止 PUT 读完前该页被释放或复用。

**为什么可以同时计算 Block Hash？** Slot ID 决定从哪里读，Block Hash 决定写到哪个键。CPU 已有计算哈希所需的 token 和前缀哈希，无需等待索引回传。

1. `_ranges()` 按 Prefill 请求在 Batch 中的位置选取新增完整页。MAMBA 仅读取原生跟踪的槽号，申请替换槽的时机由 checkpoint 决定，详见第 7.2 节。
2. 在 `schedule_stream` 上合并 Slot ID。让 `copy_stream` 等待合并完成，在复制流上调用 `async_d2h()` 并记录 `indices_ready`。CPU 随即计算 `PoolTransfer.keys`。
3. `start_layer_wise_saving()` 按 Direct 的分片规则选出本 rank 的任务，并按完整的 Store 组记录全局覆盖。全局无可写块就跳过准备结果的交接。仅本 rank 无任务时仍保留同序批次。
4. SGLang 按原流程解析输入。最外层 Worker 取走 `_prepared_save`，绑定 `_active_linker` 后执行 Forward。

**对 overlap 的影响。** 索引合并有机会与上一批 GPU 计算重叠。本批 Forward 仍依赖调度流上的合并操作，无需等索引回传完成。CPU 哈希仍占用调度线程，上一批结果也可能占用 `copy_stream`，实际收益见第 8.5 节的验证方法。

#### 阶段二　Forward 期间，逐层调用 `save_layer()`，后台异步提交 PUT

普通 DSA 路径在 `KVLayer.store_mla()` 的原方法返回后触发 Hook。`work` 表示拟调整的 `_LayerPut` 实例，`plan = work.plan`。`plan.indices_ready` 确认 CPU 索引可读，`work.ready_event` 确认后台可读本层 GPU 缓存。两个事件都不表示 PUT 完成。

```mermaid
sequenceDiagram
    participant M as DSA 模型路径
    participant L as UcmLayerWiseLinker
    participant B as _offload_worker()
    participant D as UcmDirectStoreAdapter
    participant T as _put_wait_worker()
    M->>M: 【改】`KVLayer.store_mla()` 原方法返回
    opt 本层在 plan.remaining_layers 中
        M->>L: 【新】save_layer(layer_id)
        L->>L: ready_event.record() 记录 GPU 写入依赖
        L-)B: _offload_queue.put(work)
        L-->>M: 层任务已入队，模型继续计算
        B->>B: 【改】_try_submit_layer(work)
        opt 首次准备地址且 plan.indices_ready 已就绪
            Note over B,D: 用 Slot ID 计算各层的 GPU 源地址
            B->>B: 【已有】_page_transfers()
            B->>D: 【已有】prepare_offload(transfers)
            D-->>B: 返回值保存到 plan.prepared
        end
        alt 索引回传或本层缓存写入尚未完成
            B->>B: layers.append(work)，稍后重试
        else 可以提交
            B->>D: 【已有】submit_prepared_offload_layer(plan.prepared, work.layer_id)
            D-->>B: tasks, error
            opt 有已发出的任务
                B-)T: put_wait_queue.put((work, tasks, error is None))
                T->>D: 【已有】直接调用 wait(tasks)，每个句柄等待一次
                D-->>T: 收齐本层结果后返回或抛出首个错误
                T->>L: 【改】_finish_save_layer(work.plan, success)
            end
        end
    end
```

若事件尚未就绪，`_try_submit_layer()` 返回 `False`，`_offload_worker()` 将 `work` 放回 `layers`，继续处理其他层。若提交失败且没有已发任务，直接调用 `_finish_save_layer(work.plan, False)`。若部分任务已发出，先收齐结果，再把本层记为失败。

#### 阶段三　Worker 返回前，确认索引回传完成、保护源页并结束本批提交

**Worker 返回时，源页必须已受保护，PUT 可以还在执行。** 下图假设本批最后一层的 PUT 晚于 Worker 返回。Scheduler、Worker 和 Wrapper 在同一条 CPU 线程上依次执行。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as 最外层 Worker
    participant R as Wrapper
    participant L as Linker
    participant P as SourcePages
    Note over W,R: 模型 Forward 返回
    opt 已生成 Draft 数据且仍有打包层待提交
        W->>L: save_layer(layer_id) 补发打包层
    end
    W->>R: 退出 layerwise_saving()
    R->>R: 解除 Hook 绑定
    opt 发起过索引回传
        R->>R: indices_ready.synchronize()<br/>只等 Slot ID 可读
    end
    R->>P: pin(transfers) 保护物理页和槽
    P-->>R: refs 和 blocks
    R->>L: finish_layer_wise_saving(success)
    L->>L: 清空 active_plan<br/>Forward 成功时登记回执
    L-->>R: 返回本批 Future，仍在写入
    R->>P: link_sources(blocks, completion)
    R->>R: 将 (completion, refs)<br/>加入 pending_saves
    R-->>W: 收尾完成
    W-->>S: 返回，继续调度
    Note over S,P: 以下发生在 Worker 返回之后
    L->>L: 后台收齐本批结果，完成 Future
    S->>S: check_hicache_events()<br/>跨 rank 确认可回收批次
    opt 本批可以出队
        S->>P: release(refs) 解除本批读保护
    end
```

- `refs` 记录本批读过哪些物理页和槽，供 `release()` 逐个减引用。`blocks` 记录每个块键来自哪些物理页和槽，供 `link_sources()` 关联回执。
- 如果后台先收齐了结果，`finish_layer_wise_saving()` 会直接完成 Future。清空 `active_plan` 只结束本批入队，已入队的任务仍持有 `work.plan`。

详见[图 C1、C2](sglang_ucm_layerwise_put.md#c-worker-返回与源页回收)、[第 4.2 节的批次回收](#42-save-回收复用原生首轮归约)和[第 7.2 节的 MAMBA 旧槽保护](#72-mamba-复用-ping-pong-和-donate_tracking_slot)。

### 3.2 Wrapper 如何构造传输

**请求从 6 个 token 扩展到 14 个，哪些页要写？** 沿用阶段一的页长 4。第 1 页已缓存，Wrapper 在 Forward 前用 [`_ranges()`](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L29) 选出本批首次填满的页。

| 请求中的页 | 第 1 页 | 第 2 页 | 第 3 页 | 第 4 页 |
|---|---|---|---|---|
| token 位置（从 1 开始） | 1～4 | 5～8 | 9～12 | 13～16 |
| 本批开始前 | 已满 | 已有 2 个 | 空 | 空 |
| 本批新增 | 0 个 | 2 个 | 4 个 | 2 个 |
| 本批提前写入 | 跳过 | **整页，键 K2** | **整页，键 K3** | 未满，跳过 |

第 2 页只新增了两个 token，保存时仍要取第 5～8 个 token 的全部槽号。

**Wrapper 按请求、按池生成 `PoolTransfer`。** 用上面的请求分别看三种池。

| 池 | 从哪里读（`device_indices`） | 写到哪个键（`keys`） |
|---|---|---|
| FULL / KV | 第 2、3 页对应物理页 10、23，取槽号 `[40…43, 92…95]` | `[K2, K3]` |
| SWA | 若窗口只保留第 3 个完整页，取它在 SWA 池中的槽号，例如 `[172…175]` | `[K3]` |
| MAMBA | 若允许提前写第 8 个 token 处的快照，只取跟踪槽 `S7` | `[K2]`，由快照边界决定 |

[`_hash_pages()`](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L101) 用前 8 个 token 的前缀哈希作为 `K2`，前 12 个的作为 `K3`。有已确认的 `K1` 就从它续算，否则从请求起点算。

**如果 SGLang 推迟 MAMBA checkpoint 呢？** 本批先写 KV。假设后来卸载的节点结束在第 8 个 token，需要该快照，UCM 才查 [`(MAMBA, K2)` 的回执](#41-按-block-key-匹配回执)。

| MAMBA 回执 | UCM 如何处理快照（假设节点的 KV 已有回执） |
|---|---|
| 有 | 复用它的 Future。即使 PUT 还在执行，也不重复写 |
| 无 | 把快照加入 `to_submit`，用 `missing` 跟踪本地补写结果 |

### 3.3 索引回传与线程分工

**槽号只回传一次，两个线程共用。** [`_copy_indices()`](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L122) 把槽号复制到 CPU，KV 数据留在显存。Wrapper 和后台读取槽号前都要确认同一个事件 `indices_ready`。

```mermaid
sequenceDiagram
    participant W as 调度线程
    participant E as 索引复制事件<br/>indices_ready
    participant B as UCM 提交线程
    W-)E: 发起异步回传，在复制流上记录事件
    W->>W: 计算 K2、K3，创建计划
    W-)B: Forward 中调用 save_layer() 入队
    par 首次准备本批 PUT 地址
        B->>E: query() 非阻塞查询
        E-->>B: 返回是否就绪
        B->>B: 未就绪就暂存任务，稍后重试
        B->>B: 就绪后用槽号算地址<br/>再检查本层 GPU 写入事件
    and Worker 返回前登记保护
        W->>E: synchronize() 等槽号可读
        E-->>W: 已就绪则立即返回
        W->>W: pin() 保护物理页 10 和 23
    end
```

| 谁先执行 | 为什么 Worker 还要确认索引？ |
|---|---|
| 后台已提交第一层 PUT | 索引已经可读，`synchronize()` 立即返回，无需再次复制 |
| Worker 先走到返回点 | 后台可能还没取到任务。Wrapper 要先读出页首槽号 40 和 92，除以页长 4，才能保护物理页 10 和 23 |

**为什么不能留给后台做 `pin()`？** 普通 DirectLinker 卸载前已有树节点锁。逐层 PUT 时节点可能尚未创建。若 Worker 直接返回，Scheduler 可能先释放页 10，后台再读时它已被其他请求复用。

- **索引存在哪？** 逐层传输的 `device_indices` 记录设备槽号，回传后张量在 CPU，展开后的 `host_indices` 共享同一视图。若槽号原本全在 CPU，跳过回传和同步。
- **谁负责写？** ASU 复制池由当前 TP 缓存组的 rank 0 写，非复制池由各 rank 写自己的分片。DSA 层分片只写本地负责的层。没有本地 PUT 的 rank 也按相同批次顺序登记和解除源保护。

### 3.4 UcmLayerWiseLinker 如何实现

| 子类方法 | 具体改动 | 直接复用 |
|---|---|---|
| `start_layer_wise_saving` | 改造 begin_layerwise_save，接收带 CPU 索引视图的请求传输和 `indices_ready`。逐请求展开、沿用 Direct 的写入 rank。仅在事件就绪后合并同池同策略的数据 | `_expand`、`_partition_offload`、`_SavePlan` |
| `save_layer` | 将 `_enqueue_save_layer` 的事件和入队逻辑移到协议实现。取一次 `active_plan`，记录或转交事件，任务持有对 `_SavePlan` 的引用 | `_LayerPut`、`_offload_queue` |
| `_try_submit_layer` | 首个本地层任务出队后，沿用 `plan.prepared is None` 分支。只提交本批本 rank 负责的层 | `_page_transfers(plan.transfers, for_io=True, lazy_addresses=True)`、`prepare_offload`、`submit_prepared_offload_layer` |
| `finish_layer_wise_saving()` | 由原 `finish_forward()` 改造。设置 `plan.forward_success`，用 `remaining_layers` 识别漏层。返回 `plan.completion`，未结束的 PUT 由后台继续处理 | `pending_layer_count`、`forward_success`、`failed`、`completion` |
| `offload()` | 按 `(store_group, page_key)` 查逐层 PUT 回执。无回执时调用父类，否则将批次依赖和补写合并为一个节点结果 | `_NodeAck`、`_PendingOffload`、原有 FIFO |
| `_save_result` / `_finish_save_layer` | `finish_layer_wise_saving()` 和最后一层完成均可触发结算。锁内确认 `forward_success` 已赋值且计数归零，锁外完成 Future。保留回执中的 Future 引用 | 已有完成判定和等待线程 |

旧版 `offload()` 按物理页号查 `_page_receipts`，只覆盖部分页或匹配到多个 Future 时会拒绝该节点。新版按块键查回执，允许一个节点同时依赖多个批次并补写缺项，见[第 4 节](#4-节点确认与批次回收)。

**已知缺项与执行失败分开处理。** 创建 `_SavePlan` 时明确无法提前写的块不进入 `coverage`，留给节点补写。已列入 `_SavePlan` 却漏掉的层属于本地失败，结束提交后由后台收齐已发任务的结果。其他 rank 仍按同一逻辑范围匹配回执，跨 rank 确认失败后统一失效。不能只在漏层的 rank 上临时补写，也不在本批自动重试。

### 3.5 ASU PUT 的完成与超时

**逐层 PUT 只用 Wait。** [等待线程](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L366) 按 `put_wait_queue` 的入队顺序直接调用 `adapter.wait(tasks)`，不轮询 `check()`。队首慢写会推迟后续层的结果回收，提交线程仍可继续提交其他就绪层。普通节点卸载和缺失块补写保留 `check()` 后再 `wait()` 的流程。

每个已发句柄只等待一次。根据 [KV Client 的缓冲区复用约定](../../../kv_semantics/docs/zh/guide/kv-client-user-guide.md#L252)，`Wait()` 超时返回后该任务不再访问源页。Linker 将超时计为 PUT 失败。Adapter 仍会等完本层其余句柄，等待线程继续处理后续层。调度线程按第 4.2 节确认批次结果、清理失败回执并解除读保护。

## 4. 节点确认与批次回收

### 4.1 按 Block Key 匹配回执

**为什么 16 页 DSA 都不重写，却要补写一个 MAMBA 快照？** 假设 GLM-5.3 Flash 用两批 Prefill 处理 4096 个 token，每批 2048 个，每页 256 个。这个 Level 2 请求走普通混部，无 SWA、无状态分支点，也没有前缀命中。

SGLang [推迟了 MAMBA checkpoint](#43-mamba-延迟入树与多-future)。准备两批 `_SavePlan` 时都没有可提前发布的快照，所以两批只写 DSA。[完整时序图见第 4.2 节](#42-save-回收复用原生首轮归约)。

#### 每层的结果如何变成两个 Future

**同一批所有层共用一个 Future。** 等待线程用 [`adapter.wait(tasks)`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L366) 收齐一层的句柄，再调用 [`_finish_save_layer()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L161) 记录该层成败，待完成层数减一。本批已结束入队且计数归零时，Linker 才设置 `plan.completion` 的结果。任一层失败、漏层或 Forward 失败，整批都失败。

| 批次 | 本批处理的 token | Forward 成功返回时登记的回执 | 节点开始卸载时的状态 |
|---|---|---|---|
| 第 1 批 | 1～2048 | DSA 的 K1～K8 都指向 F1 | F1 已成功 |
| 第 2 批 | 2049～4096 | DSA 的 K9～K16 都指向 F2 | F2 还有一层没写完 |

[`finish_layer_wise_saving()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L138) 在 Forward 成功时就为 `plan.coverage` 中的每个块登记回执。**回执指向负责写入的 Future，所以可以先查到 F2，稍后才知道它的成败。**

#### 节点 N 入树时，哪一项需要补写

请求结束时，假设 SGLang 选中 4096 处的有效快照，整段前缀形成一个节点 N。Wrapper 给 N 加锁，把节点实际需要的传输交给 [`Linker.offload()`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L185)。**这时才逐项查缺，F2 还没写完也能查。**

每次查的是 `(bundle.name, page_key)`。这里用 DSA、MAMBA 简写两个 Store 组，页键取自 `PoolTransfer.keys`。例如 K16 是前 4096 个 token 的前缀哈希。

| N 要保存什么 | 查 `_block_receipts` 得到什么 | `offload()` 怎么做 |
|---|---|---|
| DSA 的 K1～K8 | 8 个键都查到 F1 | 只保留一次 F1 |
| DSA 的 K9～K16 | 8 个键都查到 F2 | 只保留一次 F2，仍在写也不重发 |
| 4096 处的 MAMBA 状态 | `(MAMBA, K16)` 查不到回执 | 选出这个快照，交给负责写入的 rank 补写 |

**同一个 K16，DSA 有回执，MAMBA 没有。** [查缺](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L201)只看 `future is None`。等到后台[汇总节点结果](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L349)，才用 `future.done()` 判断能否取结果，用 `future.result()` 判断成功与否。

#### 这一刻的 `_NodeAck` 里有什么

这里有两个同名的 `missing`。`offload()` 里的局部列表记录**哪些块缺回执**。`_NodeAck.missing` 是**本 rank 的补写进度**。Linker 按 Direct 的分片规则选出本地任务，再[构造 `_NodeAck` 并入队](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L228)。图中这个 rank 负责补写 MAMBA。

```mermaid
flowchart LR
    A["DSA · K1～K8<br/>已完成"] --> F1["F1"]
    B["DSA · K9～K16<br/>仍在写入"] --> F2["F2"]
    C["MAMBA · K16<br/>没有回执"] --> J["本 rank 补写快照"]
    subgraph N["_NodeAck · 节点 N"]
        D["dependencies = (F1, F2)<br/>复用已有 PUT"]
        T["to_submit<br/>Store 分组和快照传输参数"]
        M["missing<br/>_PendingOffload<br/>跟踪本次补写的进度"]
    end
    F1 --> D
    F2 --> D
    J --> T
    J --> M
```

| 字段 | 刚入队 | 补写提交后 |
|---|---|---|
| `dependencies` | `(F1, F2)` | 继续持有这两个 Future，直到输出节点结果 |
| `to_submit` | 只放 MAMBA K16 的提交参数 | 提交尝试结束后清为 `None`，避免重复提交 |
| `missing` | 一个 `_PendingOffload`，含就绪事件，`tasks=[]`、`result=None` | `tasks` 保存已发句柄，收齐后清空，`result` 记录补写成败 |

**节点 ID 和锁由 SGLang 的 `pending_offloads` 保存。** UCM 按受理顺序为每个节点返回一个布尔值，Wrapper 按相同顺序取出节点和锁。

#### 换一个节点时如何判断

- **全部有回执**，只保留去重后的依赖，`to_submit` 和 `missing` 都是 `None`。部分缺失但本 rank 无需补写时，这两个字段也为空。
- **完全没有回执**，调用 `super().offload()` 走整节点卸载。若返回 `False`，Wrapper 当场解锁。
- **节点范围发生变化**，FULL 取节点全部页键，SWA 只取仍驻留的窗口尾页，MAMBA 只取 `node.hash_value[-1]`。早一个边界的快照不能替代 K16。

各 rank 先按全局 Store 布局检查组内所需的池是否齐全，再按同一份 `coverage` 登记回执。匹配只用 CPU 上的块键，物理页号用于保护源页。远端块 ID 和分片规则保持不变。

### 4.2 Save 回收复用原生首轮归约

#### Level 2 从逐层 PUT 到节点解锁的完整时序

沿用节点 N。第 1 批先回收，第 2 批还有一层在写。本 rank 负责补写 MAMBA，所有写入最终成功。

图中左两列在调度线程上执行，右两列是独立的后台线程。中间的 Linker 是它们共用的对象。首轮 MIN 的三个数字依次表示**可取的节点数、连续完成的批次数、连续成功的批次数**。

```mermaid
%%{init: {"sequence": {"actorMargin": 28, "messageMargin": 18, "width": 135, "mirrorActors": true}}}%%
sequenceDiagram
    participant S as Scheduler<br/>与前缀树
    participant W as SGLang<br/>Wrapper
    participant L as UCM Linker
    participant B as 卸载线程<br/>_offload_worker
    participant T as 逐层 PUT<br/>等待线程

    Note over S,T: ① 两个 Chunk 只提前写 DSA，每批共用一个 Future
    W->>L: finish_layer_wise_saving(True)
    L-->>W: K1～K8 登记 F1，返回 F1
    loop 第 1 批每个已提交的层
        T->>T: adapter.wait(tasks)
        T->>L: _finish_save_layer(plan1, ok)
        L->>L: 记录本层成败<br/>待完成层数减一
    end
    L->>L: 入队已结束，计数归零<br/>F1.set_result(True)
    S->>S: 2048 处推迟入树<br/>轮询 MIN 得到 [0, 1, 1]
    S->>L: sources.release(refs1)，保留未移交的回执
    W->>L: 第 2 批结束入队
    L-->>W: K9～K16 登记 F2，返回 F2
    Note over L,T: F2 还差最后一层的结果

    Note over S,T: ② 请求结束，4096 处生成节点 N，SGLang 先加锁
    S->>W: offload_nodes() 处理 N
    W->>S: inc_lock_ref(N)
    W->>L: offload() 传入 DSA K1～K16<br/>和 MAMBA K16
    L->>L: 按 Store 组和页键查回执<br/>DSA 去重得到 F1、F2<br/>MAMBA K16 返回 None，需补写
    L->>L: 构造 _NodeAck<br/>dependencies = (F1, F2)<br/>to_submit 放快照参数<br/>missing 跟踪补写
    L-)B: _offload_queue.put(ack)
    L-->>W: True，已受理
    W->>W: 标记 pending<br/>pending_offloads 记录 N 和锁

    Note over S,T: ③ 两条路径独立推进，补写无需等 F2
    par MAMBA 节点补写
        B->>B: 就绪事件 query() 通过<br/>提交 MAMBA K16<br/>句柄存入 missing.tasks，清空 to_submit
        B->>B: check() 就绪后 wait() 收齐句柄<br/>missing.result = True
    and 最后一层 DSA
        T->>T: adapter.wait(tasks) 返回
        T->>L: _finish_save_layer(plan2, True)
        L->>L: F2.set_result(True)
    end

    Note over S,T: ④ 节点 N 位于队首，三项结果齐全后输出一个本地结果
    B->>B: 补写句柄收齐，两个 Future 都已完成<br/>F1.result()、F2.result()、missing.result 均为 True
    B->>L: _offload_results.put(True)

    Note over S,T: ⑤ Scheduler 轮询，跨 rank 确认后更新树并解锁
    S->>S: check_hicache_events()<br/>首轮 MIN 得到 [1, 1, 1]
    S->>W: take_completed_offloads(1)
    W->>L: pop_completed_offload()
    L-->>W: 本地节点结果 True
    W-->>S: [True]
    S->>S: 第二轮 MIN 汇总节点成败
    S->>W: commit_completed_offloads([True])
    W->>S: finish_external_linker_offload(...)<br/>全局成功，标记 N 已存
    W->>S: dec_lock_ref(...) 解除 N 的锁
    S->>L: sources.release(refs2) 解除第 2 批读保护
    S->>W: check_prefetch_events()
```

**补写成功就能解锁吗？** 还不能。卸载线程用 [`_poll_node_offload()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1324) 回收补写句柄。等到[队首节点的补写和全部依赖都结束](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L349)，它才能输出本地结果。

| 时刻 | F1 | F2 | `missing` | 对节点 N 的处理 |
|---|---|---|---|---|
| 刚受理 | 成功 | 未完成 | 待提交 | 持锁，等待事件就绪 |
| 假设补写先结束 | 成功 | 未完成 | 成功 | 继续持锁，等 F2 |
| 三项都结束 | 成功 | 成功 | 成功 | 本 rank 输出 `True`，仍持锁 |
| 跨 rank 确认成功 | 成功 | 成功 | 成功 | Wrapper 标记 N 已存，随后解锁 |

若 F2 或补写失败，后台仍须收齐已发任务，给 N 返回 `False`。**任一 rank 失败，Wrapper 都会跳过已存标记，仍然调用 `dec_lock_ref()` 解锁。** 仅补写失败时，F1、F2 的成功结果不变。

#### 读懂图中的两次调度轮询

Scheduler 仍在原生轮询点调用 `check_hicache_events()`。UCM [只给启用逐层 PUT 的实例打补丁](../../../ucm/integration/sglang/patch/v100/unified_cache_linker_patch.py#L191)，把首轮 MIN 的输入从 `[n]` 扩成 `[n, k, s]`。各 rank 从相同队首计数，逐项取最小值。**首轮决定可以取多少项。只有 `n > 0` 才做第二轮 MIN，逐个确认节点成败。**

| 轮询时机 | `n` 可取节点数 | `k` 连续完成批次数 | `s` 连续成功批次数 | 这次轮询做什么 |
|---|---:|---:|---:|---|
| 第 1 批完成，N 尚未出现 | 0 | 1 | 1 | 跳过第二轮。解除第 1 批读保护，保留 K1～K8 的回执 |
| N 和第 2 批都完成 | 1 | 1 | 1 | 第二轮确认 N，更新树并解锁。随后解除第 2 批读保护 |

**两个队列分别出队。** `pending_offloads` 按节点释放锁，`pending_saves` 按批次解除源页保护。如果第 2 批先于补写回收，后续确认 N 时可以是 `[1, 0, 0]`。`_NodeAck` 已持有 F2，仍能读到结果。

#### 如果有一个 rank 的逐层 PUT 失败

另取三个连续批次，假设都已完成，本轮没有节点结果。

| 队列顺序 | 第 1 批 | 第 2 批 | 第 3 批 | 本地 `[n, k, s]` |
|---|---|---|---|---|
| Rank 0 | 成功 | 成功 | 成功 | `[0, 3, 3]` |
| Rank 1 | 成功 | 失败 | 成功 | `[0, 3, 1]` |

MIN 得到 `[0, 3, 1]`。第 1 批成功，第 2 批是首个失败批次。各 rank 清理仍指向第 2 批的回执，解除前两批的读保护。第 3 批的成败无法从本轮计数单独推断，留到下轮，届时得到 `[0, 1, 1]`。

一般地，`s = k` 时回收前 `k` 批，`s < k` 时只回收到第 `s + 1` 批。两次轮询都因 `n = 0` 跳过节点结果归约。

### 4.3 MAMBA 延迟入树与多 Future

**SGLang 按实际入树的范围卸载节点，UCM 按 Forward 批次提前写入。** 普通分块 Prefill 会尝试在每个 Chunk 后做 checkpoint。是否真的插入节点取决于组件允许发布的长度。GLM-5.3 Flash 的 FULL + MAMBA 路径能说明为什么需要多个 Future。

#### 原生路径如何决定入树时间

1. 混部路径由 `Scheduler.stash_chunked_request()` 调用 `checkpoint_kv_cache()`，再由 `tree_cache.checkpoint(req, up_to=req.extend_end)` 尝试入树。即使没有入树，下一个 Chunk 仍从 `extend_end` 继续。
2. 默认级别 2 下，无 SWA、未结束、没有命中状态分支点的混部请求会被 `_defers_checkpoint()` 推迟。`prepare_for_caching_req()` 返回 0。统一树取各组件有效长度的最小值，因此这一段 FULL KV 也暂不入树。
3. 请求结束时再次 checkpoint。若有可用状态，按实际有效快照边界截取前缀。树在已有路径后为剩余后缀创建叶节点。无中间分支时，该叶节点就可能包含多个批次的完整页。

| 场景 | 对本方案的影响 |
|---|---|
| GLM-5.2，FULL / DSA | 正常逐 Chunk 入树时，新增后缀通常只引用一个批次。仅凭请求被切成多段，不能断定单个节点需要多个 Future |
| GLM-5.3 Flash，FULL + MAMBA，级别 2 | 普通混部、无分支且无 SWA 时，请求运行中的各个 Chunk 都可先写 DSA。最后一个 Prefill Chunk 也不自动发布 MAMBA。节点实际入树后，再按缺项补写状态 |
| 级别 2 的例外 | 命中状态分支点或 PD Prefill 已完成整个提示词时允许发布。带 SWA 的混合树也不走这条延迟判断 |
| 级别 3 | 中间和最后一个 Prefill Chunk 都可尝试提前 PUT 该边界的 MAMBA。需有有效跟踪快照且边界落在新增完整页内。替换槽由 SGLang 在 checkpoint 时申请 |
| DeepSeek V4.1 Flash，窗口池 | SWA 分支边界可能缩短有效长度。用节点返回的各池键确定覆盖，不套用 MAMBA 的延迟条件 |

#### 两批 DSA，一次节点确认

取混部、级别 2、无分支、两批各 2048 个 token、页长 256 的例子。假设无前缀命中，结束时可用快照恰好在 4096，节点不含额外 Decode 页。`K1…K16` 表示 16 个前缀页键，`F1`、`F2` 表示同一 rank 上两个批次各自的 Future。这里选取一个 DSA Store 组简写，其他组按相同规则匹配。

这里的 `F1` 和 `F2` 是两个 `_SavePlan.completion` 的图示简称。两个批次分别通过模型 Hook 提交各层数据，以下只画 checkpoint 和节点卸载。`_NodeAck` 是待确认的节点任务，入队时尚未确认写入成功。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant T as UnifiedRadixCache
    participant W as UnifiedCacheLinkerWrapper
    participant L as UcmLayerWiseLinker
    participant B as _offload_worker()
    Note over T,L: 第一批 DSA 页 K1～K8 对应 F1
    S->>T: 【原】checkpoint_kv_cache() 调用 checkpoint()
    T->>T: 【原】MambaComponent.prepare_for_caching_req() 返回 0
    Note over T,L: 2048 处未入树。即使 F1 先成功，未移交的回执仍可复用
    Note over T,L: 第二批 DSA 页 K9～K16 对应 F2
    S->>T: 【原】release_kv_cache(..., checkpoint=True) 触发 checkpoint()
    T->>W: 【原】offload_nodes(node_ids) 处理 4096 处的节点
    W->>W: 【原】_offload_node() 先加锁
    W->>L: 【重写】offload(transfers, session_id=...)
    L->>L: 查询 _block_receipts，得到 F1、F2 和缺项
    L-)B: _NodeAck 入队，missing 只补写 K16 的 MAMBA 状态
    L-->>W: True，已受理
    W->>W: 标记 pending，记录到 pending_offloads
    Note over L,B: F1、F2 和补写全部结束后，才能输出本地节点结果
    B->>B: _offload_results.put(...) 按 FIFO 输出一项
    S->>T: 【改】check_hicache_events()
    T->>T: 【原】_all_reduce_attn_groups() 首轮对齐数量
    opt 本轮可取节点结果
        T->>W: 【原】take_completed_offloads(n)
        W->>L: 【已有】pop_completed_offload() 依次取结果
        T->>T: 【原】_all_reduce_attn_groups() 汇总节点成败
        T->>W: 【原】commit_completed_offloads(successes)
        W->>W: 成功才标记已存，成功或失败都解锁
    end
```

如果最新快照早于 4096，只匹配实际入树的页。若还包含未提前写的 Decode 页，这些页也进入缺项列表。**批次完成可以先解除源保护，但不能随 `pending_saves` 出队删除尚未移交的成功回执。** 否则晚到的节点会重复写第一批。

#### 回执何时清理

**节点拿到依赖、后台读完源页、树确认成功是三个时点。** 原生树只为未存储且没有 pending 标记的节点发起卸载。原生 Wrapper 在 `offload()` 返回成功后标 pending。这里利用调度线程串行执行的顺序，在 `_NodeAck` 入队成功后、返回 Wrapper 之前清理已经交接的单来源键，无需给节点提交方法再打 Patch。

| 时点 | Block Key 关联 | 源页或槽 |
|---|---|---|
| Forward 成功，节点尚未出现 | 每个键保存 `(completion, origins)`。反向表 `_receipts_by_source[source]` 只记关联的键 | `_pinned_pages` 按批次登记读者 |
| 节点先接管 | `_NodeAck.dependencies` 持有去重后的 Future。清理本次匹配到的单来源键，同一 Future 下其他键照常保留 | 不减引用。此时发生 free 仍须延迟 |
| PUT 先完成 | 未移交的成功键继续等待晚到节点。全局失败移除仍指向该 Future 的回执 | 通过第 4.2 节的归约后解除本批保护 |
| 同键多个来源 | 按键匹配不读取 GPU 页号，不能区分物理来源。保留关联到来源逐一归还，最后一个归还时清键 | 各物理来源独立计数 |
| 同键被另一批覆盖 | 移除旧反向关联再登记新 Future。已入队的 `_NodeAck` 继续持有旧 Future | 新旧批次独立释放 |
| 补写失败 | 原生节点不标记已存。下次按剩余键重新匹配，已消费的键可能需要重写 | 不能提前解锁或批量失效其他成功键 |

### 4.4 通信轮次与失败时的回收延迟

按同一调度步、相同节点完成数比较。下表只统计卸载分支调用 `_all_reduce_attn_groups()` 的次数。一次调用可能依次经过 CP 和 TP 组。GET 和 `check_prefetch_events()` 沿用各自的原生通信。

| 本轮已完成的任务 | 原生节点卸载 | 开启逐层 PUT | 第二轮内容 |
|---|---:|---:|---|
| 无 | 1 | 1 | 跳过 |
| 只有 Save，含失败 | 1 | 1 | 跳过 |
| 只有节点 | 2 | 2 | `n` 个节点结果 |
| 节点和 Save 都有 | 2 | 2 | `n` 个节点结果 |

首轮输入从 1 个 INT32 增至 3 个，每个 rank 的输入张量增加 **8 B**，长度与积压批次数无关。沿用当前分支合并计数的做法，GET 仍由 v1.0.0 的 `finish_loads()` 处理。

正常情况下，一次轮询能回收队首所有连续完成的 `_SavePlan` 所对应的源引用。若有失败，本轮最多识别一个失败批次，后续批次保留到下一次原生轮询。调度线程不追加通信，也不在这里等待 I/O。

## 5. 模型触发点

只在绑定了主模型 Prefill 的 `_SavePlan` 时触发。模型侧传原始 `layer.layer_id`，由 `_build_pool_bundles()` 和 Adapter 将层号映射到一个或多个 Store 内的分片。层号从 0 开始，下表用于核对布局，代码读取 `DevicePoolEntry.layer_mapping`。

| 模型与层 | Hook 位置 | 写入依赖和可重叠计算 |
|---|---|---|
| GLM-5.2，78 层 DSA | `KVLayer.store_mla()` 返回后 | KV 和该层映射的 Indexer 写入已提交。可与本层 Attention、FFN 重叠 |
| GLM-5.3 Flash，11 层 DSA，L3、7、11、15、19、23、27、31、35、39、43 | 同一个 `store_mla()` 返回 Hook | 使用原始层号，混合池内部下标由路由器转换 |
| GLM-5.3 Flash，其余 34 层 KDA | `KDAAttnBackend.forward_extend()` 返回后 | Conv 和 Temporal 都已更新，才能保存该层状态。可与输出投影、FFN 和后续层重叠 |
| DeepSeek V4.1 Flash，L0～39 的 SWA，L20 的 C1，L2、8、14 的 C2 | `DeepseekV4AttnBackend.forward()` 入口或返回，二选一 | 常规 CUDA 路径在入口发出 SWA 和来源层压缩 KV、Indexer 的就绪信号。需后端写缓存或提交窗口时改用返回点 |

### 5.1 DSA 共用一个写入 Hook

DSA Prefill 和 TRT-LLM 分支都会先调用 `store_mla()`，再读取 KV。这个入口内部调用 `set_mla_kv_buffer()`，同时处理普通池与混合池，不再给底层 setter 重复打补丁。

独立计算 Indexer 的层先执行 Indexer。CP interleave 路径返回前把 KV 通信流汇入当前流。复用 Top-K 的层按实际导出的池保存，不能以“是否算 Top-K”推断是否有 Indexer 分片。已知会绕过该写入点的路径应在创建 `_SavePlan` 时排除相应块，交给节点路径。`_SavePlan` 内漏层按第 3.4 节判失败。

### 5.2 DeepSeek 在 Backend 入口判定一次

普通 CUDA 调用传入 `save_kv_cache=False`，且多流准备路径已汇合 KV 与压缩来源流。若 `self.token_to_kv_pool.request_window is None`，就可以在入口记录事件。若 `save_kv_cache=True` 或需要 `window.commit()`，等 `DeepseekV4AttnBackend.forward()` 完成 `_forward_attention()` 和适用的 `window.commit()` 后再触发。

不使用 `get_swa_key_buffer_radix()` 做通知。Sparse Prefill 会在准备缓存视图和反量化时两次读取同一层。读取次数与写入完成次数并不相同。

### 5.3 Packed Draft 只延迟关联层

从原生打包映射识别包含 Draft 的逻辑层。当前实现按逻辑层一次提交其全部 Store，因此第一版将该层整体延迟，避免把同层某个分片提前读走。其他层照常逐层提交。

| 场景 | Target 计算期间 | 最外层 Worker 返回前后 |
|---|---|---|
| 无 Draft | 每个有效层按表中时机提交 | 直接调用 `finish_layer_wise_saving` |
| GLM-5.2 单层 Packed NextN | 暂留 L0，L1～77 正常提交 | Draft Extend 完成写入提交后补发 L0 |
| DeepSeek DSpark 打包三层的示例 | 暂留 L0～2，L3～39 正常提交 | `inject_prefill()` 之后补发 L0～2，包括 L2 对应的 C2 |

补发事件要排在 Draft 写入及必要的跨流依赖之后。只有最外层 Worker 调用 `finish_layer_wise_saving()`，内层 Target Worker 返回时仍需接收后续的打包层任务。未生成对应 Draft 数据的层不得确认成功。

## 6. CUDA Graph

**Eager 和 BCG 走同一套保存接口。** 区别在于由哪个执行点记录事件并通知当前 `_SavePlan`。以下结论针对实际进入 BCG 的批次。完整静态图不能靠 Python Hook 在 Replay 时逐层执行。

| 路径 | 每次 Replay 如何触发 |
|---|---|
| DSA | `RadixAttention._eager_attention()` 是已有切图点，内部进入 DSA Backend 并执行 `store_mla()` |
| DeepSeek | 复用 `deepseek_v4_attention_with_output()` 内的 `attn_backend.forward()` 调用 |
| KDA 已走 eager 分支 | `RadixLinearAttention._eager_linear_attention()` 调用 Backend，返回 Hook 正常执行 |
| KDA 录在图内 | `_linear_extend_in_graph()` 为真时，Replay 直接执行 GPU 图。捕获时固定每层的外部事件，Replay 在现有图段发射后通知当前 `_SavePlan` |

### 6.1 KDA 图内逐层通知

默认 Triton KDA 满足捕获条件时，L0、L1、L2 可能在同一段 GPU 图内。这些层在 Replay 时不会再次执行 Python 的 `forward_extend()`。要让 L0 的 PUT 与 L1 计算重叠，必须在 L0 状态写完的位置留下 GPU 信号。

| 方案 | 新增切图 | 同段内的重叠 | 推荐用途 |
|---|---|---|---|
| 复用已有图段末尾，整段共用一个完成事件 | 0 | L0 要等同段 L1、L2 算完 | 最小实现和性能对照，缺少外部事件支持时使用 |
| **图内固定层事件，段发射后用独立流转交** | **0** | **L0 的事件一完成就具备传输条件** | **推荐的逐层实现** |
| 捕获后查找 Record 节点，每批重绑 | 0 | 同样可在 L0 就绪后传输 | 需要保留原图、扫描节点、维护执行实例和绑定。当前方案不采用 |

### 6.2 同一个事件为什么不能直接交给后台

假设批次 A 已把固定事件 `graph_event`（L0）的句柄放进后台队列。后台还未消费，批次 B 已经 Replay 同一张图并重新记录 `graph_event`（L0）。后台此时查询的是最近一轮记录，A 的任务就可能多等一批。固定三组轮转也不能保证慢存储在第三批前已消费完句柄。

CUDA 允许重复记录同一事件。已经提交的 `wait_event` 绑定调用时最近一次记录，之后的重新记录不会改变这次等待。每次图发射都会重新记录图内事件。参见 CUDA Event Management 和 CUDA Graph Management。

所以必须在**图段发射后、下一次复用同一图之前**，由发射线程立刻把依赖转交给批次独立事件。不能让后台线程延后执行这次转交。

捕获时只记录事件，不发 PUT。Replay 时，原图段发射后，通知流立即执行 `wait_event(graph_event)`，接着记录这一批专用的 `ready_event`。回调把它交给 `save_layer(layer_id, ready_event)`，后台始终查询本批事件。原有图段数量不变。

## 7. 源页与状态槽保护

**`SourcePages` 按物理来源记账。** `sources.pin(transfers)` 返回本批逻辑传输覆盖的物理页和槽集合 `refs`，以及块键到来源的映射 `blocks`。`sources.link_sources(blocks, completion)` 只关联仍属于该批次的回执。Wrapper 队列只保存 `(completion, refs)`。调度线程确认批次完成后，调用 `sources.release(refs)` 解除读保护。

原生 `_offload_node()` 要有节点才能加锁。两个请求共享前缀时，树可保留一份并释放另一份物理页。已入树节点的锁保护不了另一份还在读的来源。静态池的 `record_host_transfer()` 也不登记页引用。

### 7.1 KV 与 SWA

交回调度器前，按 `(分配器实例, 物理页号)` 登记引用。共享同一 FULL 页的 KV、Indexer、C1/C2 在本批只记一次。不同批次持有同一页时累加引用。**归还物理页需要同时满足两个条件，原持有者已调用 free，且最后一个 PUT 读者已经退出。**

**例子。** 一组归还页为 `[7, 8, 9]`，只有 8 仍在被两批 PUT 读取。先归还 7、9，两个批次依次完成后，8 的引用从 2 降到 1，再降到 0，最后才归还 8。若节点已经接管这些单来源键，最后一个 PUT 读者退出后，该池两张表均空，下一次 free 便无需回传页号。

- **SWA。** 保留原生解析并清除映射和传递物理页号的顺序。延迟复用的是物理页，逻辑映射按时清除。按请求持有的环形槽不经过该路径。环形槽不走这套生命周期，不能当作分页 SWA 提前读出。
- **FULL 与 SWA 各包一次实际子分配器的 `_release_page_ids`。** `free_segment()` 与 `free_group_end()` 继续使用原实现。SWA 合批交出的是清映射前解析的页号，后台不再从 FULL 索引反查。无需另外包装 `free`、`free_page_ids` 或创建映射副本。

对分配器已经收到释放请求、但仍被 PUT 占用的物理页，按池统计延迟归还量。通过逐层实例的 `prefetch_size(pool)` 补入原生保护量查询，避免把同一份内存重复计费。

### 7.2 MAMBA 复用 Ping-Pong 和 donate_tracking_slot

**S7 是本次快照所在的物理槽。** `_ranges()` 直接使用 `batch.mamba_track_indices`。当 `mamba_prefill_track_mask_cpu[i]` 有效、`checkpoint_takes_state_slot(req)` 允许交接且快照边界落在新增完整页内时，KDA 可逐层 PUT。已结束请求和 Session 跳过 MAMBA 提前写入。Level 2 主动延迟 checkpoint 时，符合条件的 DSA 页仍可提前写入。

**替换槽 S12 由 SGLang 在 checkpoint 时申请。** 分配和重试交给原生逻辑。Worker 返回前只登记 S7 的读保护，不等 PUT。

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

**为什么有 Ping-Pong 还会等待？** 若连续 Prefill 都需要快照且没有成功交接，普通双槽可以按 `S7 → S9 → S7` 轮换。Lazy 或单槽可能连续写 `S7 → S7`，期间没有 free。为避免覆盖在读数据，统一在原生分配最终失败时检查一次，省去各条计算路径的写前 Hook。

| 场景 | UCM 的处理 |
|---|---|
| 直接分配或淘汰后重试成功 | 透传 S12，原生 `donate_tracking_slot()` 将 S7 交给树。不读取旧槽号，不等待 PUT |
| 最终失败，旧槽没有未完成的读取 | 保留原生 `None`，本次不入树。其他槽的读者不触发等待 |
| 最终失败，仍有批次读取 S7 | 仅等待 `refs` 含 `(PoolName.MAMBA, 7)` 的未完成本地 Future，再返回 `None`。不增加通信，不提前出队 |
| 原生 free | 和 KV 一样，只延迟归还仍被读取的槽。批次按第 4.2 节回收 |

**等待的代价。** 失败时读取旧槽号可能触发设备同步。`plan.completion` 按批次完成，因此可能同时等到同批的其他 PUT 结束。双槽模式下可能提前等一个 Chunk。详细实现和类图见[实现稿第 7.2 节](sglang_ucm_layerwise_put.md#72-mamba-复用-ping-pong-和-donate_tracking_slot)。


### 7.3 失败、资源压力和退出

- **GET 失败。** 保留原生 `finish_external_linker_loads`、`skip_radix_cache_insert` 和分块中止流程。已发 PUT 的源引用按第 4.2 节回收。远端写入的可见性风险见第 1.3 节。
- **资源压力。** `has_headroom()` 只检查 KV / SWA。余量不足时，整个批次沿用节点卸载。MAMBA 分配失败发生在原生 checkpoint 阶段，已提交的 DSA 和 KDA PUT 继续执行。旧槽是否需要等待见第 7.2 节。
- **PUT 失败。** Forward 抛错时在 `finally` 中调用 `finish_layer_wise_saving(False)`。未发出任务的失败可直接结算，已发出的任务按第 3.5 节收齐结果。失败的节点不标记已存。沿用 ASU 仅允许完整块命中的约定。

- **重置与退出。** 先排空后台提交和等待队列，再通过 Wrapper 的 `_clear_state()` 解除残留读引用并清理回执。

## 8. 实施与验收

本节改动限定在 UCM 的 SGLang 适配层，运行时补丁放在 `patch/v100/`。沿用现有 ASU 启动脚本、SGLang 原生配置接口和动态工厂。UCM 路径相对 ucm/integration/sglang。

### 8.1 启动与补丁安装

**在现有 `Scheduler.init_model_worker()` 包装入口完成选类。** 每个 Scheduler 进程在 `publish()` 发布运行时配置后进入初始化。UCM 从启动参数取得 YAML 路径，复用 `_load_extra_config_from_yaml()` 读取根节点。三个模型共用这个入口。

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
| 同上 | `UnifiedRadixCache.check_hicache_events` | 只在逐层 External Linker 分支把原生首轮计数扩为 `[n, k, s]`。第二轮仍只汇总节点成败。先回收队首 `s` 个成功批次，`s < k` 时再清理并回收首个失败批次。最后沿用原生预取检查 |
| `layerwise_source_patch.py` | 实际 FULL / SWA 分页分配器的 `_release_page_ids` | 第 7.1 节按分配器维护 `_pinned_pages` 计数、`_deferred_free` 及来源关联。无关联且无读者时直接放行，其他情况复用原生合批。只延迟归还实际被读的页，空闲列表沿用原实现 |
| `unified_cache_linker_patch.py` | 只包装逐层实例的 `UnifiedCacheLinkerWrapper.prefetch_size(pool)` | 仅将 `sources.deferred_size(pool)` 加到原生值上。MAMBA 按延迟归还的物理槽数计量。保持 `full_protected_size`、`window_protected_size`、`mamba_protected_size` 原样 |

#### 仅在对应模型或存储路径安装

| 文件 | 条件及 Patch 点 | 执行时机与行为 |
|---|---|---|
| `layerwise_put_patch.py` | GLM 两种模型的 `KVLayer.store_mla` | 当前层 Save 前，在写入返回后按原始层号过滤，再调用 `linker.save_layer(layer_id)`。底层 setter 不重复通知 |
| 同上 | DeepSeek 的 `DeepseekV4AttnBackend.forward` | 当前层 Save 前，根据 `save_kv_cache` 和窗口提交责任选择入口或返回，单层只通知一次 |
| 同上 | GLM-5.3 Flash 的 `KDAAttnBackend.forward_extend` | 当前层 Save 前，Eager 路径在快照写入后调用 `linker.save_layer(layer_id)`。真实捕获时登记固定图事件 |
| 同上 | KDA 位于 BCG 图内时的 `BreakableCUDAGraphCapture.__exit__` | 捕获结束时包装已有图段回调并补齐末段。Replay 时在当前层 Save 前仅转交本批本地有效层的依赖。保留原生 `replay` 和图段数量 |
| `unified_cache_linker_patch.py` | `prepare_layerwise_save()`、`_ranges()` | 按原生跟踪标记、checkpoint 策略和页边界选择 MAMBA。直接使用 `batch.mamba_track_indices`，不申请替换槽 |
| `layerwise_source_patch.py` | `SourcePages.has_headroom()` | 仅核对已有在途批次的 KV / SWA 余量，不按 MAMBA 空闲槽数筛选请求 |
| 同上 | `MambaSlotAllocator.free()` | Worker 返回前登记旧槽保护。收到 free 时延迟归还正在读取的槽，最后一个读者结束后放行 |
| 同上 | `MambaComponent._try_alloc_mamba_slot` | `SourcePages._wrap_mamba_allocation()` 只包装当前逐层实例。先完整调用原方法，若传入请求且最终返回 `None`，有受保护的 MAMBA 槽时才核对 `pending_saves` 并等待关联的本地 Future。保留原返回值 |

#### UCM 内部改动

v1.0.0 的 [`UcmLayerWiseLinker`](../../../ucm/integration/sglang/ucm_layerwise_linker.py#L82) 位于 `ucm_layerwise_linker.py`。`ucm_direct_linker.py` 中的同名类继续服务于 0.5.21。只有新版逐层实例安装 MAMBA 源槽保护，普通 `UcmDirectLinker` 继续按节点写入。

**以下位置保持原样。** ASU 启动脚本、`get_startup_linker_config()`、`create_unified_cache_linker()`、`resolve_forward_inputs`、内部 Target / Draft Worker、Wrapper 的 `reset`、`close` 和 `release_request`，以及 `finish_external_linker_loads`、`finish_loads`、`_defers_checkpoint`、`prepare_for_caching_req`、`cleanup_after_caching_req`、`donate_tracking_slot`、节点锁、节点拆分和 `commit_completed_offloads`。原生模型算子、Store 注册、`DevicePoolGroup` 和 GET 计数器均复用。

### 8.3 分阶段验收

[CPU 回归用例](../../../test/test_sglang_v100_layerwise.py)覆盖提前写入不申请槽、快照未对齐、原生分配成功、分配失败后按池和旧槽匹配、多批读取同一槽、本地 PUT 成功或失败、延迟归还计量和节点只补缺项。GPU 上的实际重叠、跨 rank 一致性和 ASU 回读仍需实机验证。

| 阶段 | 重点场景 | 通过条件 |
|---|---|---|
| 1. GLM-5.2 基线 | 同一脚本切换 YAML，先跑 Eager | 关闭走原生节点路径。开启后首层传输和后续计算重叠，回读数据一致 |
| 2. DeepSeek 多池 | 窗口滑动、跨批复用、CP1 与 CP8 | 各池页键、来源层、写入分片正确。延迟写入时源页不提前复用 |
| 3. GLM-5.3 Flash | Level 2 延迟和分支点、Level 3 分块、Lazy 和双槽。覆盖替换槽首次成功、重试成功和最终失败 | 沿用原生快照策略，成功即交接。失败时仅等待旧槽关联的本地未完成批次，原生结果和回收顺序不变 |
| 4. 图执行与异常 | 连续 Replay、GET 失败、分片 PUT 失败 | 事件不串批，已发 I/O 排空，失败节点不标记已存。单独验证错误后缀能否被回读 |

**上线前需要确认的风险**　向单个 rank 注入前缀 GET 失败，记录后缀已发 PUT。使用独立请求绕开本地树缓存，回读 ASU 并与重新计算的 KV 对照。若能命中错误后缀，需先解决远端数据可见性问题。

### 8.4 KDA 的专项验收

对比按节点写、图段末尾通知和图内层事件三种方式。选取确实有符合提前 PUT 条件的快照的批次，验证同段 L0 的传输能否早于 L2 结束，并连续回放相同形状的批次检查事件是否串批。若图内事件没有可测收益，优先保留图段末尾通知，明确只实现跨段重叠。

### 8.5 性能验收顺序

固定模型、请求、前缀命中率、TP / CP、页长、Chunk 大小和 Store。先确认相同前缀回读的每个 Store、分片和边界状态一致。再对照普通节点 PUT 和逐层 PUT，分别跑正常写入、存储积压和有在途 GET 的混合批。当前文档没有端到端实测数据。

**验证准备时机。** 固定异步回传方式，分别在 Worker 入口和 `run_batch()` 入口准备。开启 overlap 后对齐上一批 GPU 结束、本批索引合并与 D2H、CPU 哈希、首层发射和 Worker 退出等待时间。比较两批之间的 GPU 空闲时间、TTFT 和吞吐，单独记录 `copy_stream` 被上一批结果回传占用的情况。

对同一请求按层记录 GET 就绪、缓存写入、`save_layer()` 入队、ASU 实际写入与 `finish_loads()` 的时间。分别报告首个 PUT 入队时间和实际传输重叠区间，避免把异步入队等同于硬件并行。

用 Nsight Systems 对齐 CPU 和 GPU 时间线。分别标记**首层写完、Store 首次实际读源、Prefill 末层完成、下一步发射、上批 PUT 全部完成**。Store 没有实际读源观测点时，只能确认提交提前，不能据此判定传输已经重叠。

**延伸阅读**　[详细实现文档](sglang_ucm_layerwise_put.md)保留完整伪代码、源码位置和专项测试矩阵。[六节概览](sglang_ucm_layerwise_put_design.md)适合首次介绍。
