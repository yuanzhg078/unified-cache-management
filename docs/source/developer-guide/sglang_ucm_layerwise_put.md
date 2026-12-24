# SGLang v1.0.0 逐层卸载设计：UCLinker 与 UcmLayerWiseLinker

**先扩展 SGLang 的 `UnifiedCacheLinker`，再由 UCM 子类 `UcmLayerWiseLinker(UcmDirectLinker)` 实现逐层 PUT。** 普通 `UcmDirectLinker` 保持按节点卸载。两种方式共用同一套 Store 布局、缓存键和 GET 路径。

本文是待实现的设计，基于 SGLang [v1.0.0](https://github.com/sgl-project/sglang/tree/v1.0.0/python/sglang/srt)（`168f85b3a1`）与 UCM `debug_dsv41`（`1de6a144`）。UCLinker 是下文对 SGLang 原生 External Linker 的简称。第一版面向 CUDA、PP1、DCP1、分页缓存、普通及分块 Prefill，覆盖 Eager 和 Breakable CUDA Graph（BCG）。

**阅读导航**　[启动配置](#12-启动时选择实现) · [类图与接口](#2-类关系与职责) · [逐层 PUT 时序](#31-一次-forward-的时序) · [节点确认时序](#41-节点确认时序) · [模型 Hook](#5-三个模型在哪里触发-save_layer) · [图内事件](#61-kda-图内逐层通知) · [源页保护](#7-跨批次源数据生命周期) · [Patch 清单](#82-运行时补丁清单)

**评审结论（推荐实现）**

- UCLinker 保留 **3 个 Forward 接口 + 1 个批量确认接口**。Wrapper 直接持有 UCM 已有的 `Future`，删除两次查询。节点确认仍走原生 FIFO。
- KDA 图内采用**固定的层事件 + 原有图段回调**，用独立流把事件依赖转交给当前批次。保留层级重叠，不扫描或重绑 CUDA 图节点。图内事件开销与收益需实测，详见第 6 节。
- 只对可以安全交接的 MAMBA 快照提前 PUT。默认 checkpoint 策略下可能没有这类任务。先测实际触发比例，避免用每层 Hook 次数代替真实卸载量。

## 1. 先看卸载时机

| 阶段 | UcmDirectLinker | UcmLayerWiseLinker |
|---|---|---|
| Prefill 前 | 无需准备写任务 | 根据请求的新完整页和有效状态快照建立批次计划 |
| 当前层缓存写入后 | 继续计算 | 在计算流记录事件，后台为该层提交 PUT |
| Forward 返回 | 进入结果处理 | 关闭本批提交入口，允许继续调度下一步 |
| Radix 节点入树 | 按节点提交全部所需数据 | 复用提前提交的任务，只补写节点缺少的内容 |
| PUT 完成 | 按节点 FIFO 确认并解锁 | 同一套节点确认流程，另按批次释放提前保护的源资源 |

**逐层 PUT 的起点在 Prefill 内部。** 节点入树时已经可以有多层写完。节点路径仍然保留，因为只有此时才能确定树最终接收的页、窗口和状态。存储落后时，后台继续写，调度线程不逐层等待 I/O。

### 1.1 当前分支已有的能力

| 位置 | 已有实现 | 本次要补齐 |
|---|---|---|
| [SGLang UnifiedCacheLinker](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L155) | 逐层加载、节点 `offload()`、节点结果 FIFO | 可选的逐层保存协议 |
| [UnifiedCacheLinkerWrapper](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L282) | 组织节点传输、加锁、跟踪待确认节点 | Forward 前构建请求级传输，绑定保存计划，管理源资源 |
| [UcmDirectLinker](../../../ucm/integration/sglang/ucm_direct_linker.py#L130) | 组池、分片、地址生成、节点 PUT 和 GET | 保留行为，向子类提供已有方法 |
| [UcmLayerWiseLinker](../../../ucm/integration/sglang/ucm_direct_linker.py#L1375) | 已继承 DirectLinker，已有 `_SavePlan`、层任务、后台提交、等待线程、回执 | 对接新增协议，修正单 KV 池、固定写入 rank、整模型层数和单回执假设 |
| [旧版 layerwise_put_patch.py](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L21) | 调度上下文、单池写入和延迟释放 | 参考其流程，v1.0.0 使用原生工厂和 Wrapper |

### 1.2 启动时选择实现

沿用 `ENABLE_UCM_PATCH=1`、`--enable-unified-cache-external-linker`、`--unified-cache-external-linker-backend dynamic`。现有启动脚本生成的 `--unified-cache-external-linker-config` 只需切换 `linker` 字段。

```json
{
  "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
  "linker": "UcmLayerWiseLinker",
  "linker_extra_config": {
    "UCM_CONFIG_FILE": "/path/to/ucm_asu.yaml"
  }
}
```

- 选 `UcmDirectLinker` 走原有节点 PUT。选 `UcmLayerWiseLinker` 走本文的逐层 PUT。无需另加 `offload_mode` 参数。已有 `load_mode` 只控制读取。
- [原生动态工厂](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/linker_factory.py#L35) 已支持按模块和类名加载子类，保持不变。**当前分支只切类名还不够**，需要先接入第 8 节的补丁。
- GLM-5.3 Flash 在 v1.0.0 验证时使用 [示例脚本](../../../examples/sglang_asu_glm53_flash_mix.sh) 的 `ENABLE_MTP=0`。该版本的 [FULL + MAMBA 组池](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L635) 拒绝非空 Packed Draft，Nightly 的 L43 打包布局不属于本版基线。

## 2. 类关系与职责

类图参考 [华为云 CodeArts Modeling 的 UML 类图说明](https://support.huaweicloud.com/usermanual-codeartsmodeling/modeling_ug_0003_2.html)。实线空心三角指向父类，实心菱形表示组合，普通箭头表示持有引用，虚线箭头表示使用。`+` 表示公开操作，`-` 表示内部成员。图中展示目标结构。

```mermaid
classDiagram
    direction TB
    class UnifiedCacheLinker {
        <<abstract>>
        +bool supports_layerwise_save
        +offload(transfers, session_id) bool
        +begin_layerwise_save(request_transfers) int
        +save_layer(save_index, layer_id, ready_event)
        +finish_forward(save_index, success) Future
        +commit_completed_saves(successes)
    }
    class UnifiedCacheLinkerWrapper {
        +UnifiedCacheLinker cache_linker
        -pending_offloads
        -pending_saves
        +begin_layerwise_save(batch) int
        +save_layer(layer_id, ready_event=None)
        +finish_forward(save_index, success)
        +offload_nodes(node_ids)
        +commit_completed_offloads(successes)
    }
    class UcmDirectLinker {
        +DevicePoolGroup pool_group
        +UcmDirectStoreAdapter adapter
        +load(rid, transfers) bool
        +offload(transfers, session_id) bool
        -_build_pool_bundles()
        -_partition_offload(expanded)
        -_page_transfers(transfers)
    }
    class UcmLayerWiseLinker {
        +bool supports_layerwise_save
        -save_plans
        -_page_receipts
        +begin_layerwise_save(request_transfers) int
        +save_layer(save_index, layer_id, ready_event)
        +finish_forward(save_index, success) Future
        +offload(transfers, session_id) bool
        +commit_completed_saves(successes)
        -_offload_worker()
        -_put_wait_worker()
    }
    class SavePlan["_SavePlan"] {
        +expected_layers
        +queued_layers
        +pending_layer_count
        +forward_success
        +completion
    }
    class DevicePoolGroup {
        +resolve_transfers(transfers) list
    }
    class UcmDirectStoreAdapter {
        +prepare_offload(transfers) dict
        +submit_prepared_offload_layer(prepared, layer, event)
        +wait(tasks)
    }
    class PoolTransfer
    UnifiedCacheLinker <|-- UcmDirectLinker
    UcmDirectLinker <|-- UcmLayerWiseLinker
    UnifiedCacheLinkerWrapper --> "1" UnifiedCacheLinker : cache_linker
    UnifiedCacheLinkerWrapper ..> PoolTransfer : 构建逻辑传输
    UcmDirectLinker --> "1" DevicePoolGroup : 展开物理池
    UcmDirectLinker --> "1" UcmDirectStoreAdapter : 访问存储
    UcmLayerWiseLinker "1" *-- "0..*" SavePlan : 批次计划
```

`UnifiedCacheLinker` 在源码中是 Python 抽象基类。逐层接口直接加在这个基类上，提供默认实现，所以这里用两级继承表达。无需再建独立的 LayerWise 接口类，也无需让 Scheduler 识别 UCM 类名。

### 2.1 UCLinker 新增的接口

公开方法由六个收敛为四个。`request_transfers` 按请求分组，每组包含本次要传输的逻辑池。`save_index` 唯一标识本批保存计划，与 GET 的 consumer index 和节点 ID 无关。

```python
class UnifiedCacheLinker(ABC):
    supports_layerwise_save = False

    def begin_layerwise_save(
        self, request_transfers: list[list[PoolTransfer]]
    ) -> int:
        return -1

    def save_layer(self, save_index: int, layer_id: int, ready_event) -> None:
        pass

    def finish_forward(self, save_index: int, success: bool) -> Future[bool]:
        raise NotImplementedError  # 仅对成功创建的计划调用

    def commit_completed_saves(self, successes: list[bool]) -> None:
        pass
```

| 保留的接口 | 调用次数 | 子类的责任 |
|---|---|---|
| `begin_layerwise_save` | 每个有效批次一次 | 建计划并返回编号。全批无可写数据才统一跳过。无本地写任务的 rank 保留同序空计划 |
| `save_layer` | 每个有效逻辑层一次 | 只接收写入依赖并入队。一层命中多个 Store 仍只通知一次 |
| `finish_forward` | 每个已创建计划一次 | 封闭提交，异常时传 `False`。立即返回已有的 `plan.completion`，由后台在本 rank 所有 I/O 排空后给出成功或失败 |
| `commit_completed_saves` | 每次有可回收计划时批量调用 | 接收跨 rank 的最终结果，按序移除对应计划，失效失败回执。Wrapper 同步解除相同范围的源资源保护 |

**为什么去掉两个查询。** [当前分支的 _SavePlan](../../../ucm/integration/sglang/ucm_direct_linker.py#L1353) 已持有 `Future[bool]`。[原生 Wrapper.check_prefetch_events()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L517) 也用 Future 轮询。Wrapper 只需保存返回的同一个对象，用 `done()` 判断进度，完成后读 `result()`。这样不必公开 `num_completed_saves()`、`peek_save_results()`，也不必新增结果队列。

**为什么还留一次确认。** 假设 rank 0 已写完，rank 1 写失败。rank 0 的 Future 只能反映本地成功。如果此时释放计划并永久保留成功回执，下一个节点可能在不同 rank 得到不同的补写范围。保留一次批量确认，让后端在拿到全局结果后统一清理。强行压成三个方法就要把后端回执管理搬到 Wrapper，或再引入反向通知。

原有 `offload()`、`num_completed_offloads()` 和 `pop_completed_offload()` 继续负责**节点**。新增接口处理**批次**。一个计划可以跨多个节点，一个节点也可以依赖多个计划。没有入树的计划同样必须释放，不能只靠节点 ACK 回收。

### 2.2 Wrapper 与 UCM 的分工

- **Wrapper 管 SGLang 对象。** 从 `ScheduleBatch` 取请求、页表和快照槽位，建立源资源保护。用一次 Forward 范围的上下文保存 `(wrapper, save_index)`。模型 Hook 只需报告 `layer_id`，由 Wrapper 补齐计划编号与事件。上下文退出后立即恢复，后台任务不再读取可变的当前批次。
- **子类管存储任务。** `UcmLayerWiseLinker.supports_layerwise_save = True`。子类只接收逻辑传输、层号和事件，按 `save_index` 查找 `_SavePlan`。原有 `LayerwiseSaver` 可以保留给旧版本适配，v1.0.0 直接调用新增接口。
- **父类管公共逻辑。** 子类调用 `super().__init__()`，复用池注册、Store、rank 选择和 GET。父类初始化会启动 `self._offload_worker`，所以子类必须像当前代码一样先初始化队列和计划表。父类保持可单独实例化。

## 3. 从 Prefill 到后台 PUT

### 3.1 一次 Forward 的时序

图中以一批有新增完整页的请求为例。虚线返回表示函数已返回，存储完成由后台单独反馈。

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant W as UCLinker Wrapper
    participant M as Worker / 模型
    participant L as UcmLayerWiseLinker
    participant B as UCM 后台线程
    participant A as Adapter / Store
    S->>S: resolve_forward_inputs，排除 Decode 行
    S->>W: begin_layerwise_save(batch)
    W->>W: 逐请求生成传输，保护页和槽位
    W->>L: begin_layerwise_save(request_transfers)
    L->>L: 展开池、划分 rank、创建计划
    L-->>W: save_index
    W-->>S: 绑定本批上下文
    S->>M: forward_batch_generation(batch)
    loop 每个需要保存的主模型层
        M->>M: 提交本层缓存写入
        M->>W: save_layer(layer_id)
        W->>L: save_layer(save_index, layer_id, event)
        L-)B: _LayerPut 入队
        par 计算流继续
            M->>M: 当前层剩余计算和下一层
        and 后台推进存储
            B->>B: 首次准备地址与分片
            B->>A: 提交该层 PUT，携带写入依赖
            A-->>B: 返回任务句柄
        end
    end
    opt 存在 Packed Draft
        M->>M: Draft Extend 或 DSpark 注入
        M->>W: 在 Draft 写入有序后补发打包层
        W->>L: save_layer(save_index, packed_layer, event)
        L-)B: 打包层入队
    end
    M-->>S: Forward 返回
    S->>W: finish_forward(save_index, success)
    W->>L: finish_forward(save_index, success)
    L-->>W: 返回本地 completion，不等待 I/O
    W->>W: pending_saves 保存编号、Future 和源资源
    par 调度侧
        S->>S: 处理结果或启动下一步
    and 后台等待侧
        B->>A: wait(tasks)
        A-->>B: 传输完成或失败
        B->>L: 更新计划计数和 completion
    end
```

各层的 `wait(tasks)` 可以在 Forward 期间开始。图末尾展示的是仍在途的任务。调度线程不调用 `adapter.wait()`、`Future.result()` 或全设备同步。无新页、纯 Decode、Verify、Draft 独立前向和图预热均不创建主模型保存计划。

### 3.2 Wrapper 如何构造传输

在 [Scheduler.run_batch()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L5354) 中，等待输入解析完毕，再进入最外层 `model_worker.forward_batch_generation()`。这时请求页已分配，Radix 节点还没有产生。提前传输以请求为单位，入树后仍由原生 [build_external_linker_offload_transfers()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L3139) 确认实际范围。

| 逻辑池 | 本批取哪些数据 | 生成的 PoolTransfer |
|---|---|---|
| FULL / KV | 本次首次填满的页，剔除受保护前缀、已回迁范围和未满尾页 | 一页一个前缀哈希，索引来自请求页表，使用完整页语义 |
| SWA | 仍驻留且本次可确定的完整窗口页，记录当时的物理映射 | 页与相应的尾部哈希逐一对应，使用 `TRAILING_PAGES`。以[节点实际持有的页](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/swa.py#L1237)为最终依据 |
| MAMBA | 本次真实生成且能安全移交的快照 | 一个 tracking slot 配一个快照边界的末页哈希，遵循[原生状态传输语义](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1135) |

**例子。** 页长 256，进入本次 Prefill 时已有 300 个 token，结束时共 800 个。前 256 个已缓存，本次新填满第 2、3 页，保存区间为 `[256, 768)`。第 2 页包含上次留下的 44 个 token，不能从 512 开始。若快照只在 512 处有效，MAMBA 用第 2 页的键，不能直接拿本批最后一页的键。

沿用原生 `RadixKey`、`extra_key`、`cache_salt`、EAGLE bigram 规则和 [get_storage_hash_str() 的前缀锚点](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L617)。页序号按逻辑 key 长度计算。批次索引要保存稳定副本，不能让后台重新查询可能已经变化的请求表。若索引在 GPU 上异步生成，要让准备地址的线程等到索引可读，不能让 Prefill 对每一层做一次 GPU 到 CPU 的拷贝。

### 3.3 UcmLayerWiseLinker 如何实现

| 子类方法 | 具体改动 | 直接复用 |
|---|---|---|
| `begin_layerwise_save` | 将现有单列表输入改为按请求分组。每条请求先展开全部逻辑组件并选择写入 rank，再把同池、同策略的传输合批。记录本 rank 实际要写的逻辑层 | [`_expand`](../../../ucm/integration/sglang/ucm_direct_linker.py#L718)、[`_partition_offload`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1104)、`_SavePlan` |
| `save_layer` | 公开当前 `_enqueue_save_layer` 的能力。显式接收批次、层号和事件。只对计划内尚未提交的层增加一次 pending 计数 | `_LayerPut`、`_offload_queue`、现有计划锁 |
| `_try_submit_layer` | 首个任务准备本计划的 Store 地址，其余任务复用。移除“仅首个 dump rank 写入”的假设。当前 rank 没分到该层时不提交 | [`_page_transfers`](../../../ucm/integration/sglang/ucm_direct_linker.py#L612) 的延迟地址生成、[Adapter 层级接口](../../../ucm/integration/sglang/ucm_direct_store_adapter.py#L1179) |
| `finish_forward` / `_save_result` | 立即返回 `plan.completion`。结束提交后，按本批 `expected_layers` 校验覆盖。将全局 `_save_layers` 比较改为计划自身的层集合 | `pending_layer_count`、`forward_success`、`failed`、`completion` |
| `offload` | 实际节点所需的每个 Store 块匹配已有回执。全未命中时调用 `super().offload()`，部分命中时合并依赖与补写结果 | `_NodeAck`、`_PendingOffload`、原有 FIFO |
| `commit_completed_saves` | 把原方法的数量参数改为全局结果列表，按其长度移除队首计划。先失效失败回执，保留仍被节点任务持有的 Future | `invalidate_failed_receipts` 的清理逻辑、`reset`、`_stop_workers` |

[`DevicePoolGroup.resolve_transfers()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L193) 会按池名组织输入。因此同时包含请求 A 和 B 的两个 KV 不能直接塞进一次展开调用，否则同名条目会相互覆盖。每条请求使用 `allow_partial=True`，仅处理确实存在的组件。若补写仅包含没有 KV 锚点的辅助池，使用已展开的物理传输或明确允许缺少 KV。

**写入范围示例。** GLM-5.3 Flash 本批有新增 KV 页、无可发布的 MAMBA 快照时，只会有 DSA 任务。一个写入 rank 最多等待 11 个 DSA 层，不会等待 34 个 KDA 回调。DeepSeek 的 L2 可以同时命中 SWA 和 C2 两个 Store，Wrapper 调用 `save_layer(2)` 一次即可。Adapter 遍历该逻辑层的全部分片，收到所有任务结果后才将该层计为完成。

```python
# 设计伪代码，省略锁和异常清理
def begin_layerwise_save(self, request_transfers):
    coverage, selected = [], []
    for transfers in request_transfers:
        expanded = self._expand(transfers, allow_partial=True)
        coverage.extend(block_keys_by_bundle(expanded))
        selected.extend(self._partition_offload(expanded))
    # coverage 供所有 rank 匹配节点，selected 决定本 rank 实际写哪些层
    plan = build_plan_for_this_rank(selected, coverage)
    return register_plan(plan)  # 本 rank 无任务也要与其他 rank 对齐

def save_layer(self, save_index, layer_id, ready_event):
    plan = self.save_plans[save_index]
    if layer_id not in plan.expected_layers or layer_id in plan.queued_layers:
        return
    plan.queued_layers.add(layer_id)
    plan.pending_layer_count += 1
    self._offload_queue.put(_LayerPut(save_index, layer_id, ready_event))
```

伪代码中的三个辅助函数仅表示提取覆盖范围、建计划和登记计划。现有 [`_offload_worker`](../../../ucm/integration/sglang/ucm_direct_linker.py#L1534) 继续混合处理层任务与节点任务。Store 支持 `prerequisite_handle` 时传入事件句柄，否则由后台 `event.query()`，未就绪的任务暂存后继续处理其他层。`_put_wait_worker` 负责等待返回的句柄，包括部分提交后出错的任务。

**计划完成需要同时满足** Forward 已封闭、在途计数归零。完成后再判断成败，只有 Forward 成功、没有 I/O 错误、预期层全部提交才算成功。漏层应产生失败结果，不能无限等待一个永远不会出现的回调。

## 4. 从节点入树到释放资源

### 4.1 节点确认时序

```mermaid
sequenceDiagram
    autonumber
    participant T as UnifiedRadixCache / Tree
    participant W as UCLinker Wrapper
    participant L as UcmLayerWiseLinker
    participant B as UCM 后台线程
    participant G as Attention 通信组
    participant P as 源池分配器
    T->>W: offload_nodes(node_ids)
    W->>T: 构建真实节点传输，过滤已存前缀
    W->>T: inc_lock_ref(node_id)
    W->>L: offload(transfers, session_id)
    alt 所需块均有回执
        L-)B: 将已有回执合并为一条节点确认任务
    else 只有部分块有回执
        L-)B: 已有回执和缺项补写共用一条节点任务
    else 全部未命中
        L->>L: super().offload(transfers, session_id)
    end
    L-->>W: queued
    alt 接收成功
        W->>T: 标记 pending 并保留节点锁
    else 未接收
        W->>T: 立即解除节点锁
    end
    loop 每步 check_hicache_events
        T->>W: 取节点完成数和已完成的计划前缀长度
        W->>L: num_completed_offloads()
        W->>W: 顺序检查本地 Future.done()
        T->>G: MIN 对齐节点数和计划数
        T->>W: 按各自数量提取本地结果
        W->>L: 仅节点调用 pop_completed_offload()
        W->>W: 仅读取已完成计划的 Future.result()
        T->>G: 同一向量汇总节点和计划成功标志
        T->>W: commit_completed_offloads(节点结果)
        W->>T: 更新节点状态并解锁
        W->>L: commit_completed_saves(计划结果)
        W->>P: 解除保护，仅归还已请求释放的页或槽
    end
```

复用 [UnifiedRadixCache.check_hicache_events()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4513) 的轮询点。只扩展 External Linker 分支，保留原有 `check_prefetch_events()`。以下为调度线程伪代码，`group_min` 代表已有 `_all_reduce_attn_groups(..., MIN)`。

```python
local = []
for pending in wrapper.pending_saves:       # 与 UCM 的计划创建顺序一致
    if not pending.completion.done():
        break
    local.append(read_completed_bool(pending.completion))

n, k = group_min([wrapper.num_completed_offloads(), len(local)])
if n + k:
    verdicts = group_min(wrapper.take_completed_offloads(n) + local[:k])
    if n:
        wrapper.commit_completed_offloads(verdicts[:n])
    if k:
        wrapper.cache_linker.commit_completed_saves(verdicts[n:])
        for _ in range(k):
            release_sources(wrapper.pending_saves.popleft())
wrapper.check_prefetch_events()
```

`read_completed_bool` 代表按预取路径处理取消或异常，统一计为失败。只有第一个未完成计划前的连续结果可以退休。即使没有节点完成，`k > 0` 时仍需回收。节点与计划共用原来的两轮归约结构，不给每层增加 collective。只有计划完成而没有节点完成的 step 也需要汇总计划结果。

### 4.2 为什么还要保留 offload()

提前 PUT 时只能看见请求。树可能合并前缀、拆分节点或在稍后才接收快照。保留 [Wrapper._offload_node()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L801) 的加锁、排队与确认，子类只替换其中一次 `cache_linker.offload()` 的内部行为。

1. **匹配范围。** 以 Store/Bundle、有效块键及该块的分片覆盖范围匹配。保存计划为完整覆盖的块登记在途回执。不能只查物理页号，也不能从 KV 命中推断 SWA 或 MAMBA 命中。提前登记的任务在完成前只能作为依赖。
2. **部分补写。** 先依据全局逻辑覆盖划分已提交与缺失部分，再对缺项分配写入 rank。不同 rank 对“已安排写入”的判断必须一致，某个 rank 没分到数据不等于全局缺失。补写与已有回执并入同一节点任务，不能分别调用两次会各自产生 ACK 的 `offload()`。
3. **按序确认。** 一个节点可以依赖多个计划，多个节点也可以共享同一计划的 Future。后台只轮询 FIFO 队首，尚未完成就继续处理后续层任务。节点结果须覆盖所有依赖及补写。没有实际写任务的 rank 同样返回一条对应的结果。
4. **分别回收。** 计划经跨 rank 确认、所有本地读取结束后才解除它持有的源资源保护，已入树节点仍有树锁。回执可在计划退出后由节点任务持有。未入树的回执随对应请求结束或源映射失效清理，不能永久缓存为命中依据。跨 rank 任一失败都要使相关回执失效。

例如，一个节点要保存 KV 页 A、B 和边界 B 的 MAMBA 状态。A 已由计划 5 写完，B 正由计划 6 写入，MAMBA 到入树时才确定。此时只提交 MAMBA，节点确认等待计划 5、计划 6 和这次补写全部成功。**这个节点只入一次确认队列，最终只解一次锁。**

## 5. 三个模型在哪里触发 save_layer

只在绑定了主模型 Prefill 计划时触发。模型侧传原始 `layer.layer_id`，由 [`_build_pool_bundles()`](../../../ucm/integration/sglang/ucm_direct_linker.py#L434) 和 Adapter 将层号映射到一个或多个 Store 内的分片。层号从 0 开始，下表用于核对布局，代码读取 `DevicePoolEntry.layer_mapping`。

| 模型与层 | Hook 位置 | 写入依赖和可重叠计算 |
|---|---|---|
| GLM-5.2，78 层 DSA | [KVLayer.store_mla()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/kv/router.py#L108) 返回后 | KV 和该层映射的 Indexer 写入已提交。可与本层 Attention、FFN 重叠 |
| GLM-5.3 Flash，11 层 DSA，L3、7、11、15、19、23、27、31、35、39、43 | 同一个 `store_mla()` 返回 Hook | 使用原始层号，混合池内部下标由路由器转换 |
| GLM-5.3 Flash，其余 34 层 KDA | [KDAAttnBackend.forward_extend()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/linear/kda_backend.py#L1091) 返回后 | Conv 和 Temporal 都已更新，才能保存该层状态。可与输出投影、FFN 和后续层重叠 |
| DeepSeek V4.1 Flash，L0～39 的 SWA，L20 的 C1，L2、8、14 的 C2 | [DeepseekV4AttnBackend.forward()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4372) 入口或返回，二选一 | 常规 CUDA 路径在入口发出 SWA 和来源层压缩 KV、Indexer 的就绪信号。需后端写缓存或提交窗口时改用返回点 |

### 5.1 DSA 共用一个写入 Hook

[DSA Prefill](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/dsa_backend.py#L2755) 和 [TRT-LLM 分支](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/dsa_backend.py#L4750) 都会先调用 `store_mla()`，再读取 KV。这个入口内部调用 `set_mla_kv_buffer()`，同时处理普通池与混合池，不再给底层 setter 重复打补丁。

独立计算 Indexer 的层先执行 Indexer。[CP interleave 路径](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/cp/interleave.py#L567) 返回前把 KV 通信流汇入当前流。复用 Top-K 的层按实际导出的池保存，不能以“是否算 Top-K”推断是否有 Indexer 分片。若某条路径绕过该写入点，未覆盖的块由节点路径补齐。

### 5.2 DeepSeek 在 Backend 入口判定一次

[普通 CUDA 调用](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L2960) 传入 `save_kv_cache=False`，且[多流准备路径](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L2054) 已汇合 KV 与压缩来源流。此时没有待提交的 `request_window` 就可以在入口记录事件。若 `save_kv_cache=True` 或需要 `window.commit()`，等原函数成功返回再触发。

不使用 `get_swa_key_buffer_radix()` 做通知。Sparse Prefill 会在[准备缓存视图](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4414)和[反量化](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/attention/deepseek_v4_backend.py#L4739)时两次读取同一层。读取次数与写入完成次数并不相同。

### 5.3 Packed Draft 只延迟关联层

从原生[打包映射](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py#L237)识别包含 Draft 的逻辑层。当前实现按逻辑层一次提交其全部 Store，因此第一版将该层整体延迟，避免把同层某个分片提前读走。其他层照常逐层提交。

| 场景 | Target 计算期间 | 最外层 Worker 返回前后 |
|---|---|---|
| 无 Draft | 每个有效层按表中时机提交 | 直接 `finish_forward` |
| GLM-5.2 单层 Packed NextN | 暂留 L0，L1～77 正常提交 | Draft Extend 完成写入提交后补发 L0 |
| DeepSeek DSpark 打包三层的示例 | 暂留 L0～2，L3～39 正常提交 | [inject_prefill()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L873) 之后补发 L0～2，包括 L2 对应的 C2 |

补发事件要排在 Draft 写入及必要的跨流依赖之后。最外层 Worker 负责封闭整个计划，内层 Target Worker 返回时不能提前封闭。未生成对应 Draft 数据的层不得确认成功。

## 6. 保留已有 CUDA Graph 切图点

**Eager 和 BCG 走同一套保存接口。** 区别仅在于谁记录事件、谁通知 Wrapper。以下结论针对实际进入 BCG 的批次。完整静态图不能靠 Python Hook 在 Replay 时逐层执行。

| 路径 | 每次 Replay 如何触发 |
|---|---|
| DSA | [RadixAttention._eager_attention()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/radix_attention.py#L198) 是已有切图点，内部进入 DSA Backend 并执行 `store_mla()` |
| DeepSeek | 复用 [deepseek_v4_attention_with_output()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/deepseek_v4.py#L831) 内的 Backend 调用 |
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
2. [BreakableCUDAGraph.replay()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L380) 已在每个 `seg.replay()` 后调用 `_break_fns[i]`。利用这个 CPU 回调发出逐层通知，无需重写 Replay 循环，也不在每个 KDA 层再加 `eager_on_graph`。
3. 通过 [runtime_context.get_stream()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/runtime_context.py#L1011) 在捕获开始前取得专用通知流。该流只执行 event wait 和 record，不执行拷贝，不放在 Forward 流或调度流上。

### 6.2 同一个事件为什么不能直接交给后台

假设批次 A 已把固定事件 `G0` 的句柄放进后台队列。后台还未消费，批次 B 已经 Replay 同一张图并重新记录 `G0`。后台此时查询的是最近一轮记录，A 的任务就可能多等一批。固定三组轮转也不能保证慢存储在第三批前已消费完句柄。

CUDA 允许重复记录同一事件。已经提交的 `wait_event` 绑定调用时最近一次记录，之后的重新记录不会改变这次等待。每次图发射都会重新记录图内事件。参见 [CUDA Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) 和 [CUDA Graph Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html)。

所以必须在**图段发射后、下一次复用同一图之前**，由发射线程立刻把依赖转交给批次独立事件。不能让后台线程延后执行这次转交。

```mermaid
sequenceDiagram
    participant G as SGLang BCG
    participant K as KDA 计算流
    participant N as 通知流
    participant B as UCM 后台
    Note over G,B: 捕获一次，每层只记录固定事件
    G->>K: 捕获 L0、L1、L2
    K->>K: 各层快照写完后记录 G0、G1、G2
    G->>G: 在原图段回调前增加通知
    Note over G,B: 批次 A，原图段数量不变
    G-)K: seg.replay() 发射图段
    loop 本段每个需要保存的层 i
        G-)N: wait_event(Gi)
        G-)N: record(Ai)
        G-)B: save_layer(A, i, Ai)
    end
    G->>G: 执行原来的 eager 回调
    par GPU 执行图内各层
        K-->>N: L0 完成，G0 满足
        N-->>B: A0 就绪，允许传输 L0
        K->>K: 继续计算 L1 和 L2
    and CPU 可继续发射
        G->>G: 后续图段或下一批
    end
    Note over G,B: 批次 B 重新记录 G0，不影响已提交的 A0 依赖
```

```python
# 图段发射后的 CPU 回调。只为本批实际要写的层创建普通事件。
for layer_id, graph_event in captured_layers:
    if layer_id not in active_layers:
        continue
    notify_stream.wait_event(graph_event)
    ready = device_module.Event()
    ready.record(notify_stream)
    wrapper.save_layer(layer_id, ready)
```

`Gi` 随图存活，`Ai` 由本批层任务持有到 Store 不再使用句柄。按层执行顺序在同一通知流提交。不要对每层调用 `wait_stream(forward_stream)`，否则会等到整个已发射的图段结束。这里假设同一执行实例由调度线程串行发射。新增成本是每个活跃 KDA 层的一次流等待和一次普通事件记录，是否值得以第 8 节的 A/B 结果为准。

### 6.3 如何只改一个 BCG 位置

- **登记层。** 在现有 KDA 返回 Hook 中，通过 [get_breakable_capture_recorder()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L87) 取得当前捕获器。仅在目标模型且当前流真实捕获时，记录 `(段序号, layer_id, 固定事件)`。当前段序号取已结束段数 `len(recorder.cuda_graph._segments)`。捕获和 warmup 不创建保存计划。
- **安装回调。** 包装 [BreakableCUDAGraphCapture.__exit__()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L454)。原函数成功结束最后一段后，仅对包含 KDA 的段包装对应的 `_break_fns[i]`，先执行第 6.2 节的通知，再执行原回调一次。末段没有后继回调时在相同下标补一个纯通知回调，覆盖末层 L44。不可在中间插入元素导致后续回调错位。
- **运行时。** 回调只持有不可变的层号与图事件，动态获取当前计划。无计划或无 MAMBA 快照时跳过通知，原回调照常执行。使用了 v1.0.0 的两个私有字段，升级时需复核段和回调的下标关系。
- **段末对照。** 同一套回调也能实现最小版本。在图段发射后、调用原回调之前，在计算流记录一个普通事件，供本段待写层共享。这个版本连图内事件和通知流也不需要，但不能报告同段内的逐层重叠。

### 6.4 HiCache 可以复用到什么程度

[HiCacheGraphEvents](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/hicache_graph_events.py#L56) 解决的是 **GET 完成后图内计算才能读取状态**，每批回迁来源不同，所以需要改变图里等待的事件。PUT 方向相反，图内写入位置固定，变化的是图外消费者。使用固定事件和通知流就能把批次差异放在图外。

[HiCache 的启用逻辑](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend/utils.py#L49) 只检查 `enable_hierarchical_cache`。不能为了复用这段逻辑同时开启 HiCache 和 External Linker。保留原 GET 的执行次序，单独验证**外部命中且 KDA 在图内**时第一层读状态之前已有回迁依赖。若实际分支缺少这条等待，优先在回放前接入已有 [wait_for_layer_loads()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/hicache_graph_events.py#L46) 验证正确性。它可能阻塞回迁，不能当成逐层 GET 的性能结果。

## 7. 跨批次源数据生命周期

**Event 决定从什么时候可以读，源资源保护决定从什么时候可以重新分配。** `_offload_node()` 的锁在入树后才生效，提前 PUT 必须保护入树前的空档。源资源由 Wrapper 在调度线程管理，后台只报告完成，不直接修改分配器。

### 7.1 KV 与 SWA

1. **准备计划。** 复用现有 `_pinned_pages`、`_deferred_free` 的思路，按 `(allocator 实例, physical_page_id)` 计数。对同一计划的共享来源去重，对仍被不同计划使用的页计引用。KV、Indexer、C1/C2 共用 FULL 索引时只保护相应 FULL 页。
2. **窗口滑动。** 提交前保存 SWA 真实页号，独立保护 SWA 分配器中的页。允许 SGLang 正常清除 [FULL 到 SWA 的映射](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/swa.py#L591)。后台使用冻结的物理地址，不再通过 FULL 重新查 SWA。
3. **请求释放。** 在实际分页分配器实例的 [`_release_page_ids()`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/paged.py#L382) 分流。非保护页按原逻辑释放，仍在使用的页记为待释放。保留原生的批量 free 和重用保护。
4. **批次完成。** 按第 4 节的全局完成结果解除引用。最后一个引用释放时，仅归还已收到 free 请求的页。树或请求仍持有的资源只解除保护。即使节点没有入树或 PUT 失败，排空已提交任务后也要退休计划。

### 7.2 MAMBA 复用 Ping-Pong 和 donate_tracking_slot

MAMBA 状态可能被请求原地更新。仅拦截 `free()` 无法防止同一个 tracking slot 被下一步覆盖。尤其是 [lazy 策略](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py#L2721) 可能继续使用相同的 tracking 位置。

| 时机 | 处理方式 |
|---|---|
| 选快照 | 读取 `mamba_prefill_track_mask_cpu`、`mamba_track_indices` 和实际的 `req.kv.mamba_last_track_seqlen`。内核参数 `mamba_track_seqlens_cpu` 可能为取中间状态加 1，不能直接当作键长度 |
| 确定交接 | 对未结束请求，要求本次有真实快照、使用原生 extra buffer、[checkpoint_takes_state_slot()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L872) 为真，且能在下次写入前完成替换。该判定本身不保证分配成功 |
| 落实替换 | 提前为合格请求预留原本入树时就需要的一枚替换槽，在 `_try_alloc_mamba_slot(req)` 优先交给该请求。保持原生 [donate_tracking_slot()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L1056) 的执行时机，由它把旧槽交给树、新槽交给请求。未用的预留槽归还，不能让批量租用重复计入该请求 |
| 保护旧槽 | PUT 读旧槽的 Conv 和 Temporal。若树淘汰、插入冲突或请求终止，拦截实际 [MambaSlotAllocator.free()](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/allocator/mamba.py#L87) 对旧槽的归还，在最后一个读取完成后再释放 |
| 无法保证交接 | 快照被推迟、没有替换槽、下一次写入可能早于 donation 或状态需要另行量化时，跳过该请求的 MAMBA 提前 PUT，按节点实际发布的状态卸载。其他请求及 DSA 继续 |

例如跟踪槽 S7 保存了 512 处的快照，原生交接使用 S12 作为替换槽。后台读取 S7，请求后续写入 S12。UCM 不另外分配一份状态副本，也不复制整层状态。**仍需一枚原生替换槽，预留改变的是分配时间。** 预留只说明有可用资源。若重叠调度下不能证明下一次写旧槽前一定会完成交接，就不对该请求提前提交 MAMBA。

**为什么不能直接依赖原有批量租用。** [lease_checkpoint_state_slots() 的调用](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L647) 在结果处理期间，晚于逐层 PUT。第一步可以只接入已具备交接保证的路径。确认需要覆盖更多 checkpoint 后，再给第 8 节的预留逻辑打补丁。无论哪种模式，都不改变原生快照边界。

[默认 checkpoint level 为 2](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/exec_.py#L572)，混部环境中很多普通分块不会发布状态。若要验证每个合格分块的 KDA 提前写入，可另测 `--hybrid-cache-checkpoints-level 3`，不要由补丁静默改变用户的 checkpoint 策略。

### 7.3 失败、资源压力和退出

- 存储持续落后会占用更多在途页和槽位。预算按实际池分别计算，所有参与 rank 使用一致的准入决定。超预算时新批次走原生节点卸载，已发出的任务正常结束。资源耗尽时仍可能产生调度背压。
- Forward 抛错时在 `finally` 中关闭计划，清空活动上下文。已提交的 I/O 仍须等待结束才能释放源数据。节点失败不标记已存。部分写入的 Store 块必须验证完整分片后才允许命中，这一点需要在后端验收。
- `reset/close` 先停止接收新计划，封闭未结束计划，排空层任务和等待队列，再回收资源、清理回执。批次事件随任务释放，固定事件只在对应图销毁后释放。允许在退出流程等待，正常 Forward 不等待。

## 8. 具体 Patch 点与实现顺序

下表是拟改动范围。SGLang 源码保持原样，由 UCM 的 `patch/v100/` 安装运行时补丁。路径相对 [ucm/integration/sglang](../../../ucm/integration/sglang/)。

### 8.1 版本入口和启动顺序

| 顺序 | 位置 | 操作 |
|---|---|---|
| 1 | [patch/apply_patch.py](../../../ucm/integration/sglang/patch/apply_patch.py#L72) | 在 `_has_native_external_linker()` 提前返回前分派 v1.0.0。沿用 `ENABLE_UCM_PATCH` 和版本检查，不安装 v0520 的工厂、注册表或参数补丁 |
| 2 | 新增 `patch/v100/unified_cache_linker_patch.py` | 给 `UnifiedCacheLinker` 增加第 2.1 节的可选方法。包装 `UnifiedCacheLinkerWrapper.__init__`，按子类能力启用计划管理，普通 Linker 保留原路径 |
| 3 | [Scheduler.init_all_cuda_graphs() 前](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L1195) | 在缓存 Worker 内用 `get_startup_linker_config()` 解析动态类，读取类级 `supports_layerwise_save`。按需安装计算和捕获 Hook。图内 KDA 模式在此预先创建通知流。此时只检查能力，不提前创建 Store 或 Linker |
| 4 | [Scheduler 构建 KV cache](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L641) | 原生工厂按配置创建一个子类实例。Wrapper 创建后绑定当前缓存、Worker 与实际分配器。运行时由当前批次上下文找到实例 |

**为什么要分两步安装。** v1.0.0 在 `init_model_worker()` 内先执行 `init_all_cuda_graphs()`，之后才走 `build_kv_cache()`。仅在 `UcmLayerWiseLinker.__init__` 安装 Hook 会错过 KDA 图内事件的捕获时机。启动时的类检查只在 Worker 进行，避免前端进程导入设备后端。

### 8.2 运行时补丁清单

| 拟放入的文件 | 对应 SGLang 类或函数 | 具体行为 |
|---|---|---|
| `unified_cache_linker_patch.py` | `Scheduler.run_batch`、实例调用的 `resolve_forward_inputs`、最外层 `model_worker.forward_batch_generation` | 限定 Prefill 请求范围，解析输入后建计划，进入 Forward 时激活上下文，退出时补发 Draft 并在 finally 中封闭计划。一次批次只建立一个计划 |
| 同上 | [UnifiedRadixCache.check_hicache_events](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4513) | 只扩展开启逐层卸载的 External Linker 分支。将原来的节点完成计数扩为两个计数，结果按相同顺序归约。保留原生预取检查，不新增逐层 collective |
| 同上 | Wrapper 的 `reset`、`close`、`release_request` | 请求结束只解除请求关联，不能等待慢写。仅 reset 和 close 排空任务。节点加锁、节点拆分、原生 `commit_completed_offloads` 均保留 |
| 新增 `layerwise_put_patch.py` | `KVLayer.store_mla`、`KDAAttnBackend.forward_extend`、`DeepseekV4AttnBackend.forward` | 集中安装第 5 节的三个 Hook，模型侧统一调用 Wrapper，不直接访问 Store |
| 同上，KDA 图内分支 | [BreakableCUDAGraphCapture.__exit__](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py#L454) | 仅在含 KDA 的目标 Prefill 图捕获成功后包装原图段回调，补齐末段通知。无需单独的 `layerwise_graph_patch.py`，不改 `capture_one`、`_begin_new_segment`、`_append_segment` 或 `replay` |
| 新增 `layerwise_source_patch.py` | FULL 与 SWA 实际分配器的 `_release_page_ids`、`MambaSlotAllocator.free` | 只包装当前 cache 使用的实例，原分配器继续处理分配和释放。延迟归还量按 FULL、窗口和状态各自单位统计 |
| 同上 | [UnifiedRadixCache 的 protected_size 系列方法](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_radix_cache.py#L4823) | 在 `full_protected_size`、`window_protected_size`、`mamba_protected_size` 中计入已从原持有者移除但尚未实际归还的资源。树锁覆盖的页不重复统计 |
| 同上 | [MambaComponent._try_alloc_mamba_slot](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L842)、`lease_checkpoint_state_slots` | 仅在启用提前预留时，用预留槽满足本次原生替换，批量租用过滤已预留请求。保留 `prepare_for_caching_req`、`donate_tracking_slot` 和 Ping-Pong 交换逻辑 |
| [ucm_direct_linker.py](../../../ucm/integration/sglang/ucm_direct_linker.py#L1375) | 直接修改已有 `UcmLayerWiseLinker`、`_SavePlan`、`_NodeAck` | 落实第 3、4 节的多池计划、事件依赖和复合回执。v0520 使用旧签名时在旧适配入口转换，避免破坏已有脚本 |

**直接复用的部分**包括原生参数解析、动态工厂、GET 的接口与计数器、`DevicePoolGroup`、树的节点锁与完成提交，UCM 的 Store 注册、块键、地址换算和 `UcmDirectStoreAdapter`。不改模型算子，不为每个模型创建一套 Linker，不给每个底层 Pool 重复安装写入 Hook。

### 8.3 建议落地顺序与验收

| 顺序 | 覆盖场景 | 通过条件 |
|---|---|---|
| 1. 打通基类与子类 | 同一请求分别选择 Direct 和 LayerWise，先用 GLM-5.2 Eager | Direct 仍按节点写。LayerWise 首个可写层的实际传输早于整次 Prefill 结束，节点入树不重复 PUT |
| 2. 多池和跨批次 | DeepSeek 分块 Prefill、窗口滑动、混合前缀命中、多 rank 分担写入 | Store 键、各层分片和回读内容与节点基线一致。慢写时下一步可以发射，旧物理页不会提前重用 |
| 3. KDA 快照 | GLM-5.3 Flash，分别覆盖有快照、无快照、分支快照、槽位紧张 | 只保存真实快照。记录 slot ID 和边界，确认 donation 交接，无额外状态拷贝，无覆盖或泄漏 |
| 4. 图与 Draft | 同一 BCG 图连续跑两批，关闭或开启支持的投机模式 | 开关逐层 PUT 前后图段数一致。事件不串批，KDA 图内能在下一层计算期间启动传输，打包层晚于 Draft 写入 |
| 5. 回执与回收 | 节点跨两个计划、计划未入树、某 rank 部分提交失败、请求取消和 reset | 一个节点一次确认。失败不产生可恢复的错误前缀。队列排空后无遗留锁、保护页或预留槽 |

### 8.4 KDA 的专项验收

在相同提示词、模型、batch 和 Store 下，对比 **A 按节点写、B 按图段发射后写、C 图内层事件写**。先确认实际进入 BCG 和实际提前保存的快照数。仅测默认 level 2 很可能只测到 DSA 的收益。B 和 C 使用相同的 DSA Hook、源页保护和写入范围，单独比较 KDA 事件策略。

| 检查项 | 观察什么 |
|---|---|
| 是否提前传输 | 对 L0～L2 在同一图段的样本，比较 L0 实际读源地址的时刻与 L2 完成时刻。C 有机会早于 L2，B 必须晚于 L2 |
| 事件是否串批 | 在后台消费 A 批事件前，连续 Replay 相同形状的 B、C 批。检查 A 的写入不依赖 B、C，快照内容与对应批次匹配 |
| 末段与空计划 | 核对 L44 有效时恰好提交一次，空计划不分配批次事件，原有 eager 回调次数不变 |
| 是否值得保留图内事件 | 对无快照批次也测开销。固定事件仍随图执行，即使没有实际 PUT。若 C 没带来可测收益，优先部署 B，并明确只实现跨段重叠 |

性能验收分别记录**首个 GPU 传输开始、最后一层计算完成、下一个 step 发射、最后一笔 PUT 完成**四个时刻，同时比较 TTFT、Prefill 吞吐和峰值在途页数。仅观察到 Python 提前入队不能证明实际传输与计算重叠。
