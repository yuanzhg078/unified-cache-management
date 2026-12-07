# SGLang UCM LayerWise PUT 执行与收尾

UCM 在 Prefill 前建立保存计划，在 Forward 中逐层提交 KV 写入。每个 `_SavePlan` 有一个 `Future[bool]`，即 `plan.completion`。节点 ACK 读取这个 Future 的成功或失败结果，源页回收只检查它是否已经结算。

## 1. Prefill 前创建计划

Scheduler 解析本轮 Forward 的输入后，`prepare_layerwise_save()` 选出需要保存的完整 KV 页，构造 `PoolTransfer`，再调用 `begin_layerwise_save()`。

| 结构或变量 | 用途 |
| --- | --- |
| `_ForwardSave.save_index` | 保存当前 Forward 的计划编号。`None` 表示尚未规划，`-1` 表示本轮无需保存，非负值用于访问 `save_plans[save_index]` |
| `_SavePlan.transfers`、`page_ids` | 保存待写入的数据描述和需要保护的物理页 ID |
| `plan.completion` | 保存整个批次的结果。一个计划可以覆盖多个请求的多个页，计划里的页共用这一个 Future |
| `_page_receipts[page_id] = (key, completion)` | 登记每个物理页的内容 key 和批次回执，供后续节点 offload 查询 |
| `_pinned_pages`、`_deferred_free` | 前者记录受保护的源页。SGLang 提前请求释放时，后者记录需要延迟归还给 allocator 的页 |

[Scheduler 的保存计划准备](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L27) · [Linker 的计划创建](../../../ucm/integration/sglang/ucm_direct_linker.py#L1225)

## 2. Forward 中逐层提交并结算批次

1. TP worker 进入 Forward 时，将 `saver.consumer_index` 设为本轮 `save_index`。每层调用原 KV setter 提交写入后，UCM 的包装函数调用 `save_layer(layer_id)`。
2. `_enqueue_save_layer()` 将层号加入 `plan.queued_layers`，增加 `plan.pending_layer_count`，并将 `_LayerPut` 放入 `_offload_queue`。该对象携带 `save_index`、`layer_id` 和写入 rank 记录的 `ready_event`。
3. 写入 rank 的 `_offload_thread` 根据 `ready_event` 建立 KV 写入依赖，向 Store 提交本层任务，再把工作项、任务句柄和提交状态放入 `put_wait_queue`。等待线程调用 `adapter.wait(tasks)`，随后用 `_finish_save_layer()` 更新 `plan.failed`，并将 `pending_layer_count` 减一。提交失败且没有待回收任务时直接登记层失败。非写入 rank 只登记本地层完成。
4. Forward 退出时，TP worker 清除 saver 绑定，Scheduler 调用 `finish_forward()` 写入 `plan.forward_success`。当 Forward 有结果且 `pending_layer_count == 0` 时，`_save_result()` 才能结算，`plan.settled` 保证只结算一次。

`plan.completion` 得到 `True` 需要同时满足三个条件。Forward 成功，`queued_layers == _save_layers`，且 `plan.failed` 为假。任何一项不满足都以 `False` 结算。

[逐层入队与批次结算](../../../ucm/integration/sglang/ucm_direct_linker.py#L1280) · [Store 等待线程](../../../ucm/integration/sglang/ucm_direct_linker.py#L1431)

## 3. 节点 offload 登记 ACK

SGLang 建立 RadixTree 节点后，按节点调用 `offload()`。UCM 逐页按 `page_id` 查 `_page_receipts`，核对 `key`，并用 `matched` 统计匹配页数。

| 页回执的匹配情况 | `offload()` 的处理 |
| --- | --- |
| 一页都没匹配 | 调用父类的 `offload()`，提交普通节点 PUT |
| 所有页都指向同一个 Future | 向 `_offload_queue` 放入一个 `_NodeAck(receipt)`，返回 `True` 表示已接收本次节点 offload |
| 只有部分页匹配，或页指向不同的 Future | 返回 `False`，本次节点 offload 不入队，SGLang 释放本次取得的节点锁 |

例如，节点包含三个页，三个页都指向计划 A 的 `plan.completion`。UCM 查三次页映射，只入队一个 `_NodeAck`，等待一个批次结果。入队时 Future 可以还没结算。逐层 worker 将 `_NodeAck` 和普通 PUT 的 `_PendingOffload` 按提交顺序放入同一个 `in_flight` 队列。逐层回执排到队首且 `receipt.done()` 后，worker 将 `receipt.result()` 发布到 `_offload_results`。

[逐层卸载线程](../../../ucm/integration/sglang/ucm_direct_linker.py#L1319)

## 4. Scheduler 汇总节点结果并回收源页

`_check_hicache_events()` 将本 rank 完成的 GET 数、节点 offload 数和保存计划数放到同一个张量，通过 SGLang 的 `_all_reduce_attn_groups(..., MIN)` 得到 `load_count`、`offload_count` 和 `save_count`。其中 `num_completed_saves()` 只统计从队首开始连续满足 `completion.done()` 的计划。若 rank 0 有三个连续完成的计划、rank 1 有一个，共同可收尾的计划数就是一个。

| 收尾动作 | 判断依据 | 收尾行为 |
| --- | --- | --- |
| 节点 ACK | `offload_count` 对齐共同完成的节点数。存在已完成节点时，再对节点的 `successes` 取一次跨 rank `MIN` | 所有 rank 成功才标记节点已写入外部缓存。处理 ACK 后释放节点锁 |
| 源页回收 | `save_count` 对齐共同完成的保存计划数，成功和失败均计为已完成 | `commit_completed_saves(save_count)` 移除对应计划并解除 pin。属于 `_deferred_free` 的页还给 allocator |

仍由缓存树持有的源页只解除 pin。对应的 `_page_receipts` 记录会保留到物理页实际释放，由 `filter_free_pages()` 清理。普通 DirectLinker 已经同步 GET 和节点 offload 的完成数。LayerWise PUT 在同一次归约里加入 `save_count`，用于源页回收。

[事件轮询与跨 rank 归约](../../../ucm/integration/sglang/patch/v0520/layerwise_put_patch.py#L69) · [源页回收](../../../ucm/integration/sglang/ucm_direct_linker.py#L1458)

更多实现细节见 [SGLang UCM LayerWise PUT 设计](sglang_ucm_layerwise_put_design.md)。
