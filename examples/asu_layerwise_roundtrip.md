# ASU 逐层 GET 测试

[asu_layerwise_roundtrip.py](asu_layerwise_roundtrip.py) 在单机上运行。它按模型的缓存布局构造 GPU 数据，直接调用 UCM 的 ASU Store，无需模型权重、推理服务或模拟 Forward。

**默认由 GPU 0 单卡读写。** 传入 `--gpus` 时，列表中的第一张卡负责 PUT，所有卡（包括写入卡）并发读取同一批完整数据。测试衡量多个读者争用同一存储后端时的供数能力。真实 TP 部署可能按 rank 分片或广播，不能把这里的结果直接当成 TP8 推理耗时。

## 快速开始

从仓库根目录执行。`--dry-run` 只需要 Python 3.10+、NumPy 和 PyYAML，检查配置、布局和预计显存，不访问 GPU 或 ASU。实际运行还需要 CUDA PyTorch、可导入的当前 UCM 包和包含 ASU 的原生 Pipeline Store。

```bash
# 先核对读写卡号、后端、页数和每卡缓冲区大小
python examples/asu_layerwise_roundtrip.py --model glm52 --pages 64 \
  --gpus 0,1,2,3,4,5,6,7 --dry-run

# 单卡基线
python examples/asu_layerwise_roundtrip.py --model glm52 --pages 64 \
  --device 0 --warmup 2 --repeat 10 --json output/glm52-1gpu.json

# GPU 0 写入，GPU 0～7 每轮一起读
python examples/asu_layerwise_roundtrip.py --model glm52 --pages 64 \
  --gpus 0,1,2,3,4,5,6,7 --warmup 2 --repeat 10 --json output/glm52-8gpu.json
```

**先看启动输出中的 backend。** 随仓库提供的 [公共 YAML](ucm_asu_sglang.yaml) 默认使用 `fake` 文件传输。它适合验证流程，测到的速度受文件系统缓存影响。测真实 ASU 时，给上面命令加 `--config /path/to/asu-test.yaml`，检查输出与部署配置一致。

- 配置文件优先级为 `--config`、`UCM_CONFIG_FILE` 环境变量、公共 YAML。需要一个 `UcmPipelineStore`，并设置 `store_pipeline: "ASU"`。
- 仅当公共 YAML 使用 fake 且保留示例的命名空间映射时，脚本才按模型自动选择示例映射，不修改文件。自定义 YAML 请启用对应模型的 `kv_ns_ids`，各进程必须能访问同一份数据。fake 需要共享、可写的 `asu_fake_backend_path`，且 `asu_fake_backend_complete_immediately` 必须为 false。
- 每次启动都用新键向测试命名空间写入数据。脚本不主动删除测试对象，反复运行前检查容量。八张卡共用一份远端数据，每张卡各自分配一份工作缓冲区和一份校验副本。
- GPU 编号按当前进程可见的 CUDA 设备解释。要让 GPU 3 写入，可以传 `--gpus 3,0,1,2,4,5,6,7`。`--gpus` 与 `--device` 互斥。

## 三个模型使用相同的前缀长度

页长来自[缓存布局网页](../docs/source/_static/sglang_cache_layers.html)的 CUDA 示例。下表按每个读者恢复 4096 个 token 计算。`--draft` 只改变传输布局，不运行草稿模型。

| 模型 | 参数 | 页长 | 读取范围 | 加上 `--draft` |
|---|---|---:|---|---|
| GLM-5.2 | `--model glm52 --pages 64` | 64 | 78 层 DSA 的 KV 和 Indexer | L0 打包 NextN |
| GLM-5.3 Flash | `--model glm53 --pages 16` | 256 | 11 层 DSA 全部前缀页，34 层 KDA 各取末端快照，按 TP8 单 rank 大小 | L43 打包 MTP，见[布局说明](../docs/source/developer-guide/sglang_ucm_glm53_flash_linker.md) |
| DeepSeek V4.1 Flash | `--model v41 --pages 16` | 256 | 40 层 SWA 各取最后一页，L20 的 C1 和 L2、L8、L14 的 C2 取全部前缀页 | L0～L2 打包 DSpark SWA |

```bash
python examples/asu_layerwise_roundtrip.py --model glm53 --draft --pages 16 \
  --gpus 0,1,2,3,4,5,6,7 --warmup 2 --repeat 10 --json output/glm53-8gpu.json

python examples/asu_layerwise_roundtrip.py --model v41 --draft --pages 16 \
  --gpus 0,1,2,3,4,5,6,7 --warmup 2 --repeat 10 --json output/v41-8gpu.json
```

默认使用 16 页，不打包 Draft，预热 1 轮、正式测量 3 轮。多卡每个同步阶段默认超时 600 秒，可用 `--timeout` 调整。它不改变 ASU 自身的任务超时。

## 每轮怎样同步

1. 每张卡独立启动一个进程，用同一组键和相同的数据生成规则注册本卡缓冲区。只有首卡逐层 PUT，并等待写入完成。
2. 每轮所有卡先清空接收区并同步 CUDA。主进程收齐就绪信号后，向各进程发送同一个主机单调时钟目标时间。预热和正式轮次都同步。
3. 到时各卡独立准备 GET、异步提交并按模型层序回收。某层涉及多个 Store 时，等所有句柄返回才记该层就绪。不同卡之间没有逐层屏障。
4. 每轮逐字节校验全部缓冲区。校验、清空和等待统一起跑的时间不计入 GET。任一进程失败则整次测试失败。预热结果不参加统计。

## 怎么读结果

先看末尾的汇总表。每张卡各有一行，`ALL` 表示假设计算每层都要等所有卡的数据到齐。再从每卡逐层表查看较慢的层和对应的 Store。

| 输出 | 含义 |
|---|---|
| `ready_ms` | 从本卡开始准备 GET 到主机按序确认该层就绪的累计时间，含提交和回收开销 |
| `delta_ms` | 当前层与前一层的就绪时间差。L0 没有前一层，显示为 `-` |
| `L0_ms` / `total_ms` | 首层、末层就绪耗时的中位数 |
| `median_min_ms/layer` | 每轮单独计算完全掩盖门槛，再取中位数 |
| `worst_min_ms/layer` | 所有正式轮次中最高的门槛 |
| `start_skew_ms` / `submit_skew_ms` | 当轮各卡开始准备 GET、开始提交首层的最大时间差。偏差大时，先排查 CPU 调度及准备耗时 |
| `critical_layer` / `last_gpu` | 限制当轮整组门槛的层号，以及该层最后就绪的 GPU。JSON 的 `last_gpu` 数组保留每层的卡号 |

### 完全掩盖门槛

假设 L0 就绪后立即开始计算，每层计算耗时固定为 C。第 i 层数据必须在 L0 就绪后的 i × C 时间内到达。因此，单轮所需的最小 C 为

```text
C_min = max((ready_ms[i] - ready_ms[0]) / i)    i = 1 … 最后一层
```

例如，三层依次在 5、6、9 ms 就绪。L1 要求 C 至少为 1 ms，L2 要求 C 至少为 2 ms，因此门槛为 **2 ms/层**。首层等待的 5 ms 单独报告。该门槛假设计算不会拖慢 GET，不能代替实际推理的掩盖率。

计算 `ALL` 时，每轮先将各卡时间对齐到最早的 GET 起点，对每一层取所有卡中最晚的就绪时间，再代入相同公式。不同层的最慢卡可以不同。由于整组 L0 也要等最慢卡，`ALL` 和最大的单卡门槛可能不同。

### 查看某张卡的原始数据

多卡 JSON 中，`devices` 按 GPU 编号保存各卡的 `summary` 和 `runs`，`all_ready` 保存整组结果。单卡 JSON 沿用顶层的 `summary` 和 `runs`。每个数组下标对应从 0 开始的逻辑层号。各层时间差先按轮计算再取中位数。

```bash
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("output/glm52-8gpu.json").read_text())
gpu = data["devices"]["3"]
first = gpu["runs"][0]
print("GPU 3 首轮门槛 (ms/层)", first["min_compute_ms"])
print("GPU 3 首轮限制层", first["critical_layer"])
print("GPU 3 首轮逐层间隔 (ms)", first["delta_ms"])
print("整组最差轮次门槛 (ms/层)", data["all_ready"]["summary"]["worst_min_compute_ms"])
PY
```
