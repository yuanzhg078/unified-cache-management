# 启动 SGLang HiCache L3（ASUStore + PyNDS）

在 SGLang v1.0.1 的 Linux CUDA 容器内执行。NDS 采用直连模式。假设两个仓库已放在 `/workspace` 下。完成首次配置后，后续启动直接执行第 5 步。

## 1. 安装 PyNDS

```bash
cd /workspace/pynds_kv
bash install.sh --no-agent
```

## 2. 安装 UCM

```bash
cd /workspace/unified-cache-management
export PLATFORM=cuda
export BUILD_UCM_ASU=ON
export BUILD_UCM_PYNDS=ON
export PYNDS_ROOT=/workspace/pynds_kv
pip install -v -e . --no-build-isolation
```

## 3. 准备 PyNDS 配置文件

在容器的 `/workspace/pynds_kv` 下准备两个文件。若使用新克隆的仓库，请确认本地修改过的配置也已同步到容器。

### 3.1 连接配置 nds_config.conf

保留原文件的其他 SDK 参数，设置 `sceneMode = 0`。每条直连链路填写一行 `ip_config`，将下方占位符换成实际值。仅有 `local_ip_config` 无法建立直连。

```ini
sceneMode = 0
ip_config = <本机IP>, <存储端IP>, <服务端口>, <RoCE设备索引>, <RoCE端口>, <DPU编号>
```

### 3.2 槽位配置 nds_wrapper.conf

UCM 和 PyNDS 从 `nds_config.conf` 同目录读取 `nds_wrapper.conf`。如果根目录已有配置，直接编辑。以下命令只在缺少文件时复制模板。

```bash
cd /workspace/pynds_kv
test -f nds_wrapper.conf || cp vllm/NDS3.0/nds_wrapper.conf .
```

保留模板中的读写参数，按第 4 节添加或更新各 NSID 的 `value_size_kb_nsid<N>`。单独指定的值优先于全局 `value_size_mb` 或 `value_size_kb`。

## 4. 按模型配置命名空间

从存储端取得每个命名空间的实际 NSID 和 Value Size。下文编号仅为示例，切换模型时请使用各自的 YAML，并为不兼容的布局分配独立的命名空间。

| 配置文件 | 填写内容 | 示例 |
| --- | --- | --- |
| UCM YAML | 在 `kv_ns_ids` 下将物理池名映射到实际 NSID | `swa: 101` |
| PyNDS 的 `nds_wrapper.conf` | 用同一 NSID 指定对应的存储端槽位大小，单位为 KiB | `value_size_kb_nsid101=5850` |

### 4.1 DeepSeek-V4.1-Flash

使用 [ucm_dsv41_pynds.yaml](examples/ucm_dsv41_pynds.yaml)。主池只持有逻辑索引，配置下面五个物理池即可。

下表按 [DeepSeek-V4.1-Flash 官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 和 SGLang v1.0.1 源码计算。运行条件为 H20、TP8、EP8、PP1、默认 V4 KV 布局、`page_first`、每页 256 个 Token，未启用 MTP。

**原始页长**是 SGLang 在主机内存中为一页分配的字节数，已计入该池的物理层数和布局对齐。**NDS Value Size** 是一个 Key 对应的槽位大小，按整 KiB 向上取整。最后一列给出按整 KiB 配置的最小槽位，无需再乘层数或除以 TP 数。

| 物理池 | 示例 NSID | 物理层数 | 单层页长（KiB） | 原始页长（Bytes） | 原始页长（KiB） | NDS Value Size（KiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| swa | 11 | 40 | 146.25 | 5,990,400 | 5850 | **5850** |
| deepseek_v4_c1 | 12 | 1 | 146.25 | 149,760 | 146.25 | **147** |
| deepseek_v4_c1_indexer | 13 | 1 | 17 | 17,408 | 17 | **17** |
| deepseek_v4_c2 | 15 | 3 | 73.125 | 224,640 | 219.375 | **220** |
| deepseek_v4_c2_indexer | 16 | 3 | 8.5 | 26,112 | 25.5 | **26** |
| **五个池各一页合计** | | | | **6,408,320** | **6258.125** | **6260** |

- **原始页长（KiB）= 单层页长（KiB）× 物理层数**
- **原始页长（Bytes）= 单层页长（KiB）× 物理层数 × 1024**

以 SWA 为例，单层页长为 146.25 KiB，40 层合计为 `146.25 × 40 = 5850 KiB`，换算成字节为 `5850 × 1024 = 5,990,400 Bytes`。

每个命名空间的总容量还取决于要保留的页数。估算数据占用时，用该池的 Value Size 乘以要保留的对象数。SWA 按窗口保存，实际对象数可能与 C1、C2 不同。

在 `/workspace/pynds_kv/nds_wrapper.conf` 中按 NSID 配置。下列编号与 [UCM 示例 YAML](examples/ucm_dsv41_pynds.yaml) 一致。若存储端分配了其他编号，同步修改 YAML 中的 `kv_ns_ids` 和下面各行等号左侧的数字。

```ini
value_size_kb_nsid11=5850
value_size_kb_nsid12=147
value_size_kb_nsid13=17
value_size_kb_nsid15=220
value_size_kb_nsid16=26
```

以上为源码推算值，尚未在目标盘框验证。启动后逐池比对日志 `PyNDS pool=... nsid=... page_bytes=...` 与表中的原始字节数，并确认 Wrapper 的槽位大小与存储端一致。

**读写粒度需单独核对。** 当前 Wrapper 配置沿用 128 KiB 读写粒度，五个槽位均未按该粒度对齐。PyNDS 可能告警，部分盘框可能出现写后查询未命中或读错误 1842。请按盘框支持的粒度设置 `read_batch_size_kb` 和 `write_batch_size_kb`，并验证写入、查询和回读。

### 4.2 GLM-5.3

直接使用 [ucm_glm53_pynds.yaml](examples/ucm_glm53_pynds.yaml)。该配置适用于 KV 主池和 Indexer 独立的布局，示例 NSID 分别为 1 和 2。请按存储端实际分配的编号同步修改 YAML 和 `nds_wrapper.conf`。

下表按 [GLM-5.3 官方模型配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) 和 SGLang v1.0.1 源码推算。适用条件为 H20/H100、TP8、PP1、DCP1、`page_first`、每页 64 个 Token、`flashmla_kv` 后端和 `fp8_e4m3` KV 缓存。主模型有 78 层，紧凑布局中只有 21 个 `full` 层独立保存 Indexer。每个位置的 KV 占 656 字节，FP8 Indexer 含缩放因子占 132 字节。

| 布局 | 物理池 | 示例 NSID | 物理层数 | 单层页长（KiB） | 原始页长（Bytes） | 原始页长（KiB） | NDS Value Size（KiB） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无 MTP | kv | 1 | 78 | 41 | 3,274,752 | 3198 | **3198** |
| 无 MTP | indexer | 2 | 21 | 8.25 | 177,408 | 173.25 | **174** |
| 两池各打包一层 MTP | kv | 1 | 79 | 41 | 3,316,736 | 3239 | **3239** |
| 两池各打包一层 MTP | indexer | 2 | 22 | 8.25 | 185,856 | 181.5 | **182** |

在 `/workspace/pynds_kv/nds_wrapper.conf` 的 DeepSeek 配置下方找到 GLM-5.3 注释块。**只取消对应布局的两行注释**，同步核对存储端的 NSID 和 Value Size。当前 GLM 启动指南启用了 EAGLE，只有确认两个池各打包一层草稿数据时才选第二组。

这些数值尚未在目标设备验证。启动时用 `PyNDS pool=... nsid=... page_bytes=...` 核对原始页长。若使用其他 KV 布局、独立草稿池或拆分主池，请按实际注册的组件重新配置。与 DeepSeek 一样，需确认盘框支持对应的槽位大小和读写粒度。

## 5. 启动服务

### 5.1 DeepSeek-V4.1-Flash（单机 8 卡）

将 `MODEL_PATH` 改为容器内的模型权重目录。

```bash
cd /workspace/unified-cache-management
export MODEL_PATH=/home/models/DeepSeek-V4.1-Flash
bash examples/start_dsv41_hicache.sh
```

[启动脚本](examples/start_dsv41_hicache.sh) 自动设置动态库路径并加载同目录的 YAML。服务默认监听 `141.111.65.134:30002`。如果容器无法绑定此地址，启动前请通过 `HOST` 和 `PORT` 指定可用的监听地址和端口。

### 5.2 GLM-5.3 或其他模型

保留模型原有的推理参数，参考 [GLM-5.3 启动指南](docs/docs-site/docs/zh/user-guide/model-tour/sglang/glm/glm-5.3.md) 的 HiCache 命令。启动前设置动态库路径和 UCM 开关。

```bash
export LD_LIBRARY_PATH=/workspace/pynds_kv/vllm/NDS_bin:${LD_LIBRARY_PATH:-}
export ENABLE_UCM_PATCH=1
```

在启动命令中使用 `--enable-hierarchical-cache`、`--hicache-mem-layout page_first` 和 `--hicache-storage-backend dynamic`。将 `--hicache-storage-backend-extra-config` 的值替换为以下 JSON，作为一个参数传入。

```json
{
  "backend_name": "unifiedcache",
  "module_path": "ucm.integration.sglang.unifiedcache_store",
  "class_name": "UnifiedCacheStore",
  "interface_v1": 1,
  "kv_connector_extra_config": {
    "UCM_CONFIG_FILE": "/workspace/unified-cache-management/examples/ucm_glm53_pynds.yaml"
  }
}
```
