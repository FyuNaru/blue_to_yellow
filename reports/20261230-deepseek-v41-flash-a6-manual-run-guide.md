# DeepSeek-V4.1-Flash 8 卡手动运行操作手册（A6 / A5 通用）

> 日期：2026-12-30  
> 目标：在 A6 服务器上从零手动完成 **DeepSeek-V4.1-Flash 8P** 的环境检查、代码与数据准备、**模拟数据 + Profiling 采集** 以及 **真实 COCO+LLaVA 图文数据长跑精度验证**，便于与 A5 基线同配置横向对比。

---

## Step 0：跑前环境自检（必做）

登录目标服务器后，先确认 8 张卡、驱动、CANN、磁盘与基础组件状态：

```bash
# 1. 检查 8 张 NPU 卡是否全部 OK 且空闲
npu-smi info

# 2. 检查驱动与宿主机 CANN 版本
cat /usr/local/Ascend/driver/version.info
ls -la /usr/local/Ascend/

# 3. 检查本地磁盘与共享盘余量（Profiling 和日志不要往快满的分区写）
df -h

# 4. 如果直接用已有容器或宿主机 Python，检查核心依赖版本
python3 -c "import torch, torch_npu, transformers; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'transformers:', transformers.__version__, 'npu_count:', torch.npu.device_count())"
which ninja || echo "缺少 ninja"
python3 -c "import mindspeed_ops; print('mindspeed_ops OK')" 2>/dev/null || echo "未安装 mindspeed_ops"
```

---

## Step 1：创建工作目录与准备代码仓

建议把工作目录统一放在空间充足的目录（下面以 `WORKDIR=/home/w00857719/dsv41_flash_8p` 为例，按需替换）：

```bash
export WORKDIR=/home/w00857719/dsv41_flash_8p
mkdir -p "$WORKDIR"/{logs,profiles,mock_data}
cd "$WORKDIR"

# 1. 拉取 FSDPTurbo（若内网已有镜像/拷贝，直接放到 $WORKDIR/FSDPTurbo 即可）
git clone https://gitcode.com/Ascend/FSDPTurbo.git
cd "$WORKDIR/FSDPTurbo"
git log -n 3 --oneline

# 2. 拉取 MindSpeed-Ops（为 inplace_rope / partial_rope 的 triton 融合算子提供依赖）
cd "$WORKDIR"
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git
```

> **CANN 版本与 `FSDPTurbo` 分支对应关系**：
> - **CANN 9.3.0**：直接用 `FSDPTurbo` 最新 `main` 分支，所有 `ascendc` / `triton` 融合算子默认全开。
> - **CANN 9.2.x（如 9.2.1 / 9.2.2）**：`FSDPTurbo` 在 commit `0c7545e`（PR `!429`）升级了 9.3.0 接口；若在 9.2.x 上跑，可选择切回 `0c7545e` 之前版本（如 `git checkout 38620a0`），或在 Step 4 的 YAML 中将不兼容算子回退为 `eager`。

---

## Step 2：准备运行容器与依赖（若直接在宿主机环境运行可跳过建容器）

若使用 Docker 镜像运行，请将**工作目录、数据集目录、分词器/权重目录、驱动**全部挂载进容器：

```bash
IMAGE="<替换为你机器上的A6镜像名:tag>"
DATA_HOST_DIR="<替换为宿主机coco数据目录，如 /data/coco>"
WEIGHT_HOST_DIR="<替换为宿主机分词器/权重目录，如 /data/DeepSeek-V4.1-Flash-1214>"

docker run -d --name w00857719_dsv41_8p \
  --net=host --ipc=host --privileged --shm-size=128g \
  -v "$WORKDIR":"$WORKDIR" \
  -v "$DATA_HOST_DIR":"$DATA_HOST_DIR":ro \
  -v "$WEIGHT_HOST_DIR":"$WEIGHT_HOST_DIR":ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -w "$WORKDIR/FSDPTurbo" \
  --entrypoint /bin/bash \
  "$IMAGE" \
  -c "sleep infinity"

# 若容器内缺少 ninja 且宿主机有，直接拷入容器（避免离线 pip 安装失败）
[ -f /usr/local/bin/ninja ] && docker cp /usr/local/bin/ninja w00857719_dsv41_8p:/usr/local/bin/ninja

# 进入容器安装 MindSpeed-Ops（必须指定 TMPDIR=/tmp，避免镜像内失效的 TMPDIR 导致打包报错）
docker exec -it w00857719_dsv41_8p bash -c "
  export TMPDIR=/tmp
  pip install -e $WORKDIR/MindSpeed-Ops --no-build-isolation --no-deps
  python3 -c 'import torch, torch_npu, mindspeed_ops; print(\"READY, npu_count=\", torch.npu.device_count())'
"
```

---

## Step 3：准备分词器、模拟数据与真实 COCO 数据集

### 3.1 检查分词器目录
确保 `WEIGHT_HOST_DIR` 下包含 `tokenizer.json` 和 `tokenizer_config.json`：
```bash
ls -lh "$WEIGHT_HOST_DIR"/tokenizer*.json
```

### 3.2 生成模拟图文数据（用于 8 卡 Profiling 对比）
在容器内（或目标 Python 环境）执行，生成 128 条「2 张 512×512 图 + 2048 文本」模拟数据：
```bash
export WORKDIR=/home/w00857719/dsv41_flash_8p
export TOKENIZER_DIR="<替换为你的分词器目录>"

cd "$WORKDIR/FSDPTurbo/examples/deepseek_v41/data_process"
python3 generate_mock_data_for_vlmodel.py \
  --output_dir "$WORKDIR/mock_data" \
  --num_samples 128 \
  --num_images_per_sample 2 \
  --image_size 512 \
  --text_length 2048 \
  --tokenizer_path "$TOKENIZER_DIR"

# 确认生成的 .jsonl 文件路径
ls -lh "$WORKDIR/mock_data"/*.jsonl
```
*(若脚本参数名随版本略有调整，先运行 `python3 generate_mock_data_for_vlmodel.py -h` 核对参数。)*

### 3.3 处理并校验真实 COCO+LLaVA 图文数据（用于长跑精度验证）
进入能看到 `coco/` 目录的路径执行：
```bash
# 1. 自动定位 train2017 绝对路径
TRAIN_DIR=$(find "$(pwd)/coco" -maxdepth 3 -type d -name train2017 | head -n 1)
echo "找到图片目录: $TRAIN_DIR"
echo "图片数量: $(ls -1 "$TRAIN_DIR" | wc -l) (正常应约 118287)"

# 2. 将相对路径前缀替换为本机绝对路径（若原前缀不是 COCO2017/train2017/，请先用 head -c 300 查看并替换）
sed "s|\"COCO2017/train2017/|\"${TRAIN_DIR}/|g" \
  "$(pwd)/coco/mllm_format_llava_instruct_data.json" \
  > "$(pwd)/coco/mllm_format_llava_local.json"

# 3. 10 秒抽检校验
python3 - << 'EOF'
import json, os
from PIL import Image

p = os.path.abspath("coco/mllm_format_llava_local.json")
with open(p, "r", encoding="utf-8") as f:
    data = json.load(f)

print("生成的 JSON 路径:", p)
print("总样本数:", len(data), "(正常应为 157712)")
print("第 1 条图片路径:", data[0]["images"])

missing, broken = 0, 0
for item in data[:100]:
    for img in item["images"]:
        if not os.path.isfile(img):
            missing += 1
        else:
            try:
                with Image.open(img) as im:
                    im.verify()
            except Exception:
                broken += 1

print(f"前 100 条抽检 -> 缺失: {missing}, 损坏: {broken}")
assert missing == 0 and broken == 0, "有缺失或损坏图片！"
print("✅ 数据集校验通过！")
EOF
```

---

## Step 4：准备两套 YAML 配置文件

以仓内 `examples/deepseek_v41/config_A5.yaml` 为底板复制两份，分别用于 **Profiling 采集** 和 **真实数据长跑精度**：

```bash
cd "$WORKDIR"
cp "$WORKDIR/FSDPTurbo/examples/deepseek_v41/config_A5.yaml" "$WORKDIR/config_8p_mock_prof.yaml"
cp "$WORKDIR/FSDPTurbo/examples/deepseek_v41/config_A5.yaml" "$WORKDIR/config_8p_coco_longrun.yaml"
```

### 4.1 修改 `config_8p_mock_prof.yaml`（模拟数据 + 8 卡 Profiling）
重点修改以下字段（其他并行度 `FSDP=8, EP=8, VP=8` 与模型结构 `config_8p_A5.json` 保持与 A5 完全一致）：
```yaml
model:
  model_name_or_path: "<替换为你的分词器目录>"
  config_path: "./examples/deepseek_v41/model_config/config_8p_A5.json"
  tokenizer_name_or_path: "<替换为你的分词器目录>"

run:
  seed: 42
  max_steps: 10
  profile:
    enabled: true
    skip_first: 5
    wait_steps: 1
    warmup_steps: 1
    active_steps: 1
    repeat: 1
    output_dir: "/home/w00857719/dsv41_flash_8p/profiles/a6_8p_mock"

data:
  dataset_path: "/home/w00857719/dsv41_flash_8p/mock_data/<替换为3.2生成的jsonl文件名>"
  is_multimodal: true
  shuffle: false

distributed:
  ep_plan:
    fixed_router: true     # Profiling 时保持 true，确保专家负载均衡
```

### 4.2 修改 `config_8p_coco_longrun.yaml`（真实 COCO 图文长跑精度）
```yaml
model:
  model_name_or_path: "<替换为你的分词器目录>"
  config_path: "./examples/deepseek_v41/model_config/config_8p_A5.json"
  tokenizer_name_or_path: "<替换为你的分词器目录>"

run:
  seed: 42
  max_steps: 10            # 首次烟雾跑 10 步；验通后改成 500 或 1000 步正式长跑
  profile:
    enabled: false         # 长跑精度务必关闭 Profiling

data:
  dataset_path: "<替换为3.3生成的 mllm_format_llava_local.json 绝对路径>"
  is_multimodal: true
  shuffle: false           # 固定样本顺序，方便与 A5 逐步对齐 Loss

distributed:
  ep_plan:
    fixed_router: false    # 跑真实精度 / 对比 Loss 时必须设为 false
```

### 4.3 （可选）若遇到算子版本不兼容时的回退改法
- **CANN 9.3.0 + 已装 `MindSpeed-Ops`**：无需改 `ops:`，全部保持默认融合算子。
- **若未装 `MindSpeed-Ops`**（报 `No module named 'mindspeed_ops'`）：将 `ops.inplace_rope` 和 `ops.partial_rope` 改为 `eager`。
- **若是 CANN 9.2.x**（报 `mhc_pre_sinkhorn` 9 参/10 参错或 `quant_lightning_indexer_metadata` 17 参/18 参错）：将 `mhc_pre_sinkhorn_premix`、`mhc_post`、`quant_lightning_indexer_v2`、`quant_sparse_lightning_indexer`、`compressor`、`sparse_flash_mla` 改为 `eager`（或将 `FSDPTurbo` 切回 `38620a0` 之前）。

---

## Step 5：编写启动脚本并启动 8 卡训练

创建统一启动脚本 `$WORKDIR/launch_8p.sh`：

```bash
cat > "$WORKDIR/launch_8p.sh" << 'EOF'
#!/bin/bash
set -euo pipefail

CONFIG_YAML="${1:?Usage: bash launch_8p.sh <config_yaml> <log_name>}"
LOG_NAME="${2:-train_8p}"
WORKDIR="/home/w00857719/dsv41_flash_8p"

export TMPDIR=/tmp
export HCCL_CONNECT_TIMEOUT=1200
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

# 加载 CANN 环境（如镜像已自动配置可跳过，或替换为本机实际 CANN 路径）
[ -f /usr/local/Ascend/cann/set_env.sh ] && source /usr/local/Ascend/cann/set_env.sh || true

cd "$WORKDIR/FSDPTurbo"
mkdir -p "$WORKDIR/logs"

torchrun \
  --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=29508 \
  examples/deepseek_v41/train.py \
  --config "$CONFIG_YAML" \
  2>&1 | tee "$WORKDIR/logs/${LOG_NAME}.log"
EOF
chmod +x "$WORKDIR/launch_8p.sh"
```

### 启动命令

```bash
# 1. 先跑「模拟数据 + 8 卡 Profiling」（10 步）
# 若在容器内跑：
docker exec -it w00857719_dsv41_8p bash /home/w00857719/dsv41_flash_8p/launch_8p.sh \
  /home/w00857719/dsv41_flash_8p/config_8p_mock_prof.yaml a6_8p_mock_prof

# 2. 再跑「真实 COCO 图文数据 10 步烟雾验证」（通过后改 max_steps 正式长跑）
docker exec -it w00857719_dsv41_8p bash /home/w00857719/dsv41_flash_8p/launch_8p.sh \
  /home/w00857719/dsv41_flash_8p/config_8p_coco_longrun.yaml a6_8p_coco_10step
```
*(如果 A6 机器直接宿主机运行，去掉前面的 `docker exec -it w00857719_dsv41_8p`；如果装有 `q` 排队工具，在最前面加上 `q --no-wait -n <你的工号>`。)*

---

## Step 6：监控进度、验收标准与 A5 基线对照

### 6.1 实时查看日志与 NPU 负载
```bash
# 实时看 Loss / 单步耗时 / 显存
tail -f /home/w00857719/dsv41_flash_8p/logs/a6_8p_mock_prof.log

# 另开终端看 8 卡算力利用率与显存占用
watch -n 2 npu-smi info
```

### 6.2 检查 Profiling 是否采集并解析成功
```bash
ls -la /home/w00857719/dsv41_flash_8p/profiles/a6_8p_mock/
# 正常会在子目录中看到 ASCEND_PROFILER_OUTPUT/ 以及 analyse.done、step_trace_time.csv、kernel_details.csv、trace_view.json
find /home/w00857719/dsv41_flash_8p/profiles/a6_8p_mock/ -maxdepth 4 -name "step_trace_time.csv" -o -name "analyse.done"
```

### 6.3 与 A5 基线横向对照参考（10 步）

| 场景 | A5 实测稳态单步耗时 | A5 峰值显存 | A5 Loss 趋势 | 验收要点 |
| :--- | :--- | :--- | :--- | :--- |
| **模拟数据 + 融合算子 + Profiling** | `0.685 ~ 0.705 s/step` | `46.49 GB` | `12.4 → ~0.1` | 10 步无报错退出，产出 `step_trace_time.csv` 与 `trace_view.json` |
| **模拟数据 + 8 算子 `eager` 回退** | `0.75 ~ 0.83 s/step` | `60.68 GB` | `12.44 → 0.13` | 同上（用于无 9.3.0 算子时对照） |
| **真实 COCO 图文数据（10 步）** | `0.46 ~ 0.60 s/step` | `27.02 GB` | `12.09 → 8.94` | 无图片读取/解码错，Loss 稳步下降、Grad Norm 正常 |

---

## Step 7：常见报错速查（A5 实踩排雷）

| 报错关键词 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `RuntimeError: Ninja is required` | 容器内缺少 `ninja` 编译工具 | `docker cp /usr/local/bin/ninja <容器>:/usr/local/bin/ninja` |
| `unable to make temporary file`（Triton / pip 打包） | 镜像内置了失效的 `TMPDIR` | 启动脚本里加 `export TMPDIR=/tmp` |
| `mhc_pre_sinkhorn` 参数个数错误（9 vs 10） | CANN 版本（9.2.x）低于 `FSDPTurbo`（9.3.0 接口） | 升级 CANN 9.3.0，或在 YAML 中按 4.3 回退 `eager` |
| `No module named 'mindspeed_ops'` | 未安装 `MindSpeed-Ops` | 执行 Step 2 中的 `pip install -e ./MindSpeed-Ops --no-build-isolation --no-deps` |
| `FileNotFoundError: .../train2017/xxx.jpg` | JSON 中图片路径与本机/容器内路径不一致 | 重新执行 Step 3.3 的 `sed` 路径替换，并确认容器已 `-v` 挂载 |
| `RunAicpuIndOpThreadInit` / `errorCode=0x2a` | 宿主机驱动版本过低，不支持当前 CANN 9.3.0 | 升级驱动或切回与驱动匹配的 CANN 版本 |
