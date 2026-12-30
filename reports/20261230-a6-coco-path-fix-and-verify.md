# A6 服务器 COCO+LLaVA 数据集路径替换与可用性校验命令

> 日期：2026-12-30  
> 适用场景：已将 `coco/mllm_format_llava_instruct_data.json`（内部图片路径前缀为 `COCO2017/train2017/`）与 `train2017/` 图片目录上传到新服务器后，一键生成绝对路径 JSON、校验完整性并接入 `FSDPTurbo` 训练配置。

---

## 一、一键替换绝对路径并校验数据集

在能看到 `coco/` 目录的路径下直接执行：

```bash
# 1. 自动定位本机 train2017 的真实绝对路径
TRAIN_DIR=$(find "$(pwd)/coco" -maxdepth 3 -type d -name train2017 | head -n 1)
echo "找到图片目录: $TRAIN_DIR"
echo "图片数量: $(ls -1 "$TRAIN_DIR" | wc -l) (正常应约 118287)"

# 2. 将 JSON 中的 "COCO2017/train2017/ 替换为本机真实绝对路径
sed "s|\"COCO2017/train2017/|\"${TRAIN_DIR}/|g" \
  "$(pwd)/coco/mllm_format_llava_instruct_data.json" \
  > "$(pwd)/coco/mllm_format_llava_local.json"

# 3. 校验总条数 + 抽检前 100 张图片是否存在且可正常解码
python3 - << EOF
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
print("✅ 校验全部通过！把上面的 JSON 路径填进 YAML 的 data.dataset_path 即可！")
EOF
```

### 预期通过标准
- `图片数量`：`118287`
- `总样本数`：`157712`
- `缺失: 0, 损坏: 0`

---

## 二、接入 `FSDPTurbo` YAML 配置要点

在训练配置（基于 `examples/deepseek_v41/config_A5.yaml` 复制）中修改：

```yaml
data:
  dataset_path: "/你的绝对路径/coco/mllm_format_llava_local.json"
  image_column: "images"
  conversation_column: "messages"
  is_multimodal: true
  shuffle: false

run:
  seed: 42
  max_steps: 10            # 首次先跑 10 步烟雾验证，通过后再放大步数长跑
  profile:
    enabled: false         # 精度长跑关闭 Profiling；采 Profiling 时再打开 true

distributed:
  ep_plan:
    fixed_router: false    # 真实精度/对比 Loss 必须设为 false
```

*(注：若在 Docker 容器内运行，请确保启动容器时已通过 `-v <宿主机数据目录>:<容器内相同路径>:ro` 挂载数据集目录；`llava_instruct_150k.json` 为原始底稿，`FSDPTurbo` 训练时不读取该文件。)*
