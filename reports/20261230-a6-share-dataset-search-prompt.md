# A6 机器 `/mnt/share` 数据集与分词器排查提示词

> 用途：在公司内网隔离的 A6 机器上，交给内网 Agent 只读排查 `/mnt/share`（及 `/mnt/weight`），快速定位 DeepSeek-V4.1-Flash 多模态训练所需的分词器和真实图文数据集。

```text
请只读排查这台机器的 `/mnt/share`（以及如果存在 `/mnt/weight` 也顺便看下），帮我找运行 DeepSeek-V4.1-Flash 多模态训练所需的分词器和数据集。注意：不要跑无深度限制的 `find`，用 `ls` 或 `-maxdepth 3` 快速查即可。

请重点查找以下两类并给出完整绝对路径：

1. **DeepSeek-V4.1 分词器**（只需要 `tokenizer.json` 和 `tokenizer_config.json`，不需要模型权重）：
   - 在 `/mnt/share`（和 `/mnt/weight`）下找目录名包含 `DeepSeek-V4.1`、`DeepSeek-V4`、`dsv4` 的目录，确认里面是否有 `tokenizer.json`。

2. **真实图文多模态数据集**（用于长跑精度验证）：
   - 优先找 `coco`、`llava`、`llava_instruct_150k.json`、`mllm_format_llava_instruct_data*.json`、`train2017`；
   - 备选找 `geometry3k`、`Mantis-Instruct`、`ocrbench` 或其他带图片+JSON/JSONL 的目录；
   - 如果没有图文数据，顺便看下有没有 `alpaca`、`Tulu-3-SFT` 等纯文本数据集。

对找到的每个 JSON/JSONL 数据集，请用 `head -c 500` 贴一下第一条样本内容，方便我确认字段格式（是否是 `messages + images`）以及图片路径是否是绝对路径。
```
