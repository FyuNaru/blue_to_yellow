# A6 数据集一致性核对命令（对照 A5 基线）

> 用途：快速核对 A6 上的 COCO + LLaVA 图文数据集是否与 A5 基线为同一套数据，并检查 JSON 中引用的图片路径在本地是否真实存在。

## 一、A5 基线特征

* **文件名**：`mllm_format_llava_instruct_data_absolute.json`（转换自 `llava_instruct_150k.json`）
* **总条数**：约 `157,712` 条（~15 万条）
* **字段名**：`['images', 'messages']`（若为原生未转换 LLaVA 格式，则为 `['id', 'image', 'conversations']`）
* **第 1 条样本特征**：
  * 图片文件名：`000000033471.jpg`
  * 第 1 轮问答：`"What are the colors of the bus in the image?"` → `"The bus in the image is white and red."`
* **分词器参考大小**：`tokenizer.json` 为 `6,367,257` 字节，`tokenizer_config.json` 为 `801` 字节

*(注：因图片路径前缀长度或 JSON 排版格式差异，同一套数据的字节大小相差几 MB 到几十 MB 属正常现象，以条数和样本内容为准。)*

## 二、A6 核对命令

将 `<A6上的JSON路径>` 替换为实际文件路径后执行：

```bash
FILE="<A6上的JSON路径>"
stat -c "文件大小: %s bytes" "$FILE"
python3 -c '
import json, os
with open("'"$FILE"'") as f:
    c = f.read(1); f.seek(0)
    d = json.load(f) if c == "[" else [json.loads(l) for l in f if l.strip()]
print("总条数:", len(d))
print("字段:", list(d[0].keys()))
print("第1条:", str(d[0])[:300])
imgs = d[0].get("images") or ([d[0]["image"]] if "image" in d[0] else [])
if imgs: print("图片存在:", os.path.exists(imgs[0]), "->", imgs[0])
'
```
