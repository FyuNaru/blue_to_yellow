# A6 机器 `/mnt/share` 手动排查命令速查

> 用途：在 A6 机器上手动快速排查 DeepSeek-V4.1-Flash 所需的分词器（`tokenizer.json`）与真实图文数据集（COCO / LLaVA 等），均不执行全盘递归 `find`，秒出结果。

## 1. 查看共享盘顶层目录

```bash
ls /mnt/share
ls /mnt/weight 2>/dev/null || echo "无 /mnt/weight"
```

## 2. 查找 DeepSeek-V4.1 分词器（只需 `tokenizer.json`）

```bash
ls -lh /mnt/share/*DeepSeek*/tokenizer.json /mnt/share/*/*DeepSeek*/tokenizer.json /mnt/weight/*DeepSeek*/tokenizer.json 2>/dev/null
```

备选（如果目录名是缩写）：

```bash
ls -d /mnt/share/*dsv4* /mnt/weight/*dsv4* 2>/dev/null
```

## 3. 查找真实图文数据集（优先 COCO / LLaVA / geometry3k）

```bash
ls /mnt/share/dataset /mnt/share/datasets 2>/dev/null
ls -lh /mnt/share/dataset/coco 2>/dev/null
```

备选（若直接放在 `/mnt/share` 顶层）：

```bash
ls -d /mnt/share/*coco* /mnt/share/*llava* /mnt/share/*alpaca* 2>/dev/null
```

## 4. 查看第一条样本格式（确认字段与图片路径）

将 `<文件绝对路径>` 替换为第 3 步找到的 `.json` / `.jsonl` 文件：

```bash
head -c 500 <文件绝对路径> ; echo ""
```
