# DeepSeek-V4.1-Flash A5 8 卡环境、组件版本、数据集与踩坑溯源总结

> 日期：2026-12-30  
> 适用范围：基于 `Ascend/FSDPTurbo` 在 Ascend 950DT（A5，8 × 144 GB HBM）上跑通 DeepSeek-V4.1-Flash 8P 训练、Profiling 采集与真实图文长跑精度验证。

---

## 一、软件与基础环境版本（官方基线 vs 实机选用）

| 项目 | 实机使用的版本 / 对象 | 来源与选择依据 |
| :--- | :--- | :--- |
| **代码仓** | `Ascend/FSDPTurbo`（`main` 分支，commit `409f000`，**零源码修改**） | **官方源**：`https://gitcode.com/Ascend/FSDPTurbo.git`，原生内置 `examples/deepseek_v41` 8P A5 完整实现 |
| **官方推荐基线栈** | CANN `9.2.0`/`9.2.X` + PyTorch `2.10.0` + `torch_npu 2.10.0.post7` + Triton `3.6.0` + Python `3.12` + `transformers 5.15.0` | **仓内官方来源**：`docs/zh/training/install_guide.md`、`docs/zh/release_notes_fsdpturbo.md`、`docker/support_tags.md` |
| **宿主机驱动 / CANN** | Driver `25.1.rc3.2`（`ascendhal 7.35.23`） / CANN `9.2.2` | **实机探测**：`/usr/local/Ascend/driver/version.info` 与 `/usr/local/Ascend/cann-9.2.2`（属官方 `9.2.X` 兼容线） |
| **Docker 镜像** | `h00937484/dsv4-a5-cann921:20261124t1134p8zg`（内含 CANN `9.2.1`、Python `3.12.15`、PyTorch `2.10.0+cpu`、`torch_npu 2.10.0.post6`、`transformers 5.16.1`、`triton 3.5.0`、`datasets 5.1.0`、`accelerate 1.15.0`） | **实机筛选依据**：机上较新的 `dsv4-a5-cann930`（`9.3.0-beta.2`）高于宿主机 `9.2.2` 驱动，8 卡 HCCL 报 AICPU 异常（`libccl_kernel.so`）；切回 `cann921` 后与宿主机驱动匹配且符合仓内 `9.2.X` 基线，8 卡 HCCL 实测通过 |
| **编译工具 `ninja`** | `ninja 1.13.2` | **实机适配依据**：PyTorch 加载 C++ 扩展报错 `Ninja is required`，容器无外网 PyPI 源，从宿主机 `/usr/local/bin/ninja` 拷入 |
| **Triton 算子库** | `Ascend/MindSpeed-Ops`（源码编辑安装：`pip install -e ./MindSpeed-Ops --no-build-isolation --no-deps`） | **仓内官方来源**：`FSDPTurbo/examples/kimi_k3/README.md` 与 `FSDPTraining/docs/zh/getting_started/install_guide.md`；为 `ops.inplace_rope: triton` / `ops.partial_rope: triton` 提供依赖（容器内构建需 `export TMPDIR=/tmp`） |

---

## 二、模型配置、分词器与数据集

| 项目 | 实际使用的路径 / 文件 | 来源与选择依据 |
| :--- | :--- | :--- |
| **8P 训练配置底板** | 基于仓内 `examples/deepseek_v41/config_A5.yaml`（`FSDP=8, EP=8, VP=8, CP=1, TP=1`，`recompute: false`，默认开启 Profiling） | **仓内官方来源**：`examples/deepseek_v41/run.sh` 默认加载的 A5 8 卡配置 |
| **模型结构 JSON** | `examples/deepseek_v41/model_config/config_8p_A5.json`（10 层 / 32 专家，保留真实宽度 `dim=5120, n_heads=64, head_dim=512, moe_inter_dim=2304, vision_n_layers=32`） | **仓内官方来源**：`examples/deepseek_v41/README.md` 明确指定配合 `config_A5.yaml` 使用的 A5 8P 裁剪结构 |
| **分词器目录** | `/mnt/weight/DeepSeek-V4.1-Flash-1214` | **实机探测依据**：`/mnt/weight/DeepSeek-V4.1-Flash` 内缺少 `tokenizer.json`；同共享盘最新目录 `DeepSeek-V4.1-Flash-1214` 完整包含 `tokenizer.json` 和 `tokenizer_config.json` |
| **模拟图文数据（Profiling 用）** | `mock_data_pic_num_2_textlen_2048.jsonl`（128 条，2 张 512×512 图 + 2048 文本，展开 2446 tokens） | **仓内官方来源**：使用 `examples/deepseek_v41/data_process/generate_mock_data_for_vlmodel.py` 按 `README.md` 标准命令生成 |
| **真实图文数据（长跑精度用）** | `/mnt/share/dataset/coco/mllm_format_llava_instruct_data_absolute.json`（LLaVA-Instruct-150K + COCO2017 `train2017/`，约 15 万条） | **双重依据**：① 仓内 `README.md` 和 `convert_llava_for_fsdp_turbo.sh` 官方示例数据为 LLaVA-Instruct-150K + COCO2017 转成的 `messages + images` 格式；② 共享盘已有现成转换好的绝对路径文件，字段完全匹配且实跑 Loss 正常收敛 |

---

## 三、算子后端回退与关键开关改动依据

| 改动项 | 原仓默认值 | 实机修改值 | 修改依据 |
| :--- | :--- | :--- | :--- |
| `ops.mhc_pre_sinkhorn_premix` / `ops.mhc_post` | `ascendc` | `eager` | **实测兼容回退**：`FSDPTurbo` PR `!429`（`0c7545e`，2026-12-07）已将接口升级至 CANN `9.3.0` 的 10 参 V2 API；CANN `9.2.1`/`9.2.2` 中 `mhc_pre_sinkhorn` 仅接收 9 参 |
| `ops.inplace_rope` / `ops.partial_rope` | `triton` | `eager`（未装 `MindSpeed-Ops` 前） | **实测兼容回退**：`cann921` 镜像默认未装 `mindspeed_ops`；源码安装 `MindSpeed-Ops` 后可恢复 `triton` |
| `ops.quant_lightning_indexer_v2` / `quant_sparse_lightning_indexer` / `compressor` / `sparse_flash_mla` | `ascendc` | `eager` | **实测兼容回退**：PR `!429` 将 `quant_lightning_indexer_metadata` 升级至 CANN `9.3.0` 的 18 参接口，CANN `9.2.1` 仅支持 17 参，将该组定制融合算子一并回退 `eager` |
| `distributed.ep_plan.fixed_router`（仅长跑 YAML） | `true` | `false` | **仓内官方说明**：`examples/deepseek_v41/README.md` 提示比较 Loss/梯度精度时需关闭 `fixed_router`；Profiling 配置保留 `true` 保证路由负载均衡 |

> **关键版本分界线（PR `!429` / `0c7545e`）**：
> - `0c7545e` 及之后的 `FSDPTurbo`（含最新 `main` 和同步后的 `26.3.0`）对接 **CANN `9.3.0`** 算子包接口（测试分支名为 `930_base_main`），且显式指定后端后默认禁止自动回退（如需回退须在 YAML 配置 `ops.config.enable_fallback`）。
> - 若要在 **CANN `9.2.x` 宿主机驱动** 上跑满血 `ascendc` 融合算子，需使用 `0c7545e` 之前的提交（如父提交 `38620a0`）；若要跑最新 `main` 的满血 `ascendc`，则需宿主机驱动升级至配套 CANN `9.3.0` 版本并配合 `cann930` 镜像。

---

## 四、两轮 A5 8 卡实测结果速览（`eager` 回退基线）

| 维度 | 模拟数据 + Profiling（10 步） | 真实 COCO 图文验证（10 步） |
| :--- | :--- | :--- |
| **状态 / 总耗时** | `OK` / `6m 26s` | `OK` / `5m 54s` |
| **稳态单步耗时** | `0.75 ~ 0.83 s / step` | `0.46 ~ 0.60 s / step` |
| **峰值显存** | `60.68 GB`（144 GB HBM） | `27.02 GB`（144 GB HBM） |
| **Loss 趋势** | `12.44 → 0.13`（重复样本快速过拟合） | `12.09 → 8.94`（真实数据正常收敛，`Grad Norm → 6.88`） |
| **Profiling** | 已采出并自动解析（`analyse.done`，219 MB） | 关闭 |

---

## 五、备份位置与复现注意事项

* **共享盘备份路径**：`/mnt/share/w00857719/dsv41_flash_8p_20261229/`（含两套 YAML 配置、启动脚本、模拟数据、训练日志与 219 MB Profiling 产物）。
* **跨机对比（A5 vs A6）控制变量要点**：
  1. 保证 `FSDPTurbo` commit、YAML 配置、模型结构 JSON、数据集、CANN/`torch_npu`/`transformers` 版本完全一致；
  2. 长跑精度验证固定 `seed: 42`、`shuffle: false`、`fixed_router: false` 且关闭 Profiling；
  3. 验证长序列性能/显存时不可用短样本 Packing 充数，须使用单条达到目标长度的真实长文档（Attention 复杂度为 $O(L^2)$）。
