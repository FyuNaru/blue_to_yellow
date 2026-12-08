# FSDPTurbo 统一后端接入 `torchtitan-ascend` 架构设计方案

> 文档版本：v1.0（2026-12-08）  
> 目标仓库：`torchtitan-ascend`（基于 `upstream/main` `eb33763`，TorchTitan `v0.4.0` `45e33cd`）  
> 参考实现：`codex/feat-fsdpturbo-backend-v1`（commit `0715739`，本地独立分支，已完成 53 项单测与 A2 8 卡真机验证）  
> 底层依赖：`FSDPTurbo`（`upstream/main` `bb0c787`）

---

## 1. 方案摘要（一页速览）

- **要解决的问题**：`FSDPTurbo` 已沉淀多项昇腾训练加速与显存优化特性（`Swap Optimizer`、`ActStash / OpReplay / SwapCore`、融合 `CCE Loss`、`VP/V-FSDP`、`EP Balance / ChunkMoE` 等）。此前按单特性、单模型（如在 `qwen3.py` 中新增专用配方）的方式接入，容易导致 **`M 个模型 × N 个特性`** 的代码膨胀，且后续多个内存特性可能各自初始化底层交换资源、互相冲突。
- **核心架构结论**：沿用 `torchtitan-ascend` 仓内已有的 **`torchtitan_ascend/extensions/`** 外部后端规范（对齐现有 `extensions/hyper_parallel/`），建设统一的 **`extensions/fsdp_turbo/`** 后端底座：
  1. **零改上游 `torchtitan`、零改模型配方**：不接管 TorchTitan 原生 `Trainer`，组件级能力通过 TorchTitan 原生 `@override` + `--override` 按需开启，未开启时零导入、零开销；
  2. **按能力类型分层挂接，不按模型写分支**：统一收口为 **组件替换（`@override`）**、**层包装/Hook（`fqns` + 共享 `SwapCore`）**、**并行引擎替换（`ParallelismConfig`）** 三条标准通道；
  3. **Phase 1 已完成端到端闭环验证**：首个特性 `AdamWSwap` 已基于该底座落地，在 **8× Ascend 910B3（A2）Qwen3 8B** 上实现 **0 改 `qwen3.py` 源码**、**10 步确定性 0 误差精度对齐**、**峰值 Allocated 显存节省 41.2%（−7.63 GiB/卡）**，并通过 `torch_npu.profiler` 定位出短步长场景的 PCIe 物理带宽与跨卡等尾瓶颈，明确了近零劣化的适用边界。

---

## 2. 背景与接入路线对比

### 2.1 `torchtitan-ascend` 主干现状核查
- 核查 `upstream/main`（`eb33763`）：当前主干**尚无任何 `FSDPTurbo` 相关代码合入**，无历史包袱与冲突。
- 主干已确立清晰的分层规范（见仓内 `ARCHITECTURE.md`）：
  - `overrides/`：通用 NPU 算子及组件替换（`common/`、`deepep/`、`moonep/`、`quantization/`）；
  - `extensions/`：外部独立后端接入目录（目前已有 `extensions/hyper_parallel/fsdp/`）；
  - `torchtitan_ascend_recipes/models/`：各前沿模型训练配方（DeepSeek V4/V4.1、Qwen 3.5/3.8、Kimi K3/K3.1 等），由模型侧团队持续迭代。

### 2.2 三种接入路线对比

| 维度 | 方案 A：整体接管（`FSDPTurbo(config, model)` 替换 Trainer） | 方案 B：按特性单点接入（平铺 `overrides/` + 改模型 recipe） | **方案 C（本方案）：统一后端底座 `extensions/fsdp_turbo/` + 标准口按需挂接** |
|---|---|---|---|
| 对上游 TorchTitan 侵入 | 极高（训练循环、checkpoint、配置体系全冲突） | 无 | **无** |
| 对模型侧团队影响 | 极高（破坏 DeepSeek/Kimi/Qwen 现有配方） | 较高（需在多个模型文件新增派生配方） | **零侵入**（模型代码零修改，按 `--override` 启用） |
| 跨模型复用性 | 差 | 差（易演变为 `M 模型 × N 特性` 组合爆炸） | **高**（按通用 Config / FQN / DeviceMesh 抽象） |
| 多特性协同（如共享 `SwapCore`） | 可协同但过重 | 差（各特性重复初始化流与内存池，易冲突） | **好**（底座统一管理加载、版本自检、流与交换池） |
| 结论 | 否决 | 否决（仅适合一次性验证） | **采用** |

---

## 3. 总体架构与分层设计

```text
                       TorchTitan v0.4.0 (上游零修改)
       Trainer.Config  /  @override (override.imports)  /  ParallelismConfig
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│              torchtitan_ascend/extensions/fsdp_turbo/                     │
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │  底座层：backend.py (FSDPTurboBackend 全局单例)                       │  │
│  │  • 特性注册表 (FSDPTurboFeature: name / channel / target / desc)     │  │
│  │  • 严格懒加载 (load_symbol，未启用时不 import fsdp_turbo / 不碰 NPU)  │  │
│  │  • 动态能力自检 (inspect.signature 校验，替代固定 commit SHA 绑定)    │  │
│  │  • 原生 NPU 流桥接 (set_accelerator_compatible，禁用 transfer_to_npu) │  │
│  │  • [后续] 共享 SwapCore / SwapManager 生命周期管理                    │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│             │                      │                       │              │
│             ▼                      ▼                       ▼              │
│   ┌──────────────────┐   ┌────────────────────┐   ┌────────────────────┐  │
│   │ 通道 A：组件替换   │   │ 通道 B：层包装/Hook │   │ 通道 C：并行引擎替换│  │
│   │ (@override)      │   │ (fqns + Hooks)     │   │ (ParallelismConfig)│  │
│   │ • Swap Optimizer │   │ • ActStash+SwapCore│   │ • Custom FSDP      │  │
│   │   [Phase 1 完成] │   │ • OpReplay         │   │ • VP/V-FSDP(Engram)│  │
│   │ • 融合 CCE Loss  │   │ • Chunk-Batch      │   │ • EP Balance/Chunk │  │
│   │ • 增量 NPU 算子   │   │ • 细粒度 Recompute │   │ • KV-AllGather/KCP │  │
│   └──────────────────┘   └────────────────────┘   └────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                       FSDPTurbo (独立安装的加速库)
```

### 3.1 底座层 `backend.py` 的核心职责

`backend.py` 将所有与具体特性解耦的公共能力收口在进程级单例 `FSDPTurboBackend` 中，避免后续每接入一个新特性都重复编写加载、兼容和硬件桥接胶水：

1. **统一特性目录与注册表（`FSDPTurboFeature`）**
   - 每个接入的特性在模块定义时通过 `get_backend().register_feature(...)` 登记 `name`、`channel`（`override` / `hook` / `parallelism`）、`target`（TorchTitan `--override` 激活路径）与 `description`，内置重名冲突校验；外部可通过 `list_features()` 统一查询当前后端支持的所有特性及启用方式。
2. **细粒度按需懒加载（Lazy Loading，`load_symbol`）**
   - **不提前导入、不整库加载**：普通 `import torchtitan_ascend.extensions.fsdp_turbo` 时完全不触发 `import fsdp_turbo`，也不初始化任何 NPU/通信资源；只有真正走到 `.build()` 构造对应组件时，才按需精确导入目标子模块的类（例如启用 Swap Optimizer 时仅加载 `fsdp_turbo.memory.swap_optimizer.swap_optimizer.AdamWSwap`，不会拉入 `FSDPTurbo` 里的量化、TP/EP/CP、模型定义或 Trainer 等无关重模块及其额外依赖）。
   - **对其他模型零影响 & 精准报错**：环境未安装 `FSDPTurbo` 时不影响其他模型的正常训练；仅当用户显式启用某特性却缺少顶层 `fsdp_turbo` 包时，抛出带安装指引的 `RuntimeError`（若 `fsdp_turbo` 内部缺少其他第三方依赖则原样透传，不掩盖真实错误）。
3. **动态能力自检（解耦双仓发布节奏）**
   - **背景**：`torchtitan-ascend` 与 `FSDPTurbo` 属于两个独立迭代发版的仓库，不同容器镜像中安装的 `FSDPTurbo` 版本往往新旧不一（例如旧版 `AdamWSwap` 仅支持 `mem_fraction_static`，新版新增了 `resident_states_ratio`、`chunk_numel`、`prefetch_states_to_device()` 等优化能力）。
   - **实现机制**：摒弃此前写死单个 commit 文件 SHA256 哈希的脆弱校验，改用 `inspect.signature(cls.__init__)` 与 `hasattr` 在构造期动态探测已安装版本的实际能力：
     - 已安装新版支持该参数 → 全量透传；
     - 已安装旧版不支持某新参数，但用户未修改（保持默认值）→ 自动剔除该参数，实现**对旧版容器的平滑兼容**；
     - 已安装旧版不支持某新参数，且用户显式配置了非默认值 → **立刻报错提示升级 `FSDPTurbo`**，绝不静默丢弃配置导致用户误以为特性已生效。
4. **原生 NPU 流与分配器桥接（严禁触发 `transfer_to_npu`）**
   - **背景**：`AdamWSwap` 内部需要通过 `torch.accelerator.Stream()` 创建两条专用流（`swap_to_device_stream` 负责 H2D、`swap_to_host_stream` 负责异步 D2H），以便与默认计算流并行 Overlap。当从 `torchtitan-ascend` 入口启动时未执行 `FSDPTurbo` 自身的启动脚手架，原生 `torch.accelerator` 上没有 `Stream` 等属性，直接调用会报 `AttributeError`。
   - **实现机制**：在检测到参数位于 `npu` 且 `torch.accelerator.Stream` 未绑定时，显式调用 `fsdp_turbo.utils.device.set_accelerator_compatible(fallback_module=torch.get_device_module("npu"))`。通过显式传入 `fallback_module` 走无副作用分支，**规避空参调用偷偷触发 `torch_npu.contrib.transfer_to_npu` 全局劫持 CUDA 接口**，既保证 `FSDPTurbo` 建流正常，又守住 `torchtitan-ascend` 的架构底线。
5. **【后续扩展】多特性共享运行时底座**
   - 后续排期的 `ActStash`、`OpReplay` 与 `Swap Optimizer` 均依赖底层 HBM↔DDR 异步交换能力，统一收口在 `backend.py` 后，可直接在此协调共享的 `SwapCore / SwapManager` 单例生命周期与退出清理，避免多特性并发启用时重复建流或互相争抢显存/Host 内存池。

### 3.2 跨模型通用性保障机制（如何避免换模型就重写一遍）
- **组件级能力（如 Swap Optimizer、融合 CCE Loss）**：`@override` 直接绑定在 TorchTitan 通用的 `OptimizersContainer.Config` / Loss Config 上，**不感知模型名称**。后端仅做通用契约校验（如单原生 `AdamW.Config`、`fused=True`、`moment_dtype="parameter"`），满足契约的任意模型（Qwen3、Qwen3.5、DeepSeek V3/V4、GPT-OSS、Hy4-Flash 等）均可通过 `--override` 零改代码直接启用。
- **层结构相关能力（如 Backward 预取、ActStash、OpReplay、Chunk-Batch）**：后端内部**严禁写 `if model == ...` 模型分支**，统一通过 `fnmatch` / `fqns` 通配符匹配模块（TorchTitan 主流模型 decoder 层名已规范为 `layers.*`），匹配不到时立即报错并打印真实模块名样例。
- **并行引擎级能力（如 Custom FSDP、VP/V-FSDP）**：复用 TorchTitan 标准的 `ParallelDims` / `DeviceMesh` 抽象与 `ParallelismConfig` 子类扩展（对齐 `extensions/hyper_parallel/fsdp/`），不写死特定模型拓扑。

### 3.3 多特性扩展后的主要类与核心函数职责

| 层级 / 模块 | 主要类 / 函数 | 核心职责 |
|---|---|---|
| **统一底座**<br>`backend.py` | `FSDPTurboFeature` | 不可变特性名片，记录名称、通道类型、激活路径和说明 |
| | `FSDPTurboBackend.register_feature()` / `list_features()` | 维护全后端特性目录，防重名注册，供外部统一查询 |
| | `FSDPTurboBackend.load_symbol()` | 细粒度按需懒加载指定子模块的类，缺失顶层包给安装指引，不整库导入 |
| | `FSDPTurboBackend.ensure_npu_accelerator()` | 检测 NPU 环境并显式调用 `set_accelerator_compatible(fallback_module=npu)`，补齐流桥接且禁止 `transfer_to_npu` |
| | `FSDPTurboBackend.build_adamw_swap()` | 用 `inspect.signature` 动态自检版本能力并实例化 `AdamWSwap` |
| | `FSDPTurboBackend.get_swap_manager()` *(规划)* | 持有全进程唯一的 `SwapManager` 单例，给 `ActStash`/`OpReplay` 分发共享 `SwapCache`（同一条 swap 流 + 同一个 HBM/DDR 预算），并在步末统一驱动 `step_end()` |
| **通道 A：组件替换**<br>`swap_optimizer.py` *(已落地)* | `fsdp_turbo_swap_optimizer()` | `@override` 工厂函数，用 `derive()` 把原生 `OptimizersContainer.Config` 换成 Swap 版，实现 0 改模型代码 |
| | `FSDPTurboSwapOptimizersContainer` | 复用 TorchTitan 参数分组逻辑、做前置契约校验、替换为 `AdamWSwap`、挂接 backward 预取 hook、拦截 checkpoint 并提供 `close()` 清理 |
| **通道 A：组件替换**<br>`cce_loss.py` *(规划)* | `fsdp_turbo_cce_loss()` + `FSDPTurboCCELoss` | `@override` 替换原生 `CrossEntropyLoss.Config`，将 `lm_head` 与交叉熵融合分块计算，省掉大词表 logits 显存 |
| **通道 B：层包装/Hook**<br>`act_stash.py` / `op_replay.py` *(规划)* | `fsdp_turbo_act_stash()` / `fsdp_turbo_op_replay()` | 按 `fqns` 匹配目标层，挂接 `saved_tensor_hooks` 或重计算上下文，作为租户调用 `backend.get_swap_manager()` 共用底层异步交换池 |
| **通道 C：并行引擎**<br>`fsdp_parallel.py` *(规划)* | `FSDPTurboParallelismConfig` + `bridge_device_mesh()` + `apply_fsdp_turbo_fully_shard()` | 继承 TorchTitan `ParallelismConfig`（对齐 `extensions/hyper_parallel/fsdp/`），把 TorchTitan `ParallelDims/DeviceMesh` 桥接给 `FSDPTurbo` 的 `fine_grained_fully_shard` |

---

## 4. Phase 1 实现详情：Swap Optimizer 统一接入

### 4.1 文件清单（5 个文件，零改动模型配方与主干其他模块）
- `torchtitan_ascend/extensions/fsdp_turbo/__init__.py`（17 行）：公开 API 导出。
- `torchtitan_ascend/extensions/fsdp_turbo/backend.py`（114 行）：底座实现。
- `torchtitan_ascend/extensions/fsdp_turbo/swap_optimizer.py`（220 行）：
  - `FSDPTurboSwapOptimizersContainer(OptimizersContainer)`：继承 TorchTitan 原生容器，复用其参数分组与权重衰减规则，再替换为 `AdamWSwap`；
  - 完整透传新版 `FSDPTurbo`（`bb0c787`）性能优化参数：`mem_fraction_static`、`chunk_numel`、`resident_states_ratio`、`prefetch_states_at_backward`、`prefetch_budget_ratio`、`prefetch_batches`、`param_prefetch`；
  - 支持在匹配层注册 `register_full_backward_pre_hook` 触发 `prefetch_states_to_device()`，并提供 `close()` 显式卸载 hook、回收资源（初始化异常时自动回滚清理）；
  - `state_dict()` / `load_state_dict()` 显式抛出 `NotImplementedError`，防止静默写出损坏的优化器 checkpoint。
- `tests/test_fsdp_turbo_backend.py` & `tests/test_fsdp_turbo_swap_optimizer.py`（53 个 CPU 单元测试，覆盖懒加载、能力自检、参数校验、CLI/Config override、跨模型复用、backward hook 触发与清理、checkpoint 报错等）。

### 4.2 使用方式（完全不改模型代码）

```bash
# 1. 默认模式（最大显存节省）
--override torchtitan_ascend.extensions.fsdp_turbo.swap_optimizer.fsdp_turbo_swap_optimizer

# 2. 传参调优模式（半驻留 + 大 chunk + backward 期提前预取）
--override 'torchtitan_ascend.extensions.fsdp_turbo.swap_optimizer.fsdp_turbo_swap_optimizer={"mem_fraction_static": 0.9, "chunk_numel": 16777216, "resident_states_ratio": 0.1, "prefetch_states_at_backward": "layers.16", "prefetch_budget_ratio": 0.1}'
```

---

## 5. Phase 1 真机验证与性能定位结果（A2 8 卡 Qwen3 8B）

- **测试环境**：`179.169.5.2`（8× Ascend 910B3，64 GiB/卡），CANN 9.2.0，TorchNPU `2.15.0+git1a25e6b`，TorchTitan `v0.4.0` + `FSDPTurbo bb0c787` + 本分支 `0715739`。
- **模型配置**：Dense **Qwen3 8B**（8.19B 参数，纯 `fused AdamW`，FSDP2=8，单卡 2,048 token/步，全局 16,384 token/步，开启 `CPU_AFFINITY_CONF=1,npu_affine:1`，`qwen3.py` 零修改）。

### 5.1 精度与显存/吞吐对照

| 实验组 | 10 步确定性精度误差 | 全局吞吐 (tokens/s) | 相对基线 | 峰值 Allocated (GiB/卡) | Allocated 节省 |
|---|---:|---:|---:|---:|---:|
| **Baseline (`fused AdamW`)** | 基准 | **10,136** | 0.0% | 18.532 | 0.0% |
| **Default Swap** (`mem=0.8`, 4M chunk) | **0.000000** | 6,383 | −37.0% | **10.902** | **−41.2% (−7.63 GiB)** |
| **大 Chunk + 10% 半驻留** | — | 6,074 | −40.1% | 11.654 | −37.1% |
| **Swap + 预取 `layers.24`** (`budget=0.05`) | — | 6,755 | −33.4% | 13.997 | −24.5% |
| **Swap + 预取 `layers.16`** (`budget=0.10`) | **0.000000** | **7,397** | **−27.0%** | 16.341 | −11.8% |

### 5.2 Profiler 瓶颈定位与适用边界结论
通过阶段计时与 `torch_npu.profiler`（Rank 0，第 5–6 步）彻底定位了此前“开了绑核仍然吞吐劣化”的真实原因：
1. **计算与优化器算子完全没变慢**：`Computing` 为 1,208.8 ms vs 基线 1,205.1 ms；`fused_adamw` 算子耗时 26.7 ms vs 基线 26.3 ms。
2. **根因 ①（物理 PCIe 带宽上限）**：8B 8 卡分片后单卡优化器状态 7.63 GiB，每步需并发搬运 ~15 GiB（profiler 实测 H2D 482 ms + D2H 628 ms）。在仅 1.6s 的短步长测试里，搬运占比天然在 30% 左右；开启 `layers.16` 预取已成功将 optimizer 阶段砍掉 **946 ms**（吞吐追回 +10.0 个百分点）。
3. **根因 ②（8 卡并发抢 PCIe 导致的跨卡等尾）**：Swap 组在 `optimizer.step()` 后的首个 `AllReduce` 耗时 **287～301 ms**（基线仅 **0.034 ms**），快卡在集合通信处等待慢卡结束交换，额外引入近 300 ms 未掩盖通信耗时。
4. **工程适用边界**：Swap Optimizer 并非用于 1.6s 短步长小 batch 场景；在真正显存受限的**长序列（8K～32K）**、**开启梯度累积（`grad_accum=4~8`，单步计算 8～15s，500 ms 搬运摊薄至 3%～5%）**或**多模态模型（语言塔峰值回落后于视觉塔反向触发预取）**中，才能稳定实现“显著显存收益 + 吞吐几乎无损”。

---

## 6. 后续扩展成本评估、已知限制与推进计划

### 6.1 后续接入 `FSDPTurbo` 其他特性的通道与预估成本

| 通道 | 候选特性 | 预估成本（含单测与真机验证） |
|---|---|---|
| **通道 A（`@override` 组件替换）** | 融合 `CCE Loss`、增量 NPU 算子 | **1～3 人天 / 特性** |
| **通道 B（层包装 / 共享 `SwapCore`）** | `ActStash + SwapCore`、`OpReplay`、`Chunk-Batch`、细粒度 `Recompute` | **3～5 人天 / 特性**（主要耗时在与 `torch.compile`/FSDP2 联调） |
| **通道 C（`ParallelismConfig` 并行引擎）** | `Custom FSDP`、`VP / V-FSDP`（Engram 大表）、`EP Balance / ChunkMoE`、`KV-AllGather / KCP` | **1～3 人周 / 特性**（按具体模型瓶颈专项攻坚） |

### 6.2 当前已知限制
1. **优化器 Checkpoint**：尚未对接 TorchTitan DCP 存档路径，需设置 `checkpointer=None`。
2. **混合优化器（如 `DistMuon + AdamW`）**：当前校验仅允许单 `AdamW.Config`；后续面向 Kimi K3 / DeepSeek V4.1 可扩展为容器内仅对 `AdamW` 子优化器启用 Swap。
3. **梯度累积下的 Backward 预取时机**：当前 backward hook 未感知 micro-batch 序号，开启 `grad_accum > 1` 时建议暂关 `prefetch_states_at_backward`（后续补齐微批感知后再开启）。
4. **容器资源退出钩子**：容器已实现 `close()`，TorchTitan `v0.4.0` 上游 `Trainer` 退出时未主动调用（本地 pinned memory 随进程释放无影响，后续接 `bigmemory` 远端内存池时需补齐退出回调）。

### 6.3 下一步推进计划
1. **方案评审与主干合入（本周）**：对齐本设计方案及目录/接口规范，补齐 `docs/features/` 文档与 CI 用例后提 PR 合入 `torchtitan-ascend`。
2. **多模态与长步长验证（进行中）**：在 **Qwen3.5 多模态**（验证跨模型 0 改代码 + 视觉塔反向预取）及**梯度累积/长序列**场景补齐实测数据；同步将 300 ms 跨卡等尾现象反馈给 `FSDPTurbo` 底层团队协同优化。
3. **按排期扩展通道 A/B 特性**：基于同一套 `extensions/fsdp_turbo/` 底座依次承接融合 `CCE Loss` 与 `ActStash / OpReplay`（共享底座 `SwapCore`）。
