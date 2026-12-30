# PR !500 一小时通关讲解文档（`22855e33`）

> **适用对象**：第一次看这份 PR 和相关优化器特性的同学。
> **阅读目标**：按时间分配顺序读完，1 小时内看懂每一块代码在干什么、为什么这么写，并能直接回答领导评审提问。
> **代码分支**：`feat/fsdpturbo-v5-unified-optim`（目标分支：`v0.4.0`，MR !500，最新提交 `22855e33`）

---

## 时间分配总览

| 时间 | 章节 | 对应文件 | 读完收获 |
| --- | --- | --- | --- |
| 0–10 min | 一、全局地图与前置概念 | 目录结构 + 调用栈 | 搞清 PR 到底干了啥、整体怎么运转 |
| 10–25 min | 二、外层公共框架（96 行） | `__init__.py`、`fsdp_turbo.py`、`npu_compat.py`、`override_utils.py` | 看懂顶层入口和 TorchTitan `@override` 机制 |
| 25–40 min | 三、特性 1：`AdamWSwap` | `adamw_swap/__init__.py`（164 行） | 看懂怎么借原生 `AdamW` 分组并原地换优化器 |
| 40–55 min | 四、特性 2：`Turbo Muon` | `muon/__init__.py`（404 行）、`block_shard.py`、`matrix_batch.py` | 看懂混合优化器共存 + 为什么多了两个适配文件 |
| 55–60 min | 五、汇报速答卡 | 无 | 直接拿去应对领导 6 个最常问的问题 |

---

## 一、全局地图与前置概念（0–10 min）

### 1.1 这个 PR 到底做了什么？

一句话：**给 `torchtitan-ascend` 加了一个统一的 `FSDPTurboConfig` 入口，并基于它接入了两个 `FSDPTurbo` 优化器特性（`AdamWSwap` 和 `Turbo Muon`）。**

- **不做的事**：不接管 TorchTitan 的训练循环、并行切分、重计算、量化；不改上游 TorchTitan 源码；不碰 `train.py` 和现有 `overrides/` 目录。
- **核心目录**（共 880 行）：

```text
torchtitan_ascend/
├── extensions/fsdp_turbo/
│   ├── __init__.py          #  13 行｜对外导出菜单
│   ├── fsdp_turbo.py        #  66 行｜顶层统一入口 FSDPTurboConfig
│   ├── npu_compat.py        #  17 行｜让 FSDPTurbo 调到原生 torch.npu
│   ├── adamw_swap/
│   │   └── __init__.py      # 164 行｜特性 1：AdamWSwap
│   └── muon/
│       ├── __init__.py      # 404 行｜特性 2：Turbo Muon
│       ├── block_shard.py   # 120 行｜适配 TorchTitan 的 BlockShard 行分块
│       └── matrix_batch.py  #  96 行｜适配 MoE 3D/4D 专家权重
└── config/
    └── override_utils.py    # 现有工具文件，唯一修改处（+11/-2 行）
```

> **先记比例**：外层公共框架只有 **96 行**；两个特性各自放独立文件夹，互不依赖。

### 1.2 先补 4 个最小前置概念（没看过的花 3 分钟扫完）

1. **优化器“动量”（历史笔记）和 `swap`（Offload）**
   - 训练更新权重 `W` 时，优化器为了走得更稳，要给每个参数存一份历史笔记（叫**动量**），默认放在**昇腾 HBM 显存**（910B 64G / 950DT 96G）里。
     - `AdamW`：每个参数记 **2 本笔记**（一阶 + 二阶动量）。
     - `Muon`：每个 2D 权重矩阵记 **1 本笔记**。
   - **`swap`（Offload）**：服务器 CPU 内存很大（1–2 TB），通过 **PCIe** 和 HBM 相连。`swap` 就是**平时把笔记放 CPU 内存，真正 `optimizer.step()` 时再搬回 HBM**，省下显存。

2. **三个设备接口名：`torch.cuda` / `torch.npu` / `torch.accelerator`**
   - `torch.cuda`：英伟达 GPU 接口；`torch.npu`：华为昇腾 NPU 接口；`torch.accelerator`：PyTorch 通用接口。
   - **`transfer_to_npu`**：昇腾提供的“假冒 GPU 工具”，import 后会把全进程所有 `torch.cuda.*` 强行改写成 `torch.npu.*`。**TorchTitan-Ascend 原生就用 `torch.npu`，不想被它悄悄改写全局行为。**

3. **权重切分 `Shard(dim=0)` vs `Shard(dim=1)`**
   - 假设 `nn.Linear(4, 8)` 权重 `W` 形状是 **`[8, 4]`**，分给 2 张卡（卡间走 **HCCL** 通信）：
     - **`Shard(dim=0)`（横着按行切）**：两张卡各拿 `[4, 4]` —— FSDP 默认做法，**`FSDPTurbo Muon` 支持**。
     - **`Shard(dim=1)`（竖着按列切）**：两张卡各拿 `[8, 2]` —— 某些 TP 做法，**`FSDPTurbo Muon` 目前不支持**。

4. **TorchTitan 的 `@override` 机制**
   - 你可以把它理解成“**配置替换便签**”：在 `config.override.imports` 列表里写一句“启动时用我的函数去替换原来的某类 Config”，**不用改 TorchTitan 源码**就能换掉优化器。

### 1.3 整个 PR 的 3 阶段调用栈

```text
【阶段 1：写配方时】只登记信息，不加载 fsdp_turbo 包
配方函数 (Recipe)
  └─ FSDPTurboConfig(...).apply(config)              # fsdp_turbo.py
       └─ apply_adamw_swap() 或 apply_muon()         # 各自特性文件
            └─ add_override() 或 swap_override()     # config/override_utils.py
                 # 往 config.override.imports 里写入 (函数路径, 参数字典)

【阶段 2：启动训练时】TorchTitan 自动把原生配置替换成我们的配置类
torchtitan_ascend/train.py: main()
  └─ torchtitan/train.py: main()
       └─ Trainer.__init__(config)                   # torchtitan/trainer.py:141
            └─ apply_overrides(config.override, config)  # torchtitan/config/override.py:439
                 ├─ 动态 import 对应模块（触发 @override 装饰器）
                 ├─ 扫描 config 树，命中 config.optim.optimizer
                 ├─ 检查无冲突后调用 fsdp_turbo_adamw_swap / fsdp_turbo_muon(原cfg, **kwargs)
                 └─ 把 config.optim.optimizer 替换成我们的子类 Config

【阶段 3：创建优化器时】真正导入 fsdp_turbo 并创建优化器实例
TrainingEngine 初始化
  └─ config.optim.optimizer.build(model_parts=[model])
       └─ FSDPTurboXxxOptimizersContainer.__init__()
            ├─ 复用 TorchTitan 原生容器算好 param_groups
            ├─ ensure_npu_compat(...)                # npu_compat.py：绑定 torch.npu
            └─ from fsdp_turbo... import ...         # 此刻才真正加载 FSDPTurbo
```

---

## 二、外层公共框架：逐个读懂 96 行（10–25 min）

### 2.1 [`__init__.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/__init__.py)（13 行）

对外菜单，只导出 4 个符号：`FSDPTurboConfig`、`AdamWSwapConfig`、`MuonConfig`、`apply_fsdp_turbo`。
- **注意**：用户 `from torchtitan_ascend.extensions.fsdp_turbo import ...` 时**不会**触发 `import fsdp_turbo`，没装包也能正常训练。

### 2.2 [`fsdp_turbo.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/fsdp_turbo.py)（66 行）

整个 PR 的总入口，逐个看这 4 个知识点：

- **`@dataclass(frozen=True, kw_only=True, slots=True)`**：
  - `frozen=True`：创建后不能改字段，防传着传着被悄悄改坏；
  - `kw_only=True`：必须写参数名（`FSDPTurboConfig(muon=...)`），防传错顺序；
  - `slots=True`：拼错字段名（如 `muoon`）直接报错，不让错误潜伏。
- **`__post_init__(self)`**：创建 `FSDPTurboConfig(...)` 后自动立刻执行。目前在这里拦截 **`adamw_swap` 和 `muon` 同时开启**（两者都占 `OptimizersContainer.Config` override 槽位，直接报错防悄悄覆盖）。
  - *易混提醒*：`MuonConfig(swap=True)` **不是** `adamw_swap`，可以合法开启！
- **`@property def enabled_features`**：把方法变成只读属性（不加括号：`turbo.enabled_features`），返回当前开启的特性名元组，如 `("muon",)`、`()`，方便打日志和测试检查。
- **`apply(self, trainer_config)`**：
  1. 先备份 `original_override = trainer_config.override`；
  2. 哪个字段不是 `None` 就调对应特性的 `apply_xxx`；
  3. 万一中途抛异常，把 `trainer_config.override` 恢复成原样再抛出（避免留下一半改完的脏配置）；
  4. 返回 `trainer_config`。
- **底部的 `apply_fsdp_turbo(trainer_config, turbo_config)`**：一行兼容入口（做一下 `isinstance` 检查后转调 `turbo_config.apply(trainer_config)`）。

### 2.3 [`npu_compat.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/npu_compat.py)（17 行）

```python
def ensure_npu_compat(param_groups: list[dict[str, Any]]) -> None:
    if not any(
        p.device.type == "npu" for group in param_groups for p in group["params"]
    ):
        return

    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(fallback_module=torch.get_device_module("npu"))
```

- **它解决什么问题**：`FSDPTurbo` 优化器内部用 `torch.accelerator.*` 创建搬运流（Stream）和查显存。如果不提前初始化，在 TorchTitan-Ascend 里可能走错实现；如果按 `FSDPTurbo` 默认无参初始化，又会偷偷拉起 `transfer_to_npu` 改写全进程的 `torch.cuda`。
- **我们的做法**：先看参数是不是真在 NPU 上（纯 CPU 单测直接跳过）；真在 NPU 上才显式传 `fallback_module=torch.npu`，**只把 `torch.accelerator` 指向原生 `torch.npu`，不碰 `torch.cuda`**。

### 2.4 [`override_utils.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/config/override_utils.py#L50-L71)（框架里唯一修改的文件）

只给已有的 `swap_override()` 加了一个可选参数 **`kwargs: dict[str, Any] | None = None`**（和同文件隔壁的 `add_override()` 对齐）：
- 以前 `swap_override` 只能塞纯字符串 `"a.b.func"`（默认新 override 不带参数）；
- 现在传了 `kwargs` 就能塞元组 `("a.b.func", {"swap": True, "gram_ns": False})`。
- 默认 `kwargs=None`，100% 兼容所有已有调用方。

---

## 三、特性 1：`AdamWSwap`（25–40 min）

打开 [`adamw_swap/__init__.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/adamw_swap/__init__.py)（164 行），**从下往上**顺着执行顺序看，就 4 块：

### 3.1 `apply_adamw_swap(trainer_config, opts)`（登记便签）
- 先 `draft = copy(trainer_config)` + `draft.override = replace(trainer_config.override)`：复制一份再改，防止多个派生 recipe 共用同一个 `override` 对象互相污染。
- 调 `add_override(draft, fsdp_turbo_adamw_swap, kwargs=asdict(opts))`：列表里没有就追加，已经有了就返回 `False` 并抛 `ValueError`（防止重复登记）。

### 3.2 `fsdp_turbo_adamw_swap(cfg, **kwargs)`（换 Config 类）
- 头上挂着 `@override(target=OptimizersContainer.Config, exact=True)`。
- 内部用 TorchTitan 自带的 `derive(cfg, FSDPTurboAdamWSwapOptimizersContainer.Config, adamw_swap=AdamWSwapConfig(**kwargs))`：把旧配置的所有字段原样抄过来，把类型换成我们的子类，再多填一个 `adamw_swap` 字段。

### 3.3 `FSDPTurboAdamWSwapOptimizersContainer.Config.__post_init__`（前提校验）
检查 3 个硬条件（不满足直接报错）：
1. 配方里只能有 **1 个**优化器且必须是原生 `AdamW.Config`；
2. `fused=True` 且 `foreach` 为 `None` 或 `False`；
3. `moment_dtype == "parameter"`。

### 3.4 `FSDPTurboAdamWSwapOptimizersContainer.__init__`（真正替换）
干了 4 件很巧的事：
1. **找预取挂点（可选）**：如果配了 `prefetch_states_at_backward="*layers.0*"`，在模型里找到名字匹配的那一层。
2. **先借原生 `AdamW` 算好参数分组**：
   - `super().__init__(config, model_parts=model_parts)` —— 原生 `AdamW` 刚创建时**还没分配动量显存**，只是帮你把 weight decay、lr、参数分组全按 TorchTitan 规则算好了！直接白嫖它的 `param_groups`。
3. **调 `ensure_npu_compat(groups)`，然后原地换掉 `self.optimizers[0]`**：
   - 删掉 `prefetch_states_at_backward`（我们自己用）和为 `None` 的 `chunk_numel`，其余参数直接透传给 `AdamWSwap(groups, **kwargs)`。
4. **挂反向预取 hook（可选）**：
   - `prefetch_module.register_full_backward_pre_hook(prefetch_states)` —— 反向传播刚进这一层时，提前把 CPU 上的优化器状态搬回 NPU。
5. **Checkpoint 与资源释放**：
   - `state_dict()` / `load_state_dict()` 直接抛 `NotImplementedError`（防静默存错）；
   - `close()` 负责摘掉 hook 并调 `swap.close()`（`_closed` 防重复关闭）。

---

## 四、特性 2：`Turbo Muon`（40–55 min）

打开 [`muon/`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/muon/)。**别慌！它一共 620 行，但真正的接入骨架只有 ~100 行，跟 `adamw_swap` 套路一模一样。**

### 4.1 先看 `Muon` 的 3 个核心差异（对比 `AdamWSwap`）

1. **支持“模型原生混合优化器”**（例如 `kimi_k3_7b_npu`：99.4% 的 2D 权重用 `DistMuon`，0.6% 的 embedding/norm 用 `AdamW`）：
   - `FSDPTurboMuonOptimizersContainer.__init__` 会遍历 `config.optimizers`：
     - 遇到 `DistMuon.Config` → 包成 `_MuonBuilderConfig` 换成 `FSDPTurbo Muon`；
     - 遇到 `AdamW.Config` → **原样保留不动！**
2. **用 `swap_override()` 替换 `npu_dist_muon`**：
   - 有些配方（如 `deepseek_v4_1`）默认挂了 `torchtitan_ascend.overrides.dist_muon.npu_dist_muon`（给 `DistMuon` 打的小补丁，支持每步不同的 NS 系数和 `"match_rms_adamw_dsv4"`）。
   - `apply_muon()` 先尝试 `swap_override(..., remove=npu_dist_muon, add=fsdp_turbo_muon, kwargs=kwargs)`；如果原列表没有 `npu_dist_muon`（如 `kimi_k3_7b_npu`），就退回普通的 `add_override()`。
3. **Checkpoint 规则不同**：
   - **`swap=False`**（动量在 NPU 上）：**支持 checkpoint**！通过 `optimizer.materialized_optimizer_state()` 上下文把分散的动量物化汇总给 TorchTitan。
   - **`swap=True`**（动量在 CPU 上）：直接抛 `NotImplementedError`。

### 4.2 读懂 `muon/__init__.py` 里的“翻译”函数

TorchTitan 和 FSDPTurbo 对同一个概念用了不同的参数格式，所以有几个小翻译函数：
- **`_resolve_ns_schedule()`**：把 TorchTitan 的 `ns_coefficients`（每步的系数元组列表）翻译成 FSDPTurbo 的 `(hybrid_ns: bool, ns_steps: int)`。
- **`_MATCHED_ADAMW_RMS`**：查表翻译 `"match_rms_adamw" → 0.2`、`"match_rms_adamw_dsv4" → 0.18`。
- **`MuonConfig.gram_ns` 默认为 `False`**：因为 `gram_ns=True` 此前在 A2 出过 NaN、A5 上挂起过。
- **`_validate_storage()`**：安检门。检查每个权重最多只有 **1 个按行切分轴**（`dim == ndim - 2`），遇到 `Shard(1)`（按列切分）或双轴行切分直接报错拦住。

### 4.3 为什么多了 `block_shard.py` 和 `matrix_batch.py`？（重点！）

这两个文件共 216 行，都是从已验证的 Kimi K3 / DeepSeek V4.1 适配里直接复用的（`HyperParallel` 的 Muon 适配也写了同样的 `BlockShard` 翻译）：

1. **[`block_shard.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/muon/block_shard.py)（120 行）**
   - **背景**：像 `deepseek_v4_1`（`wq_b`/`wkv`/`wo_a`）和 `qwen3_8_flash_next`（`in_proj_q/k/v`、`wq/wk/wv`），会把多个独立的小矩阵竖着拼成一个大矩阵（比如 4 个 `[64, D]` 拼成 `[256, D]`），然后在 `DistMuon.Config.compute_sharding_by_fqn` 里贴上 TorchTitan 专有的 **`BlockShard(dim=0, block_sizes=(64,))`** 标签。
   - **不适配会怎样**：`FSDPTurbo Muon` 默认的 `DenseParamGroup` 会把 `[256, D]` 当成 **1 个大矩阵** 算更新和学习率缩放，结果跟原生 `DistMuon` 对不齐（静默算错）。
   - **怎么适配**：通过 `FSDPTurbo` 留的 `@register_muon_param_group` 扩展口注册 `TorchTitanBlockShardParamGroup`：
     - `discover()`：只认领带 `BlockShard` 的 2D 参数；
     - `describe()`：按 `block_sizes` 拆成多个 `ParamUnit(row0=..., rows=...)`；
     - `compute()`：调批量版 `zeropower_via_newtonschulz5_batched` + `match_update_rms`；
     - `effective_lr()`：直接返回 `lr * matched_adamw_rms`（避免用大矩阵形状重复缩放）。

2. **[`matrix_batch.py`](https://gitcode.com/wangjinyi6/torchtitan-ascend/blob/22855e33/torchtitan_ascend/extensions/fsdp_turbo/muon/matrix_batch.py)（96 行）**
   - **背景**：MoE 专家权重是 3D/4D 的（比如 `[32个专家, 8, 4]`），类比高维矩阵乘 `[B, T, C]`：**前面的维度只是编号，最后两维才是要交给 Muon 算的矩阵**。
   - **怎么适配**：注册 `TorchTitanMatrixBatchParamGroup`，把前导维度展平成一个个 `MatrixBatchUnit`，逐个矩阵算更新。

> **按需注册**：两个文件都加了 `@cache` 和锁，**只有模型里真出现 `BlockShard` 或专家批量权重时才会被调用**。

---

## 五、汇报速答卡（55–60 min）

### Q1：为什么不直接用 FSDPTurbo 原生的 `FSDPTurbo(config, model)`？
原生 `FSDPTurbo.__init__` 会接管并行切分、重计算、量化等整套生命周期，和 TorchTitan `Trainer` 冲突；而且 `AdamWSwap` / `Muon` 本身也不在它的 `__init__` 里。我们只借鉴它“一个顶层入口配所有特性”的体验。

### Q2：为什么 `muon/` 有 620 行这么多？
真正的后端接入骨架只有 **~100 行**（和 `adamw_swap` 差不多）。多出来的是 `block_shard.py`（120 行）、`matrix_batch.py`（96 行）和参数映射/校验，用来适配 `deepseek_v4_1` / `qwen3_8_flash_next` / `kimi_k3` 的融合权重与专家权重布局。`HyperParallel` 的 Muon 适配也写了同样的 `BlockShard` 翻译逻辑。

### Q3：这套方案支持命令行 `--override` 吗？
**支持！** 底层 `fsdp_turbo_adamw_swap` 和 `fsdp_turbo_muon` 都是标准 `@override` 函数，可以直接传 `--override 'torchtitan_ascend.extensions.fsdp_turbo.muon.fsdp_turbo_muon={"swap": true, "gram_ns": false}'`（注意：若原配方已挂 `npu_dist_muon`，如 `deepseek_v4_1`，推荐走 `FSDPTurboConfig.apply()` 自动摘除它）。

### Q4：为什么删掉了运行期参数版本检查（`_swap_kwargs` / `_check_muon_kwargs`）？
参考 `Ascend/FSDPTurbo!718`（已合入），接口兼容性检查已统一放到 `FSDPTurbo` 仓的 `tests/unit_tests/compatibility/test_torchtitan_ascend.py` 维护，适配器里不再重复写 `inspect.signature` 反射逻辑（后续需在 `FSDPTurbo` 仓补上 `AdamWSwap` / `Muon` 用例）。

### Q5：8 卡实测性能收益怎么样？
- **Kimi K3 7B · Turbo Muon（8 × A5 / 950DT，GA=8，`gram_ns=False`）**：
  - `noswap`：`optimizer.step()` 从 `261.3 ms` → **`176.3 ms`（−32.53%）**，整步吞吐 **`+2.56%`**，显存持平。
  - `swap=True`：`optimizer.step()` 为 **`224.3 ms`（−14.15%）**，整步吞吐 **`+0.49%`**，Peak Alloc HBM 省 **`1.726 GiB/卡`（9.06%）**。
- **Qwen3 8B · AdamWSwap（8 × A2 / 910B3，GA=8）**：
  - `adamw_swap_only`：Peak Alloc HBM 省 **`4.535 GiB/卡`**，吞吐 **`−4.34%`**（GA=1 纯 fused AdamW 10 步确定性 `loss`/`grad_norm` 最大误差 **`0.0`**）。

### Q6：合入 `v0.4.0` 和 `main`（TorchTitan 0.5.0）有什么区别？
- **对 `v0.4.0`**：**零冲突、直接合入**（当前 PR !500 就是给 `v0.4.0` 的）。
- **对 `main`（0.5.0）**：`merge-tree` 零文本冲突，但运行时会因 `0.5.0` 的 **3 处签名变更**报错（`enable_cuda_graph` → `enable_accelerator_graph`，新增 `parallelism_context: ParallelismContext | None = None`，另注意 `!580` 门禁禁止 `extensions` 反向导入 `overrides.dist_muon`）。合入 `main` 时从最新 `upstream/main` 单拉适配分支处理即可。

---

## 附：下一步快速检查清单

- [ ] PR !500（`v0.4.0`）CI 跑通 `tests/torchtitan-ascend/unit_tests/cpu/extensions/test_fsdp_turbo_*.py`
- [ ] 在 `Ascend/FSDPTurbo` 的 `tests/unit_tests/compatibility/test_torchtitan_ascend.py` 补 `AdamWSwap` / `Muon` 兼容性测试
- [ ] 另拉 `main`（0.5.0）适配分支，适配 `enable_accelerator_graph` / `parallelism_context` 并处理 `!580` 架构门禁（`extensions` → `overrides.dist_muon`）
- [ ] 与同事跟进 `!589`（v0.4.0）/ `!549`+`!580`（main）的 `OpReplay` 目录对齐，后续直接接进 `FSDPTurboConfig`
