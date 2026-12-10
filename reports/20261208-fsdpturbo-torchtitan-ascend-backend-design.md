# FSDPTurbo 统一后端接入 `torchtitan-ascend` 架构设计方案

> 目标仓库：`torchtitan-ascend`（TorchTitan `v0.4.0`） | 底层依赖：`FSDPTurbo`（可选，默认关闭）  
> 目标：不改上游 `torchtitan`、不改 `FSDPTurbo`、不改模型代码，在 `extensions/fsdp_turbo/` 下统一接入各种 `FSDPTurbo` 特性。

---

## 1. 目录结构

```text
torchtitan_ascend/extensions/fsdp_turbo/
├── __init__.py              # 导出公开接口（不导入 fsdp_turbo）
├── backend.py               # 公共后端单例：特性登记、按需加载、NPU 兼容、版本检查、共享资源
├── optim/                   # 优化器相关特性（各自独立，可单开或组合）
│   ├── adamw_swap.py        #   AdamWSwap 适配
│   ├── muon.py              #   FSDPTurbo Muon 适配（自带 swap 开关）
│   └── container.py         #   统一优化器容器与组合入口
├── loss/                    # [规划] 融合 CCE Loss 等损失函数特性
├── memory/                  # [规划] ActStash / OpReplay 等激活显存特性
└── parallel/                # [规划] Custom FSDP / VP 等并行引擎特性

tests/
├── test_fsdp_turbo_backend.py         # 公共后端单测
└── test_fsdp_turbo_<feature>.py       # 各特性独立单测
```

---

## 2. 核心类图

```mermaid
classDiagram
    class FSDPTurboFeature {
        +str name
        +str target
        +str description
    }

    class FSDPTurboBackend {
        -dict features
        -object swap_manager
        +register_feature(feature)
        +list_features()
        +load_symbol(module_path, attr_name)
        +ensure_npu_accelerator()
        +check_supported_kwargs(target, kwargs)
        +get_swap_manager(cfg)
    }

    class FSDPTurboOptimizersContainer {
        +Config config
        +list optimizers
        +list hook_handles
        +state_dict()
        +close()
    }

    class FSDPTurboMuonOptions {
        +bool swap
        +float mem_fraction_static
        +validate_config(cfg)
        +build(model, cfg, params)
    }

    class FSDPTurboAdamWSwapOptions {
        +float mem_fraction_static
        +str prefetch_states_at_backward
        +validate_config(cfg)
        +build(optimizer)
    }

    class FSDPTurboParallelismConfig {
        +str fsdp_mode
        +apply_parallelism(model, mesh)
    }

    class FSDPTurbo {
        <<外部依赖>>
        +AdamWSwap
        +Muon
        +SwapManager
        +CustomFSDP
    }

    FSDPTurboBackend "1" o-- "*" FSDPTurboFeature : 登记特性
    FSDPTurboOptimizersContainer *-- FSDPTurboMuonOptions
    FSDPTurboOptimizersContainer *-- FSDPTurboAdamWSwapOptions
    FSDPTurboOptimizersContainer ..> FSDPTurboBackend : 获取底层类与公共能力
    FSDPTurboParallelismConfig ..> FSDPTurboBackend : 获取底层类与公共能力
    FSDPTurboBackend ..> FSDPTurbo : 按需导入与NPU兼容
```

---

## 3. 核心类与职责清单

| 类 / 模块 | 主要字段 | 主要方法与职责 |
| --- | --- | --- |
| **`FSDPTurboFeature`**<br />`backend.py` | `name`、`target`、`description` | 记录已接入特性的基本信息，方便统一查询和防止重复注册。 |
| **`FSDPTurboBackend`**<br />`backend.py`（单例） | `_features`（特性表）、`_swap_manager`（共享交换池） | 只提供通用能力，不耦合具体特性：<br />`register_feature()` / `list_features()`：特性登记与查询；<br />`load_symbol(mod, attr)`：按需导入 `fsdp_turbo` 子模块；<br />`ensure_npu_accelerator()`：统一处理 NPU 设备与异步流兼容；<br />`check_supported_kwargs()`：通用的版本参数检查；<br />`get_swap_manager()`：统一管理多个特性共用的异步流与显存池。 |
| **`FSDPTurboOptimizersContainer`**<br />`optim/container.py` | `Config(muon, adamw_swap)`、`optimizers`、`hook_handles` | `@override` 替换示例：替换原生 `OptimizersContainer.Config`，复用原生参数分组，统一管理反向预取 Hook、Checkpoint 拦截和 `close()` 资源清理。 |
| **`FSDPTurbo<Feature>Options`**<br />`optim/muon.py`、`adamw_swap.py` 等 | 该特性对外开放的参数（如 `swap`、`mem_fraction_static` 等） | `validate_config()`：启动前做参数和兼容性检查；<br />`build()`：调用 `backend` 拿到目标类并完成兼容检查后，自行创建对应的 `FSDPTurbo` 实例。 |
| **`FSDPTurboParallelismConfig` / Hook 入口**<br />`parallel/`、`memory/` *(规划)* | 并行模式、目标层 `fqns` 规则等 | 非 `@override` 扩展示例：继承 `ParallelismConfig` 或提供 `enable_fsdp_turbo_xxx(config)`，在模型并行化/重计算阶段生效并复用 `backend` 能力。 |

---

## 4. 调用时序图

```mermaid
sequenceDiagram
    participant T as TorchTitan 框架
    participant A as 特性适配器
    participant BE as FSDPTurboBackend
    participant FT as FSDPTurbo

    Note over T,FT: 阶段 1 - 构建与改写 Config 树 (只导入适配层 不导入 fsdp_turbo)
    T->>A: 导入启用的特性模块
    A->>BE: register_feature() 登记特性
    T->>A: 应用 override 或配置入口
    A->>A: validate_config() 参数与兼容性检查

    Note over T,FT: 阶段 2 - Config 树实际 build 生效 (首次按需导入 fsdp_turbo 具体类)
    T->>A: 进入生效点 (如组件 build 或模型并行/重计算)
    A->>BE: load_symbol() 请求目标类并做兼容与版本检查
    BE->>FT: 按需导入目标模块并完成运行环境兼容
    A->>FT: 创建或复用底层特性实例
    A->>T: 将特性接入模型或训练流程 (如替换组件或挂接 Hook)

    Note over T,FT: 阶段 3 - 训练主循环 (直接调用 FSDPTurbo 不经过 Backend)
    T->>FT: 前向 反向与更新直接调用 FSDPTurbo

    Note over T,FT: 阶段 4 - 退出与异常清理
    T->>A: close() 清理已挂接的资源与状态
```

---

## 5. 核心机制说明（关键问题解答）

### Q1：特性怎么打开？不能走 `@override` 的特性怎么接？
TorchTitan 的配置树里有**两种 `Config`**，所有 FSDPTurbo 特性均**默认关闭、按需开启**：
- **带 `.build()` 的组件配置（继承 `Configurable.Config`，如优化器、Loss、Attention）**：
  - 走 `@override` 替换，支持 **命令行 `--override`** 临时开启，或在启动配方里调用 **`enable_fsdp_turbo_xxx(config)`** 固化（可自动替换冲突的 override，如 `npu_dist_muon`）。
- **不带 `.build()` 的纯参数配置（普通 `@dataclass`，如 `ParallelismConfig`、`ActivationRematConfig`）**：
  - 不能走 `@override`，由框架各阶段流程直接读取字段。
  - 接入方式（参考仓内已有的 `HyperParallel`）：**后端侧**在 `torchtitan_ascend/patches/` 对应衔接点一次性加极薄的 `isinstance` 转发 patch（不影响原生路径）；**使用侧**在启动配方里替换配置子类（如 `config.parallelism = FSDPTurboParallelismConfig(...)`）即可生效。

### Q2：`FSDPTurboBackend` 什么时候创建？开多个特性会建多个吗？
- **什么时候创建**：第一次导入任意特性适配器（执行 `from ..backend import get_backend`）时，创建模块级空单例 `_BACKEND = FSDPTurboBackend()`；不开任何特性时不会创建。
- **全进程唯一**：无论同时开启多少个特性，调用 `get_backend()` 拿到的都是**同一个实例**，从而保证 NPU 环境兼容只做一次、多个显存特性共用同一个 `SwapManager`。
- **与具体特性解耦**：`backend.py` 不包含任何具体特性的 `build` 代码，只放通用工具能力（登记、按需加载、NPU 兼容、版本参数检查、共享交换池），后续接新特性**无需改动 `backend.py`**。

### Q3：按需加载具体是怎么分两拍生效的？
- **第 1 拍（构建/改写 `Config` 树，不导入 `fsdp_turbo`）**：
  - 命令行传入 `--override '模块路径.函数名={...}'` 后，框架执行 `apply_overrides` 时按最后一个 `.` 拆出模块路径并 `import` 特性文件，触发特性登记、替换 `Config` 节点和参数检查；此时完全不碰 `fsdp_turbo` 和 NPU。
- **第 2 拍（`Config` 树实际 `.build()` 或并行化生效，首次导入 `fsdp_turbo`）**：
  - 框架走到具体组件 `.build()`（如 `config.optimizer.build()`、`config.loss.build()`）或模型并行化入口时，特性适配器主动调用 `backend.load_symbol()`，才首次真正导入 `fsdp_turbo` 里对应的具体类，并完成 NPU 兼容（严禁触发 `transfer_to_npu`）和版本检查。

### Q4：每新接入一个特性，实际要新增哪些代码？
- **能走 `@override` 的特性**：新增 1 个独立特性模块 + 1 个单测文件 + `__init__.py` 补导出（**不动上游 `torchtitan`、不动 `FSDPTurbo`、不动模型代码、不动 `backend.py`**）。
- **不能走 `@override` 的特性**：除上述文件外，在 `torchtitan_ascend/patches/` 对应衔接点补一层极薄的转发判断。

### Q5：训练热路径开销与当前边界
- **零额外调度开销**：进入训练循环（阶段 3）后，前向、反向与更新直接调用 `FSDPTurbo` 自身实现，不再经过 `FSDPTurboBackend`。
- **跨模型与资源边界**：后端禁止写 `if model == ...` 分支（层匹配统一走 `fqns`）；涉及 Hook（如反向预取）时保存句柄并在 `close()` 中统一 `handle.remove()` 清理；开启 Swap 后暂不支持优化器 Checkpoint（需关闭）。

```bash
# 启用示例 1：命令行按需开启（不改任何配方）
--override 'torchtitan_ascend.extensions.fsdp_turbo.optim.muon.fsdp_turbo_muon={"swap": true}'
```

```python
# 启用示例 2：启动配方中开启（可自动替换冲突的 override）
from torchtitan_ascend.extensions.fsdp_turbo.optim import enable_fsdp_turbo_muon
enable_fsdp_turbo_muon(config, swap=True)
```
