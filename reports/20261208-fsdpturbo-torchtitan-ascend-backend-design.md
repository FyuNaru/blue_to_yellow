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

    class FSDPTurboRuntime {
        <<FSDPTurbo>>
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
    FSDPTurboBackend ..> FSDPTurboRuntime : 按需导入与NPU兼容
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

## 5. 关键步骤与约束说明

1. **怎么打开（全部默认关闭，分两种方式）**：
   - **能走 `@override` 的组件**（优化器、Loss 等）：支持命令行 `--override` 临时开启，或在启动配方里调用 `enable_fsdp_turbo_xxx(config)`（可自动处理如 `npu_dist_muon` 的 override 冲突）。
   - **不能走 `@override` 的功能**（并行引擎、重计算联动）：在启动配方里替换配置子类（如 `FSDPTurboParallelismConfig`）或手动调用 `enable_xxx(config)`。
2. **阶段 1 不导入 `fsdp_turbo`**：任何文件顶部禁止 `import fsdp_turbo`，只在阶段 2 真正走到生效点时通过 `backend.load_symbol()` 按需加载对应子模块；没装包时给出统一的安装提示。
3. **公共层与特性层彻底解耦**：`backend.py` 不包含任何具体特性的 `build` 逻辑，只提供按需加载、NPU 兼容（严禁触发 `transfer_to_npu`）、版本参数检查与共享 `SwapManager`；后续新增特性只需新增独立适配文件与单测，**无需改动 `backend.py`**。
4. **阶段 3 训练每步不经过 `backend`**：进入训练循环后直接调用 `FSDPTurbo` 自身实现，没有额外开销；多个显存特性（如 `ActStash` + `OpReplay`）共用 `backend` 管理的同一个 `SwapManager`。
5. **跨模型约束与边界**：后端代码禁止写 `if model == ...` 分支（层匹配统一用 `fqns`）；开启 Swap 后暂不支持优化器 Checkpoint（需关闭），退出或出错时通过 `close()` 统一移除 Hook 并释放底层资源。

```bash
# 启用示例 1：命令行按需开启（不改任何配方）
--override 'torchtitan_ascend.extensions.fsdp_turbo.optim.muon.fsdp_turbo_muon={"swap": true}'
```

```python
# 启用示例 2：启动配方中开启（可自动替换冲突的 override）
from torchtitan_ascend.extensions.fsdp_turbo.optim import enable_fsdp_turbo_muon
enable_fsdp_turbo_muon(config, swap=True)
```
