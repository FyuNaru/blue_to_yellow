# OpReplay + Turbo Muon 接入前后 Recipe 写法对比

本文对比同一个 `kimi_k3_7b_npu` 配方同时开启 **`OpReplay`（MR !476，`6452fadc`）** 与 **`Turbo Muon`（PR !500，`6f6b1f6`）** 时的两种写法：

- **接入前**：各自独立调用（不把 `OpReplay` 收进 `FSDPTurboConfig`）
- **接入后**：统一收口到 `FSDPTurboConfig`（计划在 MR !476 合入后的 PR 2 中完成）

---

## 一、核心差异速览

| 对比项 | 接入前（独立调用） | 接入后（统一 `FSDPTurboConfig`） |
| --- | --- | --- |
| 用户需要导入的入口 | `apply_op_replay` + `FSDPTurboConfig`（两处） | 仅 `FSDPTurboConfig` + `OpReplayConfig` + `MuonConfig`（同一模块） |
| `replace(config, activation_remat=None)` | 写在 recipe 里 | **仍写在 recipe 里**（显式关闭原生重计算，防止静默覆盖） |
| `apply_op_replay(...)` | 写在 recipe 里 | **收进 `FSDPTurboConfig.apply()` 内部调用**，recipe 不再出现 |
| 调用顺序与返回值 | 用户需要记住 `apply_op_replay` 返回新对象、最好放前面 | `FSDPTurboConfig.apply()` 内部统一接住新对象并处理回滚 |
| 冲突/不支持组合 | 靠各模块各自报错 | 统一在 `FSDPTurboConfig` 入口处校验和展示 `enabled_features` |
| 对 MR !476 的改动 | 零改动 | 零改动（直接调用其 `apply_op_replay`） |

---

## 二、完整 Recipe 对比

### 接入前：分别调用 `apply_op_replay` 和 `FSDPTurboConfig`

```python
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace

from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_ascend.extensions.fsdp_turbo import FSDPTurboConfig, MuonConfig
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_npu
from torchtitan_ascend_recipes.models.op_replay import apply_op_replay


def kimi_k3_7b_op_replay_turbo_muon_npu(
    *,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Kimi K3 7B NPU recipe with both Turbo OpReplay and Turbo Muon enabled."""
    # 1. 先构造原生的 kimi_k3_7b_npu 配置（零改动原配方）
    config = kimi_k3_7b_npu(parallelism=parallelism, attn_backend=attn_backend)

    # 2. 开启 OpReplay（MR !476）：返回新 config，必须接住
    #    调用前需显式关闭原生 activation_remat
    config = apply_op_replay(
        replace(config, activation_remat=None),
        recompute_plan=RecomputePlanConfig(apply_modules=["layers.1"]),
        op_replay_scopes=(
            OpReplayScopeConfig(
                name="attention",
                apply_modules=["layers.1.attention"],
                cache_ops=["torchtitan_ascend.varlen_attention.default"],
            ),
        ),
    )

    # 3. 开启 Turbo Muon（PR !500）：自动把原生的 npu_dist_muon 替换成 fsdp_turbo_muon，
    #    同时保留模型里原生负责 embedding/norm 的 AdamW.Config
    config = FSDPTurboConfig(
        muon=MuonConfig(
            swap=False,
            mem_fraction_static=0.8,
            gram_ns=False,
        )
    ).apply(config)

    return config
```

---

### 接入后：统一通过 `FSDPTurboConfig` 开启

```python
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace

from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.trainer import Trainer

from torchtitan_ascend.extensions.fsdp_turbo import (
    FSDPTurboConfig,
    MuonConfig,
    OpReplayConfig,
)
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_npu


def kimi_k3_7b_op_replay_turbo_muon_npu(
    *,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Kimi K3 7B NPU recipe with both Turbo OpReplay and Turbo Muon enabled."""
    # 1. 先构造原生的 kimi_k3_7b_npu 配置（零改动原配方）
    config = kimi_k3_7b_npu(parallelism=parallelism, attn_backend=attn_backend)

    # 2. 显式关掉原生重计算，确认由 Turbo OpReplay 接管
    config = replace(config, activation_remat=None)

    # 3. 通过统一的 FSDPTurboConfig 一次性开启 OpReplay + Turbo Muon
    return FSDPTurboConfig(
        op_replay=OpReplayConfig(
            recompute_plan=RecomputePlanConfig(apply_modules=["layers.1"]),
            op_replay_scopes=(
                OpReplayScopeConfig(
                    name="attention",
                    apply_modules=["layers.1.attention"],
                    cache_ops=["torchtitan_ascend.varlen_attention.default"],
                ),
            ),
        ),
        muon=MuonConfig(
            swap=False,
            mem_fraction_static=0.8,
            gram_ns=False,
        ),
    ).apply(config)
```

---

## 三、`apply_op_replay(...)` 移到了哪里？

接入后，`apply_op_replay(...)` 不再出现在 recipe 里，而是收口在 `torchtitan_ascend/extensions/fsdp_turbo/fsdp_turbo.py` 的 `FSDPTurboConfig.apply()` 内部：

```python
def apply(self, trainer_config: Trainer.Config) -> Trainer.Config:
    original_override = trainer_config.override
    try:
        if self.op_replay is not None:
            from torchtitan_ascend_recipes.models.op_replay import apply_op_replay

            # 必须接住返回的新 config（内部 deepcopy 并包了一层 WithOpReplay）
            trainer_config = apply_op_replay(
                trainer_config,
                recompute_plan=self.op_replay.recompute_plan,
                op_replay_scopes=self.op_replay.op_replay_scopes,
                swap_plan=self.op_replay.swap_plan,
            )
            original_override = trainer_config.override
        if self.adamw_swap is not None:
            apply_adamw_swap(trainer_config, self.adamw_swap)
        if self.muon is not None:
            apply_muon(trainer_config, self.muon)
    except Exception:
        trainer_config.override = original_override
        raise
    return trainer_config
```

---

## 四、备注

- `replace(config, activation_remat=None)` 故意留在 recipe 侧，由开发者显式确认放弃原生重计算，不在 `FSDPTurboConfig.apply()` 内部静默清空。
- 若要把 Muon 动量也 offload 到 CPU 省显存，将 `swap=False` 改为 `swap=True`（注意此时不支持 optimizer checkpoint）。
- 同时开启 `OpReplay` 与 `AdamWSwap` / `Muon(swap=True)` 时，两边都会使用 CPU pinned 内存，需预留足够的 `swap_plan` 容量和 `mem_fraction_static` 余量。
- 关联分支/MR：
  - PR !500（`feat/fsdpturbo-v5-unified-optim`，`6f6b1f6`）：仅含 `FSDPTurboConfig` + `AdamWSwap` + `Turbo Muon`
  - MR !476（`6452fadc`）：`OpReplay` 重构，提供 `apply_op_replay`
