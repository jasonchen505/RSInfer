# 热改模型增删或重命名 `WeightDecl` 时，`WeightStore.declare` 残留旧键导致重载与撤回双双失败（`change.recovery_required`）

- 日期：2026-12-15
- 报告人：`skywong14`（在 H200 上对 64 层 `Qwen/Qwen3.5-27B` 进行引擎在线热改实验，并以纯 CPU 端到端测试独立复现）
- 状态：已修（本 PR）
- 引擎：
  - GPU 复现环境：NVIDIA H200（143 GiB），64 层 `Qwen/Qwen3.5-27B`（BF16），`deploy/rsinfer.py serve --cuda-graph required --graph-memory-bytes 2147483648 --max-rows 64 --max-context 32768 --hicache-size 24`。
  - CPU 最小复现环境：`TorchEagerPlatform(cuda=False)` 下的 `UnitRuntime` 与 `ControlClient.apply()`（包含 `core.state.holder`、`core.state.weights` 和单个 `model@1` 单元）。
- 变更：
  1. **代码热改融合/重命名权重**：在运行中的引擎上，将模型单元声明的两个权重（如 `in_proj_qkvz` 与 `in_proj_ba`，或最小复现中的 `w1`、`w2`）合并为单个连续权重（`in_proj_qkvzba` / `w12`），同步更新 `load_weights` 后执行 `control apply`；
  2. **配置热改开关投机解码**：在不含 `mtp.*` 权重的 checkpoint 上执行 `control apply --config '{"spec.algorithm": "eagle"}'`（或开启后热关闭 `spec.algorithm: "eagle" -> ""`）；
  3. **错误权重名撤回**：热改模型时引入一个 checkpoint 中不存在的新 `WeightDecl` 名字，期望 `load()` 报错并自动撤回到旧模型。
- 现象：
  - 场景 1（合法权重融合 `w1, w2 -> w12`）：冷启动完全正常，但在线 `apply` 时正向加载与自动撤回双双失败，控制面落入 `change.recovery_required`，后续一切 `apply` 被拒，必须重启引擎：
    - 正向失败：`models.demo | load | unit.not_active | RuntimeError: the checkpoint at ... has no weights for ['w1', 'w2']`（同时峰值显存分配了 `w1 + w2 + w12` 双份副本）；
    - 撤回再次失败：`rollback | escalate.restart_process | reload rolled back, but units did not come back: models.demo is FAILED: RuntimeError: the checkpoint at ... has no weights for ['w12']`。
  - 场景 2（配置热开关投机解码）：在无 `mtp.*` 的 checkpoint 上热开 `spec.algorithm="eagle"` 同样因 12 个未填充的 `mtp.*` 残留键导致 `_rollback` 崩溃；而热关 `spec.algorithm=""` 时虽提交成功，但 12 个 `mtp.*` 张量永久泄漏在 `WeightStore` 中，挤占后续 `holder.size()` 分给 KV 页与状态槽的显存预算。
  - 场景 3（写错名字触发撤回）：正向失败后，残留的新键同样炸穿 `_rollback`，无法回到原本正常工作的旧模型。
- 期望：
  - `model@1` 在 `start()` 中传入的是当前模型的完整权重集合：热改后结果应与同样代码/配置冷启动等价（已移除的旧权重应先释放再分配新权重，避免双倍显存峰值）；
  - 当新版本在 `load()` 或后续状态池初始化中失败时，`UnitRuntime._rollback()` 重新加载旧模型并调用 `declare(old_decls)` + `load()` 应当干净撤回（`unit.rolled_back`、`recovery_required: false`），旧单元继续正常服务。
- 复现：`tests/units/core/test_weights.py`。
- 绕过：修复前只能保持热改前后 `WeightDecl` 名字集合严格不变，一旦触发 `change.recovery_required` 只能冷重启引擎。

## 原因

1. **`WeightStore.declare` 只增改、不清理已移除的名字：**
   [2026-11-13](2026-11-13-a-weight-dtype-change-runs-out-of-memory-and-its-rollback-is-unconfirmed.md) 与 2026-11-16 的修复只覆盖了“权重名字集合不变、原地修改 `dtype` 或 `shape`”的场景（`decls = [d for d in decls if self.decls.get(d.name) != d]`）。先前声明过但不在本次 `decls` 中的名字一直留在 `self.decls`、`self.tensors`、`self.buffers_` 和 `self.filled` 中：
   - 正向融合/删减权重时，`fill()` 按 `set(self.decls) - loaded` 检查完整性，新 loader 不再加载已被替换的旧键，立即抛 `RuntimeError`；若在 `weights.path == ""` dummy 模式下则静默泄漏旧缓冲区；
   - 撤回重载旧模型时，失败尝试刚塞进 `self.decls` 且尚未进入 `self.filled` 的新键同样不会被旧模型的 `declare(old_decls)` 清掉，迫使旧模型重新走 `fill()` 并在 `set(self.decls) - loaded` 上二次崩在残留新键上。
2. **两个紧耦合的回滚数据一致性隐患：**
   - **`fill()` 半途失败后的脏张量残留**：`load_weights` 原地覆写 `self.tensors`。若失败的新 loader 在抛错前已经原地改写了某个同名保留张量（如共享权重或原地重排过的专家表），仅在 `declare()` 中删掉新增键会使撤回时 `set(self.decls) <= self.filled` 仍为 `True`，导致旧模型跳过重填、带着半截脏数据继续服务；
   - **`load()` 写死 `self.fill(self.path)` 冲掉已提交的 `refit`**：`Refit.execute()` 更新的是 `self.source` / `self.loaded_from` 而不改初始 `self.path`。一旦引擎做过 `refit`（特别是从 `weights.path == ""` dummy 权重热刷成真实 checkpoint），后续任何触发 `load()` 的原地重载或回滚都会错误读回初始 `self.path`。

## 修复

仅修改状态单元 `engine/core/state/weights/unit.py`（不在 `engine/framework.toml` 框架核心内）：

- **`WeightStore.declare`**：先将 `decls` 物化为列表并校验无重复名字；找出不再声明的 `removed = [name for name in self.decls if name not in seen]` 与属性变化的 `changed`，在 `torch.cuda.empty_cache()` 和分配任何新缓冲区**之前**统一弹出并释放 `removed` 与 `changed`（单副本内存峰值），同时在原本已有声明时递增 `self.generation`。
- **`WeightStore.fill`**：先校验 `safetensors_files(path)`（路径错误尚未触碰张量时不破坏 `self.filled`），在实际原地改写 `self.tensors` 之前执行 `self.filled.clear()`，确保半途失败后的回滚必定重填干净权重。
- **`WeightStore.load`**：改为 `self.fill(self.source if self.loads else self.path)`，在原地重载和回滚中保留已提交的 `refit` 来源。
- **回归测试**：`tests/units/core/test_weights.py`。
