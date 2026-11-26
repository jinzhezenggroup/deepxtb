# DeepXTB

DeepXTB-SC-DPA4 的本地开发骨架。

本项目以 xTBloom 为 SCC/GFN-xTB 后端，借鉴 DeepMD-kit DPA4/SeZM 的几何表示和条件 fitting，学习相对于 xTBloom 的神经网络能量修正。接口显式支持总电荷 `charge` 和自选自旋多重度 `multiplicity`。

当前仓库处于本地研究实现阶段。严格 SCC 的 native callback、Python/PyTorch
bridge，以及隔离副本中的真正 CUDA
device-side evaluator 均已跑通：支持 unrestricted alpha/beta Hamiltonian 势
注入、变分能量修正、CUDA context-owned 权重上传和固定拓扑 SCC graph。完整
DeepATB 108-function eigenspectrum descriptor、任意 DPA4 ghost-atom shell
tensor 和完整 Pulay 力仍属于后续扩展，因此当前 device evaluator 采用明确的
native-shell diagonal projection 约束，而不是宣称数值上等同于完整 DeepATB。

在没有原生 xTBloom wheel 时，可用 `radial_geometry_features` 生成一个可微的
径向参考几何表示，并用 `ToyBackend` 检查 calculator/电荷自旋接口；这两者只是
开发夹具，不替代最终的 DPA4/SeZM 和 xTBloom SCC bridge。

```python
from deepxtb import ChargeSpinCondition

state = ChargeSpinCondition(charge=-1.0, multiplicity=2)
assert state.uhf == 1
assert state.spin_channels == 2
```

隔离 native bridge 的研究用调用方式如下（需先构建 shared
`xtbloom-deepxtb`，并让 `model.electronic_dim` 等于两倍投影宽度）：

```python
from deepxtb import DeepXTBDPA4Model, NativeSCCBridge, XTBloomBackend

# Recommended fixed DeepATB projection: 108 orbitals/atom, charge+spin = 216 dims.
model = DeepXTBDPA4Model(geometry_dim=19, electronic_dim=216, hidden_dim=128)
bridge = NativeSCCBridge(model, projection_mode="deeptab", force_mode="native")
backend = XTBloomBackend(sc_bridge=bridge)
```

严格 SCC 入口会在返回结果前检查 native 总状态、逐体系状态、收敛标志以及
所有请求输出的有限性；失败会抛出 `SCCValidationError`，并包含成员、迭代次数和
实际 SCC 容差。需要检查有限但未收敛的诊断结果时，可显式调用
`NativeSCCBridge.diagnostic_singlepoint()`；该结果标记为
`scc_validation="diagnostic-only"`，不能进入严格训练，也不会触发自动重试。

要启用真正的 CUDA device-side SCC（不进入 Python callback），使用受限的
native-shell 模式：

```python
model = DeepXTBDPA4Model(geometry_dim=19, electronic_dim=2, hidden_dim=128).double()
bridge = NativeSCCBridge(model, native_backend="cuda-device")
backend = XTBloomBackend(sc_bridge=bridge)
```

该路径支持总电荷和多重度条件，并在 CUDA SCC graph 中直接完成 NN 势/能量；
目前 `electronic_dim // 2 <= 32`，且使用内置径向几何 evaluator。

若已有本地 DPA4/SeZR 几何 backbone，可通过 `geometry_builder` 注入，而不需要
修改或发布 `deepmd-kit`。callable 接收 `(atomic_numbers, positions)` 的
`(batch, natom, ...)` PyTorch tensor，并返回 `(batch, natom, geometry_dim)`；
在 `force_mode="native"` 下该返回值必须保持对坐标可微：

```python
bridge = NativeSCCBridge(
    model,
    geometry_builder=my_dpa4_geometry_builder,
    projection_mode="deeptab",
    force_mode="native",
)
```

训练阶段可以先使用 xTBloom 生成基线，再将参考值减去基线形成 `ΔE` 和
`ΔF` 标签。`TrainingFrame` / `collate_training_frames` 支持不同原子数、
`charge`/`multiplicity` 条件和可选 feature Jacobian；`train_step` 同时优化
能量与力损失，`DeepXTBDPA4Model.save/load` 保存完整结构参数和 dtype：

```python
from deepxtb import (
    ChargeSpinCondition,
    DeepXTBDPA4Model,
    TrainingFrame,
    collate_training_frames,
    load_training_frame,
    save_training_frame,
    train_step,
)

frame = TrainingFrame(
    atomic_numbers=atomic_numbers,
    geometry_features=geometry_features,
    electronic_features=electronic_features,
    condition=ChargeSpinCondition(charge=-1, multiplicity=2),
    energy=delta_energy,
    forces=delta_forces,
    electronic_jacobian=grad_vx,
)
save_training_frame(frame, "dataset/frame-000001.npz")
frame = load_training_frame("dataset/frame-000001.npz")
batch = collate_training_frames([frame])
optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
metrics = train_step(model, batch, optimizer, force_weight=0.1)
model.save("deepxtb-sc-dpa4.pt")
```

`.npz` frame 文件只允许数值数组并以 `allow_pickle=False` 读取；必需字段是
`atomic_numbers`、`geometry_features`、`electronic_features`、`charge`、
`multiplicity`、`energy`，可选字段是 `forces`、`geometry_jacobian`、
`electronic_jacobian` 和 `descriptor_id`。预计算电子特征应携带生成它们的
descriptor identity；`smooth_trace` 模型对缺少 `descriptor_id` 或使用
`spectrum` identity 的特征明确报错，即使两种表示的宽度相同。

这里的 `energy`/`forces` 是相对于 xTBloom 的修正标签，不是高层级总能量和总力；
几何或电子 Jacobian 仍需由数据生成阶段保存。没有 Jacobian 时可以做能量训练，
但不能从预计算特征恢复解析力。

如果参考数据带有 DeepMD 一类的元素能量零点，先在同一批构型上运行 xTBloom
基线，再用元素计数矩阵做最小二乘拟合。返回的偏置可以直接初始化
`model.element_constants`，网络随后只需学习环境相关的剩余修正：

```python
from deepxtb import fit_atomic_energy_offsets

fit = fit_atomic_energy_offsets(
    [frame.atomic_numbers for frame in frames],
    reference_energies,
    baseline_energies,
)
with torch.no_grad():
    model.element_constants.zero_()
    for atomic_number, offset in fit.as_dict().items():
        model.element_constants[atomic_number] = offset
print(fit.rms_before, fit.rms_after, fit.rank)
```

`fit_atomic_energy_offsets` 拟合的是 `reference - baseline`，不额外加入截距；
这样零点定义与逐原子能量表一致。秩不足时 NumPy 返回最小范数解，同时通过
`fit.rank` 暴露组成数据是否足以唯一确定各元素偏置。

预计算特征训练只是可选的预训练/诊断路径。最终的端到端 SCC 训练通过 native
bridge 在每轮 SCC 中实时调用 NN，并将收敛后的完整校正能量连接回 PyTorch：

```python
import torch

from deepxtb import StructureInput, scc_train_step

optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-5)
structure = StructureInput(numbers, positions, charge=-1, multiplicity=2)
metrics = scc_train_step(
    model,
    bridge,
    structure,
    target_energy=reference_total_energy,
    target_forces=reference_total_forces,  # optional; requested only when weighted
    optimizer=optimizer,
    backend=backend,
)
```

`self_consistent_torch` 返回的能量数值与 xTBloom native corrected SCC 结果相同，
但梯度来自最终收敛密度上的 `E_NN` 图，因此 `loss.backward()` 会更新 NN 参数。
该对象明确标记为 `parameter_gradient_surrogate`：只约定驻定态的一阶参数导数，
不提供完整的密度、坐标或高阶导数。严格参数训练要求电子温度为零；有限温度训练
尚未验证，会明确报错。`scc_train_step_implicit` 必须显式提供真正的
`state_objective_fn(state)`，不能直接对该 surrogate 再做一次状态响应修正。

`XTBloomBackend(sc_bridge=bridge)` 默认继承 bridge 的 SCC 设置；显式冲突的
方法、后端、温度、线程数、收敛设置和不支持的 warm start 会在计算前报错。
温度默认单位保持各入口的历史约定：`XTBloomBackend` 使用 Kelvin，
`NativeSCCBridge` 使用底层 ABI 的 `kBT/Hartree`；可通过
`electronic_temperature_unit` 显式指定。内部统一使用 `kBT/Hartree`，调用公开
Python Calculator 时还原为 Kelvin。换算采用公开 pinned native
header 的常数。返回 metadata 同时记录 Kelvin 温度和实际传入的 `kBT/Hartree`。
native 非零温度能量为 Helmholtz 自由能，零温时等于内能；`energy_kind` 请求
必须与此一致。CPU FP64、非周期 GFN2、radial/smooth native-shell 的 CO 数值
验收见 `tests/test_stationary_contract.py`，不代表更广化学域或 CUDA 梯度认证。

默认严格力训练对完整校正 SCC 能量做中心差分（每个结构额外需要
`6 * natom` 次 SCC），这样包含 SCC 响应且同样能对 NN 参数反传；切换到
`force_mode="native"` 后保留原生解析前向力，反向参数梯度仍来自同一完整 SCC
差分图。两种训练模式均需要 `1 + 6 * natom` 次 corrected SCC 和一次 baseline
SCC；只请求能量时各一次。metadata 分别记录 `force_forward_mode`、
`force_parameter_gradient_mode`、坐标差分步长以及实际 corrected/baseline/位移
求解次数。不支持把固定密度 callback 的力导数用作完整自洽训练梯度。

所有训练更新都会先清除旧梯度，检查目标和每个实际参与训练的梯度有限，
确认后才调用 optimizer；冻结分支和当前目标未使用的参数会被明确跳过，
非有限更新会带着 batch/SCC 状态和参数名报错且不会修改参数或优化器状态。
当 `force_weight=0` 时，即使传入力标签也不会请求力导数或 SCC 位移
stencil；`energy_weight=0` 可用于显式的力目标，但两个权重不能同时为零。

对于多个不同原子数的体系，可以使用 `self_consistent_torch_batch` 和
`scc_train_batch_step`。它们不会向 xTBloom 填充虚假 padding 原子，而是逐体系
执行 native SCC、在 PyTorch 中合并能量图，并将力补齐到 `max_atoms` 后用 mask
计算损失。`native_backend="cuda-device"` 时，每个成员的 SCC 数值阶段由
CUDA device-side evaluator 执行；Python 层的 batch API 仍以 ragged 成员为单位
合并训练图。

`NativeSCCBridge` 现在允许 NN 模型位于 CUDA：小型密度/投影张量在 callback 中
搬到 GPU 计算，再将 alpha/beta 势复制回 CPU native SCC。设置
`native_backend="cuda-host-staged"` 时，隔离 xTBloom 还会接受 CUDA context
上的 callback，并在同步调用中显式切换到 context-owned CPU SCC cache；这是一条
可验证的 CUDA-model/CPU-SCC correctness prototype，异步 CUDA enqueue 会明确拒绝。
若需要完全不经过 Python callback 的路径，应设置
`native_backend="cuda-device"`。该模式把扁平 checkpoint 上传到 CUDA context
的 device arena，并在 SCC graph 内计算描述符、势和 NN 能量；当前限制为
native-shell diagonal projection，`electronic_dim // 2 <= 32`，且使用内置径向
几何特征。

当前 device-side evaluator 的力输出尚未包含 NN 的显式几何/Pulay 导数；若要
训练或请求严格解析 NN 力，请使用 `cuda-host-staged`/CPU callback 路径。device
模式请求力时可将 `force_mode="finite_difference"`，这会对完整 device-side
校正 SCC 能量做中心差分。

当 `force_mode="native"` 且请求 `self_consistent_torch(..., request_forces=True)`
时，bridge 使用几何分支和 AO/projection overlap 导数构造原生解析前向力，
其训练参数梯度仍需 `6 * natom` 完整 SCC 中心差分。该解析前向路径需要
geometry builder 对坐标保持 autograd 连接；不满足时应使用
`force_mode="finite_difference"`。无需位移的解析推理和完整力损失训练是不同能力。

`finite_difference` 会对完整校正后的 SCC 总能量做中心差分，包含 SCC 响应，
但速度较慢。`projection_mode="deeptab"` 使用固定的 108-function-per-atom
DeepATB basis；`projection_mode="native-shell"` 保留旧的小维度 shell-aware
兼容路径。

隔离 xTBloom 的 callback 几何缓存按请求懒加载：仅能量/SCC 势训练不会生成
AO/projection 坐标 Jacobian，只有 native force 请求才启用这些导数缓存。
`force_mode="native"` 会通过隔离 xTBloom 的 force callback 加入 NN 几何分支
和 native AO overlap projection 的显式导数；这条路径现在标记为严格 NN 力。
若使用真正的 DPA4 外部 ghost-atom 投影张量，还需要把对应的 shell/Pulay
导数接入同一 callback。
`force_mode="native"` 返回 xTBloom 原生 stationary force 加上当前
shell-aware overlap projection 的 NN 几何/投影修正，已用于本地严格力回归。
解析 DPA4 外部 ghost-atom shell projection、完整 Pulay/Lagrangian force 和
通用 `implicit_adjoint_gradients` 和 `scc_train_step_implicit` 已经实现
CP-SCF 的线性代数和优化器接缝。它们要求后端提供收敛残差函数；当前 xTBloom
native CUDA loop 尚未暴露 residual/Jacobian matvec，因此不会伪装成完整 native
CP-SCF，缺少该 seam 时会显式报错。

`self_consistent_torch` 返回的 `state` 是最终 callback 密度的可微 leaf；后端若能
提供同形状的 `residual_fn(state)` 和真正完整的状态能量
`state_objective_fn(state)`，可以写：

为保证这个 leaf 在下一次 native solve 或 `bridge.close()` 后仍可用，bridge 在保留
energy graph 时会把 native density buffer 复制到自有存储；不保留图的短生命周期
callback 不做这份快照。ragged batch 的每个 `state` 都独立拥有自己的密度快照。

```python
from deepxtb import scc_train_step_implicit

metrics = scc_train_step_implicit(
    model, bridge, structure, target_energy, optimizer,
    residual_fn=my_scc_residual,
    state_objective_fn=my_full_state_energy,
)
```

当前 host-staged xTBloom 只导出 state，不导出 residual/Jacobian，因此这段接口
用于接入独立可微参考或后续 device CP-SCF 实现；缺少 residual 或完整状态目标时
会明确抛出错误，不能把返回的能量 surrogate 直接作为该目标。

详细方案见 [DESIGN.md](DESIGN.md)。开发约束要求不发布或推送 `../xtbloom`、`../deepmd-kit` 的修改。

以下命令使用环境变量指定本地工作区和依赖路径：

```bash
export DEEPXTB_ROOT=/path/to/deepxtb
export XTBLOOM_DEEPXTB_ROOT=/path/to/xtbloom-deepxtb
export DEEPMD_DATA_ROOT=/path/to/deepmd-kit/examples/nopbc/data
export CUDA_HOME=/path/to/cuda
export DEEPXTB_DEEPMD_DATA_ROOT="$DEEPMD_DATA_ROOT"
export DEEPXTB_XTBLOOM_LIBRARY="$XTBLOOM_DEEPXTB_ROOT/build-deepxtb-shared/libxtbloom.so"
export DEEPXTB_XTBLOOM_CUDA_LIBRARY="$XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared/libxtbloom.so"
export XTBLOOM_CPU_LINALG_LIBRARY=/path/to/libscipy_openblas.so
```

Native library selection is explicit. Set the canonical environment variable
for the backend before constructing `NativeSCCBridge` or running a smoke tool;
the bridge selects the CPU variable for `native_backend="cpu"` and the CUDA
variable for either CUDA backend. An explicit `library_path` or `--library`
must resolve to the same file as the selected variable.

Run the dependency doctor before a native calculation. It reports the loaded
library path, SHA-256 identity, required CPU symbols, optional CUDA symbols,
CPU initializer ABI checks (`struct_size` and `api_version`), and an actionable
failure reason without starting SCC:

```bash
python -m deepxtb.native_doctor --kind cpu --json
```

The doctor is a preflight check. A usable symbol set does not by itself count
as native SCC or numerical validation; those checks still require the pinned
published xTBloom build and the requested runtime.

从干净检出构建 CPU 依赖，并验证同库的 GFN2-xTB 零修正能量，见
[CPU reference build and acceptance](docs/native-cpu-reference.md)。

本地检查：

```bash
python -m pytest -q
ruff check deepxtb tests
```

DeepMD-kit 的非周期小分子示例可以用隔离 smoke test 做 device-side SCC
回归；原始 `../deepmd-kit` 数据不会被写入。脚本将 DeepMD 的 Å/eV 数据转换为
xTBloom 的 bohr/Hartree，并根据中性体系电子数选择最小合法多重度（奇数电子
体系为 doublet）：

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:10:00 bash -lc \
  'LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH \
   PYTHONPATH=$DEEPXTB_ROOT \
   python $DEEPXTB_ROOT/tools/test_deepmd_nopbc.py \
   --library \
   $XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared/libxtbloom.so'
```

默认零权重模型用于验证 device evaluator 与 baseline 的数值一致性；加上
`--nonzero-model` 可用固定小幅随机模型验证 NN 修正确实注入 SCC。该数据没有
总电荷/多重度字段，且参考能量包含 DeepMD 的能量零点，因此 smoke test 不把
参考能量与未训练的 xTB/DeepXTB 能量直接当作精度指标。

训练链路另有独立的两步 ragged-batch smoke test。它默认先对 C/H/O 三种组成的
代表帧做元素能量零点最小二乘拟合，再使用 CPU native callback
保持 PyTorch 计算图，包含解析几何/overlap 投影力，并检查梯度与参数更新：

```bash
PYTHONPATH=$DEEPXTB_ROOT \
LD_LIBRARY_PATH=$XTBLOOM_DEEPXTB_ROOT/build-deepxtb-shared:$LD_LIBRARY_PATH \
python $DEEPXTB_ROOT/tools/train_deepmd_nopbc.py
```

`cuda-device` 现在支持 energy 训练，以及不依赖坐标位移的 device-resident
解析 NN 力（`dE/dS` 注入现有 H0/Pulay/integral reverse，几何分支直接累加到
stationary gradient）。force objective 的参数-力混合导数目前仍保留完整 SCC
中心差分训练 fallback（每个结构额外需要 `6 * natom` 次 SCC），以保证训练梯度
正确且可回归；推理/serving 的 `force_mode="native"` 不做任何位移。需要更快的
解析前向力时，可使用 CPU 或 `cuda-host-staged`；CPU 严格力训练仍需上述完整
SCC 差分，不能据此声称实现了解析混合响应。CUDA SCC + host-staged
训练可在 Slurm GPU 上改用 CUDA shared library：

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:10:00 bash -lc \
  'PYTHONPATH=$DEEPXTB_ROOT \
   LD_LIBRARY_PATH=$CUDA_HOME/lib64:$XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared:$LD_LIBRARY_PATH \
   python $DEEPXTB_ROOT/tools/train_deepmd_nopbc.py \
   --native-backend cuda-host-staged \
   --library $XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared/libxtbloom.so'
```

若只训练能量，可直接让 SCC 和参数梯度都走 device-side evaluator：

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:10:00 bash -lc \
  'PYTHONPATH=$DEEPXTB_ROOT \
   LD_LIBRARY_PATH=$CUDA_HOME/lib64:$XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared:$LD_LIBRARY_PATH \
   python $DEEPXTB_ROOT/tools/train_deepmd_nopbc.py \
   --native-backend cuda-device \
   --library $XTBLOOM_DEEPXTB_ROOT/build-deepxtb-cuda129-shared/libxtbloom.so \
   --steps 2'
```

如需在 device-side 路径训练力，在同一命令追加 `--force-training`；训练会启用
完整 SCC 中心差分 stencil 作为混合二阶导 fallback，适合小分子 correctness
smoke test。直接推理解析力则使用 `force_mode="native"`。

## Radial CPU inference bundle

The supported radial CPU path has a separate inference bundle format. It stores
model structure, dtype, output scale, atomic constants, radial cutoff and basis
count, descriptor/projection IDs and projection parameters, supported elements
and charge/multiplicity states, resolved SCC settings, and a name/version
library identity in `metadata.json`. Numeric model tensors are stored in
`weights.npz` with `allow_pickle=False` loading.

Version 2 adds the smooth-trace reference. Set `descriptor_parameters` to the
exact `scale`, `charge_orders` and `spin_orders` used by training, and pair
`pdm-smooth-trace-v2` with `native-shell-active-ao-v2` for mixed AO counts.
`projection_parameters={"shell_sizes": [4]}` declares the storage width;
smooth electronic width is the number of charge plus spin orders per shell.
Legacy spectrum width remains twice the sum of shell sizes. Version 1
spectrum bundles remain readable, with their original explicit configuration.
Load with `load_radial_inference_bundle` and use `correction_from_density`
(supply `active_ao_counts` for V2), or `predict_from_features` (supply the
matching `descriptor_id` for smooth precomputed features).
It rejects unknown representations, malformed tensor names/shapes/dtypes,
object arrays, unsupported charge/multiplicity states, non-finite runtime
inputs, path-only library identities, and CUDA devices.

For real zero-temperature CPU SCC, record `library_identity.library_sha256`
from `inspect_native_library` alongside the library name/version and optional
published source/header identity. `bundle.make_bridge(library_path=...)`
requires the selected file hash to match and pass the C ABI preflight. It
reconstructs the model, radial cutoff, projection width, CPU thread count,
temperature units and SCC tolerances. A feature-only legacy bundle without
that hash cannot establish a native deployment contract. For one structure:

```python
bundle = load_radial_inference_bundle("best")
result = bundle.self_consistent(structure, library_path=library)
print(result.energy.item(), result.metadata["scc_converged"])
```

This entry point computes energy only. Reuse a `make_bridge` result and close
it explicitly for repeated calculations. The bundle's `validate_structure`
checks the declared element/state domain before native dispatch. It preserves
the stationary parameter-gradient surrogate's limitations; no general state
or higher derivative follows from reloading an energy model.

This bundle is a CPU FP32/FP64 inference format for the radial reference path.
The `deeptab-108-v1` representation is not serialized by this format until its
native projection contract is implemented and validated. The bundle does not
serialize callables, native pointers, external DPA4/SeZR geometry, or CUDA
deployment. The legacy `DeepXTBDPA4Model.save` checkpoint remains a training
checkpoint and is not a safe interchange format.
### Structure/reference manifests

The DATA01 reader stores molecular structures and total reference labels in a
versioned JSON manifest with one numeric NPZ file per frame. It is separate
from the legacy feature/delta training-frame format.

Loaded arrays are normalized to bohr, Hartree, and Hartree/bohr. Source
metadata must state the method, source/version, units, energy kind, and
electronic temperature value and unit; the supported unit is kelvin. Charge and
multiplicity are explicit integer inputs, and the manifest schema version must
be an exact integer. Validated atomic-number, coordinate, and force arrays are
defensive copies exposed read-only; coordinate and force arrays must use finite
real numeric dtypes, so booleans, text, object arrays, and complex inputs are
rejected instead of silently coerced or truncated.

    from deepxtb import ReferenceFrame, load_reference_dataset, save_reference_dataset

    frame = ReferenceFrame.from_arrays(
        frame_id="water-000",
        group_id="water",
        atomic_numbers=[8, 1, 1],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, -0.95, 0.0]],
        charge=0,
        multiplicity=1,
        method="reference-method",
        source="published-source",
        source_version="v1",
        position_unit="angstrom",
        energy=-75.0,
        energy_unit="eV",
        electronic_temperature=0.0,
        electronic_temperature_unit="kelvin",
    )
    manifest = save_reference_dataset([frame], "dataset")
    loaded = load_reference_dataset(manifest, require_energy=True)

Force labels can be supplied in eV/angstrom or Hartree/bohr. If a source
stores gradients, set force_convention="gradient" so the reader applies the
force sign conversion. Unlabeled prediction frames keep energy and forces
absent; requested training labels are checked explicitly. The strict reader
rejects correction/delta labels and legacy feature NPZ files. Top-level
metadata, per-frame metadata, and per-frame source-unit mappings are validated
before any NPZ file is written, so an invalid manifest cannot leave a partial
dataset behind.

The [frozen SPICE monomer subset](reference_sets/spice_des_monomers_v1/README.md)
provides real total energies and forces with fixed molecule groups for training,
validation, and test. The offline importer generates a DATA01 manifest from the
versioned, checksum-verified source records.

## Smooth charge-spin reference

The CPU reference path can use PDMDescriptorConfig in smooth_trace mode.
It computes normalized traces of integer powers of each native-shell projected
density matrix and even powers of the spin matrix, so repeated eigenvalues do
not introduce eigenvalue sorting and alpha/beta exchange remains invariant.
The configuration records separate projection and descriptor identities,
normalization scale, power orders, shell sizes, and output width in callback
metadata. Set the model electronic width to len(charge_orders) + len(spin_orders)
per declared projection shell. For molecules with different per-atom AO counts,
select the active AO convention explicitly:

```python
config = PDMDescriptorConfig(
    mode="smooth_trace", projection_id="native-shell-active-ao-v2", scale=4.0
)
model = DeepXTBDPA4Model(19, 8, descriptor_config=config).double()
bridge = NativeSCCBridge(model, native_backend="cpu", projection_mode="native-shell")
```

`pdm-smooth-trace-v2` groups each atom's native overlap columns in native shell
order and uses their actual count to normalize charge and spin traces. Extra
columns are masked in the projected density and carry zero coordinate
derivative. Increasing the storage width with `projection_width` leaves the
descriptor unchanged for fixed active columns and densities. The callback
reports `active_ao_counts` in atom order alongside `shell_sizes` (the storage
width). Direct density calls supply the counts explicitly and can share one
projection layout across leading density batch axes. Native ragged batches
build the layout separately for each member.

The original `native-shell-v1` / `pdm-smooth-trace-v1` keeps its uniform-width
normalization and rejects mixed AO counts and storage padding in native SCC.
The V2 bridge requires CPU SCC and CPU model tensors, and the CUDA device
evaluator rejects either smooth descriptor. This experimental reference does
not establish analytic force training, full DPA4, or CUDA capability.

The version 2 safe radial inference bundle preserves this smooth configuration
and rejects mismatched projection identities, scales or power orders even when
feature widths agree. External geometry callables and CUDA deployment are
outside its supported reconstruction contract. Force supervision supplies its
derivative settings explicitly through the training config; the saved bundle
does not serialize an optimizer or imply analytic force-loss derivatives.

## Saved-model prediction and offline energy evaluation

The energy commands consume a safe radial CPU inference bundle and an explicit
compatible native library. They support the declared bundle element/state domain
at zero electronic temperature, nonperiodic GFN2, and the saved descriptor and
projection convention. Native SCC callbacks still need local density autodiff
during prediction; wrapping them in `torch.no_grad()` is unsupported.

After the energy trainer has written `outputs/energy-run/best` and its separate
`initial_calibration.json`, run the following in the locked environment. Each
`python -m` invocation starts a separate process:

```bash
uv run --locked python -m tools.import_spice_des_monomers --output outputs/spice-des-v1
uv run --locked python -m deepxtb.train_cli examples/spice_energy_cpu.json \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" --output outputs/energy-run
uv run --locked python -m deepxtb.predict_cli \
  --bundle outputs/energy-run/best --manifest outputs/spice-des-v1/manifest.json \
  --partition test --calibration outputs/energy-run/initial_calibration.json \
  --library "$DEEPXTB_XTBLOOM_LIBRARY" --output outputs/test-predictions.jsonl
uv run --locked python -m deepxtb.eval_cli \
  --manifest outputs/spice-des-v1/manifest.json --partition test \
  --predictions outputs/test-predictions.jsonl --output outputs/test-report.json
```

Frozen splits come from manifest metadata (or an explicit `--splits` JSON file).
Prediction also accepts an unlabeled DATA01 manifest with `--partition all` and
no calibration argument. It never fabricates labels or fits offsets. The three
reported routes are the same-library uncorrected xTB baseline, that baseline
plus the **initial training-only** offset table, and the learned SCC model.
A missing calibration is recorded as unfitted, and its baseline equals raw xTB.
The model's final learned element constants never replace the initial table.

Every requested ID receives a JSONL record containing model/data/split/library
and settings hashes, units, SCC status/iterations and route-specific failure
reasons. Model/settings/library incompatibilities fail before computation;
individual SCC failures remain in the output and cause a nonzero CLI exit.
The offline evaluator performs no native computation. It rejects duplicate or
unknown IDs, mismatched data identities and invalid successful SCC records;
missing predictions remain explicit coverage losses. Total and per-atom energy
MAE/RMSE are conditional on successful labeled frames, with common-success
comparisons reported separately when route failure sets differ. Unlabeled
frames contribute to coverage and have no error metrics. Output files refuse
overwrite.

This interface is energy-only. Force prediction, DPA4, CUDA deployment and
broad accuracy or novelty claims remain outside its validated scope. The small
SPICE held-out split is a pipeline check; negative outcomes are retained.

## Configuration-driven CPU energy training

The experimental radial/smooth reference has one training command with an
energy-only default and explicit optional force supervision.
It consumes DATA01 total labels in Hartree and structures in bohr, restricted to
zero electronic temperature, nonperiodic CPU FP64 GFN2-xTB. The declared element
and charge/multiplicity domain is checked before a solve. The existing DeepMD
training tool remains a plumbing smoke tool.

```bash
uv run --locked python -m tools.import_spice_des_monomers --output outputs/spice-des-v1
uv run --locked python -m deepxtb.train_cli --help
uv run --locked python -m deepxtb.train_cli examples/spice_energy_cpu.json \
  --library /path/to/cpu/libxtbloom.so --output outputs/energy-run
```

Run these commands in the applicable compute allocation. Paths inside the JSON
resolve relative to that JSON file. The example freezes all 32 reference frames
and their molecule-grouped train/validation/test partition before native SCC is
run; it uses two epochs, a seeded hidden width of eight, and four structures per
serial-ragged batch. The objective averages squared total-energy errors over
frames, so atom padding does not change normalization. Test labels are never
used for calibration, updates or model selection.

`calibration.enabled` fits elemental offsets from training labels and same-build
uncorrected training baselines only. `rank_deficient_policy` must explicitly be
`error` or `minimum_norm`; the latter records nonidentifiability rather than
claiming unique element energies. Calibration requires an enabled elemental
constant table. Its initial values and fit records are saved separately in
`initial_calibration.json`, since the model's elemental constants may change
later. With calibration disabled the file records an explicit empty table.

A new run directory contains resolved configuration, dataset/split/config and
library identities, fixed `splits.json`, per-epoch training and validation
metrics, frame coverage and SCC iterations, wall times, and the initial
calibration. `best` selects the weighted validation MSE and `last` preserves the final
model; both are safe radial inference bundles. Model parameter changes are
reported separately for the electronic, geometry and fitting branches. The
current differentiable CPU API performs two native solves per evaluated
structure (corrected and callback-disabled baseline); calibration adds one
baseline solve per training frame. The example plans 112 native solves, with
no force stencils. Metrics distinguish these counts from frame evaluations and
report a measured epoch-cost estimate.

To repeat a run with the same data and frozen splits, pass its saved
`resolved_config.json` to the same command with a new output directory. The
resolved configuration accepts explicit inline split IDs and does not require
the original input JSON or split-list file.

A failed SCC, invalid energy/temperature, or checked update stops the command,
records `failure.json`, and marks the run `FAIL`. Best/last bundles are emitted
only after all epochs complete, so a later failed epoch cannot leave a previous
checkpoint looking like a successful run. Validation retains the local
autograd needed to construct the NN potential and performs no optimizer step.
This command does not provide CUDA/DPA4 training, exact
optimizer resume, hyperparameter search, or evidence of learned accuracy beyond
its declared tiny domain.

Optional force supervision uses the same command, split checks, calibration,
checked updates and safe best/last bundles:

```bash
uv run --locked python -m tools.import_spice_des_monomers --first-per-group \
  --output outputs/spice-force-v1
uv run --locked python -m deepxtb.train_cli examples/spice_force_cpu.json \
  --library /path/to/cpu/libxtbloom.so --output outputs/force-run
```

The tiny example selects the first frozen record of all eight molecule groups,
preserves their original partitions (4 train / 2 validation / 2 test), and runs
one epoch. Selection uses source order, without reference-error filtering.
The `deepxtb.scc_training` version 1 config requires an explicit `objective`:
`energy_weight`, `force_weight`, `force_mode`,
`force_parameter_gradient_mode="finite_difference_total_scc"`, and
`finite_difference_step` in bohr. Legacy `deepxtb.energy_training` version 1
configs retain energy weight 1 and force weight 0. A force-only objective uses
energy weight 0 and positive force weight; both weights cannot be zero.

Before any native solve or update, force-enabled runs require total-force
labels for every training and validation frame. DATA01 normalizes them to
Hartree/bohr. Energy loss is the batch mean squared total-energy error in
Hartree²; force loss is the mean squared error over actual Cartesian atom
components in (Hartree/bohr)². Padding never contributes. Numerical weights
set the relative scale of these two unit-bearing losses. Best-model selection
uses the same weighted validation MSE, so force-only training selects on forces.
Energy and force validation MAE/RMSE are always reported separately; test labels
remain unused. Initial elemental calibration is still training-only.

`force_mode="finite_difference"` uses full corrected-SCC energy differences
for both forward forces and parameter derivatives. `force_mode="native"`
keeps the supported analytic forward force, while its parameter derivative
still uses the same complete-SCC differences. A force-evaluated frame costs
`2 + 6 * natom` SCC solves: one central corrected solve, one same-build baseline
and six displaced corrected solves per atom. This applies during validation
too. Resolved configs, run identities and per-frame records retain derivative
modes, steps and actual solve counts; metrics report planned and actual total
work. Zero force weight requests no forces or displacement stencils, even when
labels are present. Any failed stencil stops the run without success bundles.
This CPU FP64 radial/smooth route is a small-system numerical reference, not
scalable analytic mixed-response training or a chemical accuracy claim.
