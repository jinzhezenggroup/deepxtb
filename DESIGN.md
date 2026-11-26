# DeepXTB-SC-DPA4 设计方案

## 目标

DeepXTB-SC-DPA4 是一个以 xTBloom 为电子结构后端、借鉴 DeepMD-kit DPA4/SeZM 表示学习架构的自洽机器学习半经验量子力学模型。

核心目标是学习相对于 xTBloom GFN-xTB 的能量修正，同时让修正能量在 SCC 迭代中通过其对密度矩阵的导数反馈到 Hamiltonian：

\[
E(R,D;Q,M)=E_{\mathrm{xTBloom}}(R,D;Q,M)+E_{\mathrm{NN}}(R,D;Q,M)+E_{\mathrm{elem}}.
\]

首个完整科学版本固定支持 GFN2-xTB、分子体系、restricted 和 collinear unrestricted 自旋。GFN1、周期边界、溶剂和复杂 QM/MM 作为后续扩展。

## 当前实现状态

已实现 Python 数学核心：电荷/多重度校验、charge/spin 投影密度描述符、
DPA4-inspired fitting head、`dE/dD` 及 alpha/beta AO 势转换、冻结密度力收缩，
以及可微的径向参考几何特征和无依赖 toy 基线。隔离 xTBloom worktree 已接入并验证第一版 CPU native SCC callback：
每轮 eigensolve 前注入 alpha/beta NN AO 势，eigensolve 后加入变分 NN 能量，
并在原生 stationary force 组合后提供独立 force callback；unrestricted 两通道
及 shell metadata smoke test 已通过。研究用
`deepxtb.native_bridge.NativeSCCBridge` 进一步通过 ctypes 调用隔离 shared
library，在 callback 中使用坐标、原子序数、电荷、自旋和 `orbital_to_atom`
构造可微 PyTorch 修正，并按 native shell offsets/angular momenta 保留 shell-major
AO 顺序；bridge 还使用 xTBloom 导出的完整 AO overlap 坐标导数，解析收缩
显式 geometry/projection force。固定 DeepATB 108 projection 的 native
cross-overlap 与坐标导数已经接入隔离 xTBloom；native C++/CUDA device
evaluator 也已接入固定拓扑 SCC graph，可在不进入 Python callback 的情况下计算
几何/电子/条件/fitting MLP、NN 势和能量，并在 energy objective 上返回扁平参数
梯度。device-side 解析力已经接入：NN 的 dE/dS 作为 H0/Pulay overlap seed
进入既有 integral reverse，几何特征的显式 dE/dR 在同一 device force graph
中累加；推理路径不做坐标有限差分。force objective 的 dF/dtheta 仍通过完整
SCC 能量中心差分 fallback 保留每个 stencil 的 native 参数梯度，后续可用
mixed reverse kernel 替换。因此公开的 `mode="sc"` 在没有显式 `SCCBridge`
时仍会明确报错，不返回冻结密度近似。

当前隔离 native 版本另有自动回归测试，对 singlet 和 triplet H₂ 比较
`force_mode="native"` 与完整校正 SCC 能量的中心差分，双精度误差控制在
`5e-6 Hartree/Bohr` 内；这项测试只加载隔离 shared library，不依赖或修改
原始 `../xtbloom`。

## 电荷和自旋约定

用户输入总电荷 `charge=Q` 和自选自旋多重度 `multiplicity=M`。后端映射为：

```text
uhf = multiplicity - 1
spin_channels = 1 if multiplicity == 1 else 2
```

每个 batch member 可以拥有不同的 `Q` 和 `M`。当前参考实现的
`DeepXTBCalculator.batch_singlepoint` 逐体系 dispatch；native bridge 接入后再
映射到 xTBloom 的 ragged batch。接口在提交到 xTBloom 前检查多重度为正整数，并在
总电子数可判定为整数时检查 alpha/beta 电子数的奇偶性和非负性。

模型使用 frame-level 条件向量 `[Q, uhf, spin_channels]`，通过 FiLM/conditional fitting 调制 DPA4 风格的 fitting head。对于 unrestricted 状态，使用自旋分辨密度：

\[
D_c=D_\alpha+D_\beta, \qquad D_s=D_\alpha-D_\beta.
\]

电荷分支使用投影密度本征值；自旋分支使用自旋密度的不变量（例如 `eig(P_s @ P_s)`），从而保证交换 alpha/beta 标签不改变能量。

CPU 的平滑参考 `pdm-smooth-trace-v2` 用 `native-shell-active-ao-v2`
投影。对原子 A，按 native shell 顺序取该原子的 m_A 个 AO overlap 列
构成 S_A，并计算 P_A = S_A^T D S_A。电荷取 Tr((P_c/s)^k)/m_A，
自旋取 Tr((P_s/s)^(2k))/m_A。补零只改变存储宽度，补位列及其坐标导数
不参与计算；能量、AO 势和显式投影力共用这一约定。V1 保留原有的统一
投影宽度归一化。安全推理 bundle V2 显式保存并重建该约定、径向 cutoff、
SCC 设置和库校验身份；默认原生重载入口支持零温 CPU 能量。可选力监督在同一
训练命令中显式指定前向力模式、完整 SCC 中心差分参数梯度和 bohr 步长，保存
实际求解次数，并按同一加权验证目标选择最佳模型；不是解析混合响应训练。

## NN 架构

模型由三个逻辑分支组成：

1. **几何分支**：借鉴 DPA4/SeZM 的 SO(3)-equivariant 局部环境、平滑 cutoff、message passing 和 scalar fitting 输入。当前 Python 核心接受预计算的 `geometry_features`，完整 DPA4 descriptor/plugin 后续接入 DeepMD-kit。
2. **电子分支**：对每原子的投影密度特征进行 MLP 编码。v1 使用 DeepATB 风格的 108 维固定投影基，并分别编码 charge/spin descriptors。
3. **条件分支**：对总电荷和多重度编码，通过 FiLM 调制每原子 fitting 网络。

每原子输出一个修正能量，系统修正能量为其求和：

\[
E_{\mathrm{NN}}=\sum_A \epsilon_A(h_A^{\mathrm{geo}},h_A^{\mathrm{elec}},Q,M).
\]

重要约束：动态的密度描述符必须作为模型内部的可微输入，不能以 detached `aparam` 伪装输入；否则无法得到正确的 `dE_NN/dD`。

隔离 native bridge 提供 `geometry_builder(numbers, positions)` 注入点。默认使用
可微径向 fallback；研究者可以在不修改 `deepmd-kit` 的情况下传入 DPA4/SeZR
backbone，返回 `(batch, natom, geometry_dim)` 的 scalar fitting 特征。native
解析力路径要求该 callable 对坐标保持 autograd 连接；不可微 builder 只适用于
能量/势诊断或完整校正能量的有限差分力。

隔离 xTBloom 只在请求 `XTBLOOM_COMPUTE_FORCES` 时生成 AO overlap 和 DeepATB
cross-overlap 的坐标 Jacobian；能量/SCC 势回调仍使用同一固定投影的
cross-overlap，但导数 view 为空，从而避免能量训练承担不必要的 Jacobian 成本。

## 自洽 SCC

每轮 SCC 对活动系统执行：

```text
D_alpha, D_beta
    -> projected charge/spin descriptors
    -> DPA4-inspired NN
    -> E_NN, V_alpha_NN, V_beta_NN
    -> H_alpha += V_alpha_NN; H_beta += V_beta_NN
    -> eigensolve + mixer
```

修正势由自动微分或等价解析求导得到：

\[
V_\alpha^{\mathrm{NN}}=\frac{\partial E_{\mathrm{NN}}}{\partial D_\alpha},
\qquad
V_\beta^{\mathrm{NN}}=\frac{\partial E_{\mathrm{NN}}}{\partial D_\beta}.
\]

Python 核心先对 `D_charge` 和 `D_spin` 求导，再用链式法则提供给 bridge：

```text
V_alpha = V_charge + V_spin
V_beta  = V_charge - V_spin
```

两个 AO 势都会显式对称化，以匹配 xTBloom 的 Hermitian 密度变分约定。

严格解析力必须同时包括 xTBloom 在修正密度上的变分梯度、几何分支导数、投影基显式导数和 NN Pulay 项。冻结密度力只用于预训练和诊断，不能作为最终严格力接口。

## 训练流程

### 预训练

对每个结构和每个 `(Q, M)`：

1. xTBloom 产生基线能量、力、收敛密度和可选电荷/自旋布居；
2. 生成投影密度 descriptors 及其固定密度坐标导数；
3. 保存高层级参考值；
4. 训练 `ΔE = E_ref - E_xtbloom` 和 `ΔF = F_ref - F_xtbloom`。

若参考能量含有逐元素零点，先用同一批构型的 `ΔE` 和元素计数矩阵
``A[i, Z] = count_i(Z)`` 做 `numpy.linalg.lstsq(A, ΔE)`。所得最小范数解写入
`DeepXTBDPA4Model.element_constants`，网络继续拟合环境相关残差；拟合秩和
RMS 前后值随 `AtomicEnergyOffsetFit` 一并记录，避免把能量基线误归因于 NN。

当前 Python 训练契约由 `TrainingFrame`、`collate_training_frames` 和
`train_step` 提供。每个 frame 保存原子序数、预计算几何/电子特征、
`[Q, uhf, spin_channels]` 条件和 `ΔE`；若训练力，还保存几何或投影密度
特征的坐标 Jacobian。collate 只在原子轴补零并提供 `atom_mask`，因此一个
batch 可以混合不同原子数和不同电荷/多重度。模型 checkpoint 同时保存构造
参数、状态字典和参数 dtype，避免双精度 native 力回归时丢失精度。

### 自洽微调

启用 NN 势进入 SCC，使用总能量和严格自洽力训练：

\[
\mathcal L=w_E\mathcal L_E+w_F\mathcal L_F+w_q\mathcal L_q+w_s\mathcal L_s.
\]

当前已经提供 `NativeSCCBridge.self_consistent_torch` 和
`training.scc_train_step` 作为端到端训练路径。native xTBloom 负责实时 SCC
迭代；每轮回调计算 `E_NN` 和 `dE_NN/dD`，并把 alpha/beta 势注入下一轮
Hamiltonian。收敛后，bridge 用

```text
E_surrogate = E_native + E_NN - stop_gradient(E_NN)
```

连接最终 NN 能量图。这个表达式数值上等于完整校正 SCC 总能量，而其参数梯度
等于收敛变分密度处的显式 `dE_NN/dtheta`，不需要把 native eigensolver 伪装成
PyTorch 运算。预计算 `TrainingFrame`/`train_step` 仍可用于初始化模型，但不再
是最终 SCC 训练方案。

为保证返回的 `state` 可跨越后续 native solve 和 `bridge.close()` 使用，energy
graph 保留期间会先复制 native callback 的密度缓冲区；ragged batch 的每个成员
保留独立快照。短生命周期的非保图 callback 仍避免这份额外复制。

严格 native 入口在暴露结果前检查 overall/per-system status、SCC 收敛标志、
迭代计数和所有请求输出的有限性；失败会抛出 `SCCValidationError`，并保留
成员、迭代次数及实际迭代上限和容差。`NativeSCCBridge.diagnostic_singlepoint()`
只用于检查有限的诊断状态，返回值明确标记为 `scc_validation="diagnostic-only"`；
训练和数据集边界拒绝该状态，不会把未收敛结果送入优化器或标签。

当请求力标签时，第一版对每个坐标的完整校正 SCC 能量做中心差分（每个结构
额外 `6 * natom` 次 native SCC），再把这些位移计算的 NN 图组合成可反传的力。
因此力损失也会更新 NN 参数，并包含 SCC 密度响应；代价是计算昂贵。后续生产版
已实现通用 `implicit_adjoint_gradients` 以及训练层的
`scc_train_step_implicit`：给定收敛态、SCC residual 和显式的真正完整状态目标
`state_objective_fn`，可用
\((\partial R/\partial D)^T\lambda=\partial E/\partial D\) 做 CP-SCF
伴随求解，避免把全部 SCC 迭代展开进 autograd。当前 native CUDA loop 尚未
暴露 residual/Jacobian matvec，因此该接口要求后端显式提供 residual，缺失时
会报错而不会退化成冻结密度近似。驻定参数梯度 surrogate 不具有完整状态导数，
不能直接作为该伴随目标；当前严格参数梯度契约限定于零电子温度。

如果 CPU bridge 使用 `force_mode="native"`，`self_consistent_torch` 保留
native 解析前向力，并以完整校正 SCC 能量中心差分图 `F_FD` 构造

```text
F_surrogate = F_native + F_FD - stop_gradient(F_FD)
```

反向参数梯度。它依赖 geometry builder 和 native AO/projection overlap derivative
提供正确前向力，训练仍需要 `6 * natom` 次位移 SCC。固定密度 `F_NN` 图缺少
自洽响应，不能作为完整力损失的参数导数。默认 `finite_difference` 模式前向和
反向都使用 `F_FD`；不做位移的解析推理与训练求导是不同的能力。

`self_consistent_torch_batch`/`scc_train_batch_step` 支持 ragged 体系集合：native
调用逐体系进行，能量图在一次 optimizer step 中合并，力结果按 `max_atoms` 补齐
并提供 `atom_mask`。在 `cuda-device` 模式下，每个 ragged 成员的 SCC 数值阶段
由 native CUDA evaluator 执行，训练层继续按成员合并 PyTorch 图。

当前 bridge 允许模型参数在 CUDA 上。`native_backend="cuda-device"` 会把扁平
checkpoint 上传到 CUDA context-owned arena，并在固定拓扑 SCC graph 中直接执行
几何/电子/条件/fitting MLP、native-shell 投影密度、alpha/beta AO 势和 NN 能量；
该路径不调用 Python callback，也不做每轮 host staging。隔离 xTBloom 仍支持
`native_backend="cuda-host-staged"` 作为兼容性验证路径：CUDA context 上的
callback 会同步切换到 context-owned CPU SCC cache，异步 enqueue 对该模式明确
拒绝。当前 device evaluator 的科学范围是 native-shell diagonal projection、
`electronic_dim // 2 <= 32` 和内置径向几何特征；完整 DeepATB 108-orbital
eigenspectrum 与通用 DPA4 shell tensor 仍待后续接入。

## xTBloom 集成边界

不能修改或发布 `../xtbloom`、`../deepmd-kit` 的工作树版本。DeepXTB 通过本地扩展层接入：

- wavefunction/density export：导出密度、spin density、orbital offsets 和 AO 映射；
- shell projection metadata：导出 shell-to-atom、shell orbital offsets、主量子数和角动量；
- projection cache：当前缓存固定 DeepATB 108-function basis 的 `O` 与
  `dO/dR` cross-overlap；任意外部 ghost-atom shell tensor 仍是后续扩展；
- SCC hook：为 alpha/beta Hamiltonian 注入 NN AO potentials；
- force hook：当前已加入 AO overlap 导数和显式 geometry/projection force seam；
  外部 DPA4 shell tensor 的 Pulay/Lagrangian 项仍需补齐；
- model runtime：研究版可使用 PyTorch callback；`cuda-device` 路径使用隔离
  xTBloom 内置的 C++/CUDA evaluator，权重通过 context-owned device arena 保持
  到 prepared graph 生命周期结束。

现阶段 `deepxtb.backend.XTBloomBackend` 只封装公开 single-point 接口，并对尚未存在的 density/SC 回调明确抛出 `NotImplementedError`，不会把冻结密度路径冒充严格自洽路径。
严格路径通过 `XTBloomBackend(sc_bridge=...)` 注入本地 `SCCBridge`；隔离
xTBloom 的 native callback 已提供 Hamiltonian/能量/force 注入 seam，bridge
已绑定 AO shell/orbital 元数据和本地 PyTorch evaluator，再把
`CorrectionResult.potential_alpha` 与 `potential_beta` 加入对应 Hamiltonian；
当前 force callback 已同时收缩 native AO overlap 坐标导数；如果切换到
DeepATB/DPA4 的独立 ghost-atom projection basis，还需导出该 basis 的对应
导数张量。
这样适配代码可以只存在于本仓库和隔离 worktree 中，不需要改写或发布上游
Python/C++ 包。

## 验收标准

1. NN 关闭时 DeepXTB 与原始 xTBloom 完全一致；
2. 合法总电荷和任意可实现多重度均可逐体系输入；
3. alpha/beta 标签交换不改变能量；
4. NN 势对密度有限差分正确；
5. 严格总力与总能量中心差分误差小于 `1e-4 Hartree/Bohr`；
6. 收敛后原子电荷总和与 `charge` 一致；
7. ragged batch 中不同电荷/多重度可共存；
8. CPU/CUDA 结果在明确容差内一致。

## 保密开发约束

当前阶段只在本地 `deepxtb` 工作区开发。不得向远程仓库推送、发布 wheel、提交 PR，或以任何形式发布对 `../xtbloom`/`../deepmd-kit` 的修改。对这两个目录的现有用户改动保持原样；所有 DeepXTB 适配先放在本仓库的独立接口和本地补丁中。
