# 隔离开发边界

DeepXTB 的 xTBloom 适配只允许写入以下本地副本：

```text
/home/jzzeng/codes/xtbloom-deepxtb
```

原始工作树保持不变且不发布：

```text
/home/jzzeng/codes/xtbloom
/home/jzzeng/codes/deepmd-kit
```

隔离副本中的 `xtbloom_external_energy.h`、SCC callback、AO/projection overlap
导数和 smoke target 都属于研究用私有接口；CMake install 会排除该 header，
不会扩展已发布的 xTBloom ABI。DeepXTB Python 侧通过 `NativeSCCBridge` 加载
隔离 shared library，默认使用 CPU/PyTorch callback。

当前阶段不执行以下动作：

- 不修改、覆盖或复制回原始 `xtbloom` / `deepmd-kit`；
- 不提交 Git commit、推送远程、创建 PR 或发布 wheel；
- 不宣称任意 DPA4 ghost-atom projection、完整 Pulay/Lagrangian force 或
  device-side PyTorch autograd 已经完成。隔离副本现在包含真正的 C++/CUDA
  device evaluator（native-shell diagonal projection）；CUDA context 上的
  Python callback 仍是单独的同步 host-staged 兼容路径。

本地验证命令（顺序执行，避免 shared-library 重链接和 Python native 测试
并发）：

```bash
python -m pytest -q
ruff check deepxtb tests
cmake --build /home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared -j2
/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/xtbloom_external_energy_callback_smoke
/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-shared/xtbloom_external_energy_projection_basis_smoke
```

若本机有 CUDA 12.9 toolkit，可在 Slurm GPU 节点运行 callback smoke 的
host-staged 变体（不会进入 device-side SCC evaluator）：

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  bash -lc 'LD_LIBRARY_PATH=/home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-cuda129-shared:/home/jzzeng/miniconda3/lib/python3.13/site-packages/scipy_openblas32/lib:/home/jzzeng/.cache/xtbloom-cuda-12.9/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH \
    /home/jzzeng/codes/xtbloom-deepxtb/build-deepxtb-cuda129-shared/xtbloom_external_energy_callback_smoke \
    --cuda-host-staged'
```
