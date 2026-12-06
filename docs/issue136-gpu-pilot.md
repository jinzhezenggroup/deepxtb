# Issue #136 bounded CUDA FP64 initial-state pilot

This is offline supervised fitting of the reduced GFN2 v1 shell-charge,
atomic-dipole and atomic-quadrupole state. It does not measure SCC acceleration.
The candidate geometry selection is in PR #138; strict native labels are from
PR #139. Neither artifact is committed to Git.

## Frozen input and execution

| Item | Measured identity |
| --- | --- |
| Training code | `843e8f970d8fe9855f6d00f77a823e833b3559ab` (PR #137) |
| Geometry manifest SHA-256 | `f86e95670c6c1b2dee9d5eab14b9fd2bba3176913b2800238a4076f1f2fb4c53` |
| Label manifest SHA-256 | `21606bab2306f5059c1e2c39dcfa6fc4f73504682139b119fd978eef2f27c3e1` |
| Split SHA-256 | `4b8d44e6befef80ae031cb2ff444cf4e62276498cfd5d43e61ad0bd34f223482` |
| Native fork source | `howhere7/xtbloom@3554cc064baed8f63b84e94d22e2c69010fa6376` |
| Native header SHA-256 | `98118da7869b5fae97abf0917419728466e0a0a842bd5826aaa529f1dfcc7c87` |
| Native library SHA-256 | `91f9bd1ef1c6d13153cb3cd60d2902cbc21828d8b25762159cc8e1b17a215410` |
| Dependency lock SHA-256 | `501441a9d081265723f0fdbfeabbca8d8ed515b55ff42da9cfb283911e4ff6b8` |
| Host / GPU | `node4`, NVIDIA GeForce RTX 5090, CUDA FP64 |
| Runtime | Python 3.11.16, PyTorch 2.14.0+cu130, CUDA runtime 13.0 |
| Fitting | Adam, seed 17, 5 epochs, batch 16, shuffle, hidden 32, 16 radial centers, learning rate 0.001 |
| Partition | Train 870 frames / 87 molecules, validation 110 / 11, test 110 / 11; all labels PASS |

The CPU FP64 GFN2 native labeling used zero electronic temperature, fresh
default starts, no callback, one CPU thread, at most 500 SCC iterations,
charge tolerance `1e-10` and energy tolerance `1e-12`. The NN training did not
call native SCC. The 3–9, 10–12 and 13–14 atom source strata remain separate
in the geometry manifest; this pilot does not establish accuracy across
larger chemistry.

The exact command run under an n4 Slurm GPU allocation was:

```bash
uv run --locked --no-sync python -m deepxtb.initial_state_train \
  runs/issue136-pilot-geometries-14d8cc9/manifest.json \
  runs/issue136-pilot-labels-ad1131c/manifest.json \
  --output runs/issue136-gpu-pilot-843e8f9 \
  --code-commit 843e8f970d8fe9855f6d00f77a823e833b3559ab \
  --device cuda:0 --epochs 5 --seed 17 --batch-size 16 \
  --checkpoint-every 50 --hidden-dim 32 --radial-centers 16 \
  --expected-library-sha256 \
    91f9bd1ef1c6d13153cb3cd60d2902cbc21828d8b25762159cc8e1b17a215410 \
  --expected-source-commit 3554cc064baed8f63b84e94d22e2c69010fa6376
```

The Slurm resource request was one `gpu:5090:1`, four CPUs, 16 GiB host
memory, and a 30-minute limit. The command exited zero. The two completed
interactive `srun` invocations did not print their job IDs, so those IDs are
unavailable in the retained log. A later formal rerun was queued as job 2789
and canceled **before allocation** because the GPU was occupied; it produced
no scientific result and is `NOT RUN`, not an additional PASS. `sacct` was
unavailable on this cluster. The clean exact Git checkout, locked sync, and
Slurm compute-node execution were observed.

## Pilot result

All 1,090 labels were successfully loaded with the expected library/source
identity; only training labels set the three rotationally invariant RMS
scales: 0.2400817122 e, 0.0949372956 e*bohr and 0.1212377595 e*bohr².
Training-only time was 31.300 s for 5 epochs and 275 optimizer updates,
equivalent to 138.98 frame forwards/s at the measured molecule-size mix.
Peak allocated CUDA memory was 72,439,808 bytes (69.1 MiB); this excludes
CUDA context, allocator reserve, host data and checkpoint files. The best
validation epoch was 5. Model weights SHA-256:
`053b78dd6a5764caeb390a1a822d58621113a1c39661df62b5a7992794e4e2bb`.
Continuous-run history SHA-256:
`b253a6e4c334aaabff4cb0c4270397a059d23a5a147b5dd49aac0b0c99e6df25`.

| Epoch | Train normalized loss | Validation normalized loss |
| ---: | ---: | ---: |
| 1 | 301.962110 | 36.929673 |
| 2 | 9.717503 | 10.555123 |
| 3 | 5.204203 | 5.765001 |
| 4 | 3.563125 | 4.197064 |
| 5 | 2.648711 | 3.167198 |

| Partition | Shell RMSE (e) | Dipole RMSE (e*bohr) | Quadrupole RMSE (e*bohr²) |
| --- | ---: | ---: | ---: |
| Train | 0.0821567 | 0.149360 | 0.251956 |
| Validation | 0.0775009 | 0.154843 | 0.314687 |
| Test, scored once after selection | 0.0767330 | 0.152564 | 0.268744 |

Maximum absolute predicted shell-charge sum in the test partition was
`4.44e-16 e`. This is an offline state-accuracy and constraint result; the
native default SAD guess is not exported, so default-guess offline error is
`UNAVAILABLE`. The error values do not imply faster native SCC.

## Restart check and larger-run sizing

A second run used the identical inputs and settings, stopped after epoch 2,
then resumed with `--resume` to epoch 5. Its per-epoch losses, best epoch,
normalization, train/validation/test metrics and final `weights.npz` bytes
matched the continuous run exactly (absolute tolerance 0 for saved weights).
The resumed training-only time was 31.741 s; its history file differs because
execution time is observational. Both runs made 275 updates. This is a
controlled epoch-boundary restart; interruption at an arbitrary point between
checkpoints replays the last uncommitted updates.

For a **future** 10,000-frame run with a similar 3–14 atom size mix, batch 16
and the same model/5090, `10,000 * epochs / 138.98` gives about 72 s per
training epoch; 5 epochs would need about 6 minutes of training computation,
and 100 epochs about 2 hours. This is a throughput extrapolation, not a
measured 10,000-frame result. Reserve a 3-hour Slurm GPU allocation for a
100-epoch trial, at least 16 GiB host RAM, and start with a 16 GiB GPU memory
request even though the measured model tensors used only 69.1 MiB; inspect
actual host RSS, GPU reserve, validation, I/O and checkpoint growth in a
shorter rehearsal. The model has quadratic pair work in atom count, so this
estimate does not apply to a larger-atom distribution without a new pilot.

After freezing a new >=10,000-frame geometry and matching strict label
manifests, run the same command above with those two manifest paths,
`--epochs 100`, a new output directory, and a code commit built from the
then-current reviewed tree. Submit it through `srun` or `sbatch` on n4 with
`--gres=gpu:5090:1 --cpus-per-task=4 --mem=16G --time=03:00:00`, and record
the actual job ID, exit status, logs, CPU/GPU memory and input hashes.

The pilot does not validate a production-length training run, broad chemical
transferability, or end-to-end SCC acceleration. Acceleration requires a new
molecule-disjoint default-versus-learned paired native evaluation with matching
final electronic states and inference-inclusive wall time under the frozen
protocol of Issue #123.
