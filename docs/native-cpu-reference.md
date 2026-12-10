# CPU GFN2-xTB reference build and acceptance

This reference path compares a zero-correction model to an uncorrected
calculation from the same CPU shared library. It uses the published
[xTBloom source at `2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`](https://github.com/jinzhezenggroup/xtbloom/tree/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3)
and the C ABI v1 in `include/xtbloom/xtbloom.h`. No xTBloom Python package
is needed for this route.

## Fetch upstream xTBloom

Use upstream [jinzhezenggroup/xtbloom](https://github.com/jinzhezenggroup/xtbloom)
and pin a full commit SHA. The commands below select the historical CPU reference
revision for reproducing its recorded checks. For new work, set `revision`
to the published upstream commit required by the task and run the same build
and acceptance steps.

For the caller-owned GFN2 SCC state v1 API (`xtbloom_compute_gfn2_scc`), use
upstream commit
[`f66420b86e7f791ef992209a6a91b92400b1493f`](https://github.com/jinzhezenggroup/xtbloom/tree/f66420b86e7f791ef992209a6a91b92400b1493f)
([upstream PR #583](https://github.com/jinzhezenggroup/xtbloom/pull/583), closing
[#570](https://github.com/jinzhezenggroup/xtbloom/issues/570)) or a newer pinned
`main` commit. Historical fork runs built from
`howhere7/xtbloom@3554cc064baed8f63b84e94d22e2c69010fa6376` remain recorded as
lineage only.

On a machine with GitHub access, make a bundle when the target cannot fetch
from GitHub. Keep the revision reachable from a named branch, bundle the
branch, and transfer it to the target with the source hash recorded.

```bash
git -C "$xtbloom_checkout" fetch origin --tags
version_tag=$(git -C "$xtbloom_checkout" describe --tags --match 'v*' --abbrev=0 \
  "refs/remotes/origin/$branch")
git -C "$xtbloom_checkout" bundle create "$bundle" \
  "refs/remotes/origin/$branch" "refs/tags/$version_tag"
git -C "$xtbloom_checkout" bundle list-heads "$bundle"
rsync -anvi "$bundle" n4:"$remote_bundle"
rsync -avi "$bundle" n4:"$remote_bundle"
```

Set `remote_bundle` to the absolute path on n4. Fetch the bundled branch and
its version tag into an empty Git checkout, then check out the pinned SHA.
The reachable release tag is required by xTBloom's CMake version resolver.
On n4, run CMake, compilation and tests through Slurm. DeepXTB loads the
resulting shared library directly.

```bash
git init "$src"
git -C "$src" remote add origin https://github.com/jinzhezenggroup/xtbloom.git
git -C "$src" fetch "$remote_bundle" "refs/remotes/origin/$branch" \
  "refs/tags/$version_tag:refs/tags/$version_tag"
git -C "$src" checkout --detach "$revision"
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
```

## Build from a clean checkout

Use Linux x86-64 with glibc 2.27 or newer, Git, CMake 3.24 or newer, a
C++ compiler, curl, and unzip. The published xTBloom
[dependency manifest](https://github.com/jinzhezenggroup/xtbloom/blob/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/cmake/3rdparty/scipy_openblas32_manifest.json)
pins a single LP64 OpenBLAS provider with both CBLAS and LAPACKE. Keep the
extracted wheel tree intact so the provider can load its bundled dependencies.
Use a new build directory outside the source and keep the provider available
at runtime.

Use a full Git clone so CMake can derive the version from the source history.
The [GitHub source archive for the same commit](https://api.github.com/repos/jinzhezenggroup/xtbloom/tarball/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3)
can also be used. Extract it into a new directory and verify the `node:`
entry in its expanded `.git_archival.txt` matches the pinned revision
before running the same build commands.

```bash
set -euo pipefail

native_root=$(mktemp -d "${TMPDIR:-/tmp}/deepxtb-native-cpu.XXXXXX")
src="$native_root/xtbloom"
build="$native_root/build"
revision=f66420b86e7f791ef992209a6a91b92400b1493f
git clone https://github.com/jinzhezenggroup/xtbloom.git "$src"
git -C "$src" checkout --detach "$revision"
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$src" status --porcelain)"

wheel_url=https://files.pythonhosted.org/packages/89/d1/e201ef4ff4cb22a30bbba58a6917a1ee097c685b8d8ac0165f66149731bf/scipy_openblas32-0.3.34.0.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
wheel="$native_root/${wheel_url##*/}"
curl --fail --location --output "$wheel" "$wheel_url"
printf '%s  %s\n' \
  5b5df658f32271b3115d845ea91b19bed190591b55d27d9b5399b83071c68ea1 \
  "$wheel" | sha256sum --check
unzip -q "$wheel" -d "$native_root/openblas"
provider="$native_root/openblas/scipy_openblas32/lib/libscipy_openblas.so"
printf '%s  %s\n' \
  b2dfe24b9aa11cf1d1cec8edbca9423b50cfd186b486d59dd4efe45826261a98 \
  "$provider" | sha256sum --check

cmake --version
cmake -S "$src" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DXTBLOOM_ENABLE_CUDA=OFF \
  -DXTBLOOM_ENABLE_TORCH_EXT=OFF \
  -DXTBLOOM_BUILD_TESTS=OFF \
  -DXTBLOOM_BUILD_EXTERNAL_ENERGY_SMOKE=OFF \
  -DXTBLOOM_CPU_LINALG_LIBRARY="$provider"
cmake --build "$build" --target xtbloom --parallel 2

header="$src/include/xtbloom/xtbloom.h"
library="$build/libxtbloom.so"
git -C "$src" rev-parse HEAD
sha256sum "$header" "$provider" "$library"
```

Save the configure/build output with the compiler version, xTBloom commit,
and hashes. The library hash identifies the resulting build and can vary
with the toolchain.

A clean build using CMake 3.31.8, GCC 11.4.0 and glibc 2.35 produced
xTBloom v0.2.3 with SONAME `libxtbloom.so.0`. The source tree was
`a7be52a1a1d28f5337f0d4deaee69cbf8c09c00a`. Its header SHA-256 was
`efa572b47ef0a5bcec797dd48d0845f70c2c23bfccba826d63115b46c4eabca0`
and its library SHA-256 was
`aa5bbd02f7ff00402cc2f85c85d2bb45da4e4081c400d98bf6c4b7544981ec73`.

## Preflight and run the zero-correction check

From the DeepXTB checkout, with its locked development environment prepared
(`uv sync --locked --extra dev --python 3.11`), use the same shell variables
as above:

```bash
uv run --locked --no-sync python -m deepxtb.native_doctor \
  --kind cpu --library "$library" --header "$header" --json
uv run --locked --no-sync pytest \
  tests/test_backend.py::test_cpu_zero_model_reproduces_same_library_baseline \
  --require-native --native-library "$library" -q -rP
```

The doctor verifies the shared library, expected C ABI and header/library
identities. The pytest command separately requires real SCC. Its two energy
paths must converge and agree within `1e-10 Hartree` absolute for neutral
singlet H₂ at 1.4 bohr, nonperiodic GFN2-xTB at zero electronic temperature,
CPU FP64 with one native thread, and a radial model with native-shell spectrum
features and zero parameters. The SCC iteration cap is 250, with charge
tolerance `1e-8` and energy tolerance `1e-10 Hartree`. The test prints the
two total energies and their difference.

Keep the native path on the focused test command. Portable tests intentionally
exercise conflicting and missing environment settings, so run the portable
suite without native library environment variables set.

To obtain a raw energy for comparison with a corrected calculation, use
`bridge.baseline_energy(structure)` on the same CPU `NativeSCCBridge`. It
returns a scalar in Hartree with the correction disabled and with the same
GFN2/SCC settings as the bridge. It raises on invalid or unconverged SCC.
This entry point requires zero electronic temperature and returns energy
only. Native CUDA, force or parameter derivatives, and chemical accuracy
are outside this reference check.

## Runtime compatibility

The ABI doctor does not certify provider/runtime safety. DeepXTB rejects one
exact CPU/MKL build with reproduced process crashes before loading it; see
[native runtime diagnostics](native-runtime-diagnostics.md). Use the pinned
OpenBLAS reference above for the supported CPU path. A different library hash
still requires real native acceptance.
