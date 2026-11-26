# Native CPU runtime failures

A successful ABI doctor checks loading and initializer layouts. It does not
certify SCC runtime safety, provider isolation, or numerical derivatives. The
supported CPU reference is the pinned [OpenBLAS build](native-cpu-reference.md).
Other provider/build/runtime combinations require their own acceptance.

## Known incompatible build: issue #114

DeepXTB rejects the exact library SHA-256
`9628d0bd097f62e9696f51f5a549ec7f33ae9191a59dd390aa0116363bb1b2cf`
before loading it, regardless of its filename or requested backend. This
CPU/MKL research build passed the old initializer checks but produced real
SIGSEGV failures. The doctor returns `usable=false` and a
`compatibility_error` with the hash, issue and replacement build recipe;
symbol/ABI probes are **NOT RUN** for this rejected binary. Bridge construction
raises `NativeLibraryError` before creating a context or computing SCC.

This is a conservative restriction on one demonstrated incompatible build,
not a ban on MKL or on every build of the pinned xTBloom source. An unlisted
hash is not a safety certificate. Replacing a companion shim while retaining
the same main-library hash does not remove this restriction: a repaired
build needs an explicit dependency identity and renewed runtime acceptance.
There is no flag to bypass this gate in production calls.

The investigation, commands and negative results are recorded in
[issue #114](https://github.com/jinzhezenggroup/deepxtb/issues/114). It compares
published DeepXTB main `91cc8d4d25e2dbbbe5ea04b77720d1efb2b2a0c5` with the
original failing revision `90ec5d311879a6044081373499ac23df6307ca37`.
The dependency source is published xTBloom
`2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3`, with public header SHA-256
`efa572b47ef0a5bcec797dd48d0845f70c2c23bfccba826d63115b46c4eabca0`.
No sibling worktree was patched or published.

## Repeat a native gate without losing a crash

Run from the root of the Git checkout being tested, in its prepared locked
development environment and on an allocated compute node where required.
Select the library and any provider dependencies explicitly. Existing library
environment variables must agree with `--library`; the diagnostic preserves
the environment rather than silently changing backend settings.

```bash
uv run --locked --no-sync python -m deepxtb.native_repro \
  --library "$CPU_LIBRARY" --output "$NEW_RESULTS_DIR" \
  --selection ragged --repeat 5 --timeout 60
```

`ragged` selects the original H2/H3 regression from #114. To include test-order
and environment-lifecycle effects, use `--selection native_cpu`. Every attempt
runs a fresh `python -m pytest ... --require-native` process. The diagnostic
stops at the first nonzero exit, signal or timeout, retains separate stdout
and stderr, and atomically updates `report.json` before and after each attempt.
It refuses an existing output directory. A timeout kills the child's process
group, including a debugger inferior. `PASS` means the requested bounded
process checks completed; it does not establish general native safety.

The report records source SHA/status, lockfile hash, tracked-diff hash,
untracked Python hashes, Python/package versions, library identity, exact
command and a named environment allowlist. Dirty source is explicitly marked
`dirty-not-fully-reproducible`; preserve its binary patch separately. Use a
clean commit for reproducible acceptance. Add repeatable `--artifact PATH`
options for the published header, retained build manifest, companion shim and
provider libraries. These options hash files and do not copy private binaries.

For native backtraces, add `--gdb`. GDB must be installed separately; the tool
does not install dependencies. It ignores GDB startup files, keeps ASLR enabled,
sets only the debugger child's locale to `C`, preserves its command file and
uses `--return-child-result`. A stopped signal is a failed diagnostic, not proof
that an untraced process necessarily crashes. At a live stop it records all
threads, library mappings, the PC instructions and registers. Compare with an
ordinary child process and preserve the original failure as separate evidence.
The relevant native fixture retains its physical settings and scientific gates;
this tool changes neither tolerances nor representations.
