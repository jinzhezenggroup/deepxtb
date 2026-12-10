# AGENTS.md

This file applies to the entire DeepXTB repository unless a more deeply nested
`AGENTS.md` explicitly overrides it for a subtree.

## Project boundary

DeepXTB is a research codebase for self-consistent machine-learned corrections
to xTBloom. Scientific correctness, explicit capability boundaries, and
reproducibility take priority over making a prototype appear complete.

`CONTRIBUTING.md` is the repository-wide contribution workflow and is mandatory
reading before material development work. Follow its branch/commit conventions,
PR-slice rules, `Refs` versus `Closes` semantics, validation-status language,
and scope/capability boundaries. This `AGENTS.md` adds agent-specific operating
requirements; it does not replace or duplicate the shared contribution guide.

## Optional local developer overlay

Before configuring or managing the environment, or running or testing code, AI
MUST read `AGENTS.local.md` at the repository root if it exists. That file
contains developer-specific personal requirements, is intentionally local-only,
and MUST NOT be committed or pushed. Other developers may omit, modify, or
remove their own copy. It supplements this file and cannot weaken or override
repository rules, higher-priority instructions, or required scientific
validation.

Before changing architecture or scientific semantics, also read `README.md`,
`DESIGN.md`. GitHub `main` and the active issue are the source of truth for
repository work.

## xTBloom source

Use upstream [jinzhezenggroup/xtbloom](https://github.com/jinzhezenggroup/xtbloom)
for all new DeepXTB CPU development, builds and validation that use xTBloom
(starting from commit `f66420b86e7f791ef992209a6a91b92400b1493f` for the public
caller-owned GFN2 SCC initial-state C ABI). Pin the full published commit, build
in an isolated checkout, and record the exact source, header and shared-library
identities. Use the pinned build for any Python adapter used alongside it.
Historical evidence from the earlier [howhere7/xtbloom](https://github.com/howhere7/xtbloom)
fork remains valid as source lineage for recorded runs.

On n4, fetch upstream xTBloom by Git and check out the pinned commit. Use a Git
bundle transferred from a trusted checkout when n4 cannot reach GitHub.
Build the shared library in a Slurm compute allocation and select it explicitly
with `DEEPXTB_XTBLOOM_LIBRARY` or the command's `--library` argument.
[CPU build procedure](docs/native-cpu-reference.md)

Keep any upstream xTBloom or deepmd-kit working copies intact and use only
published revisions of their code.

## Start-of-task protocol

Before material work:

1. Read `CONTRIBUTING.md` and apply its contribution and validation rules to the
   task and eventual PR.
2. Read the active leaf issue, its roadmap/tracker, direct prerequisites, and
   any issue that blocks the requested acceptance criteria.
3. Recheck current `main`, relevant open pull requests, and the files that own
   the behavior being changed. Do not implement from archived issue claims or
   unpushed local work.
4. Record the intended scope, acceptance criteria, and validation plan.
5. Create a dedicated branch for the issue or PR slice. Keep unrelated changes
   out of the branch.
6. If a task is too large for one reviewable PR, keep one issue and split the
   implementation into named slices (for example `A`, `A1`, `B`). State which
   acceptance items each slice does and does not satisfy.

## Change discipline

- Prefer one reviewable deliverable per PR. A single issue may require several
  PR slices; do not create artificial issues only to split implementation.
- Preserve unsupported and experimental boundaries. An API, callback, code
  path, or finite output does not by itself establish a supported scientific
  capability.
- Fail closed when a requested scientific state is invalid or unsupported.
  Unconverged SCC, incompatible representations, missing derivative support,
  and unavailable native capabilities must not silently fall back to a weaker
  interpretation unless the active issue explicitly defines and validates that
  fallback.
- Do not weaken tolerances, skip checks, or relabel unavailable evidence to
  make an implementation pass.
- Keep commits focused. Conventional prefixes such as `feat:`, `fix:`,
  `test:`, `docs:`, `refactor:`, `perf:`, `ci:`, and `chore:` are preferred.

## Scientific validation

Use the smallest relevant checks while iterating, then the strongest applicable
validation before handoff. Evidence should progress as far down this ladder as
the claim requires:

1. unit and regression tests;
2. mathematical identities, invariances, conservation laws, and symmetry
   checks;
3. independent analytic or external oracles where available;
4. multi-step numerical differences for derivatives, including convergence or
   stable-error behavior rather than a single convenient step size;
5. real native SCC evidence with explicit backend, precision, convergence, and
   dependency identity;
6. end-to-end training/evaluation evidence for learning claims, with frozen
   data splits and baseline/calibration comparisons.

A passing unit test is not automatically evidence for a scientific claim.
Likewise, a nonzero gradient or decreasing smoke loss is not evidence that a
self-consistent derivative is correct.

Report exact commands and results when practical. Distinguish `PASS`, `FAIL`,
`SKIP`, `NOT RUN`, and `UNAVAILABLE`. A skipped CUDA/native test is never a
CUDA/native pass.

For numerical claims, record the physical/model configuration that materially
changes the result: units, charge/multiplicity, energy kind/temperature,
representation, SCC settings, derivative mode, reference source, and relevant
source/library identities.

Negative results are valid evidence. Preserve enough information to explain
why a candidate was rejected instead of tuning the record until every
experiment appears successful.

## Pull requests

Every substantive PR should make these boundaries easy to review:

- what changed and why;
- the issue and, when relevant, the PR slice;
- validation performed, including numerical/scientific evidence beyond test
  counts when the claim requires it;
- what was not validated or remains out of scope;
- remaining acceptance items, blockers, or follow-up work.

Use `Refs #N` when a PR contributes to an issue but leaves acceptance criteria
open. Use `Closes #N` only when the issue's acceptance contract is fully
satisfied by the merged state. Do not close a parent merely because one slice
landed.

Do not claim CUDA, native xTBloom, DPA4, analytic-force training, periodic, or
other capability from a compile-only or synthetic fixture unless the relevant
issue explicitly defines that fixture as sufficient evidence.

## Tests and local hygiene

The repository is Python-first. Run the focused tests for the changed behavior
and the repository's lightweight checks before handoff when available. Core,
native CPU, and native CUDA validation are distinct surfaces. Native-library
absence may be an ordinary-development skip only when the test contract says
so; an explicit native-acceptance run must fail when its required backend is
unavailable.

Do not add developer-specific absolute paths, credentials, binary libraries,
private data, or shared environment mutations to committed configuration.

## Documentation and capability claims

Update user/developer documentation when public behavior or supported scope
changes. Prefer explicit states such as `supported`, `experimental`,
`diagnostic-only`, `not validated`, and `unsupported` over broad claims.

The radial reference, native callbacks, CUDA device experiments, and future
DPA4/response paths must remain distinguishable when their scientific and
backend contracts differ.

## AI-assisted development

AI-generated code is reviewed under the same scientific and repository gates
as human-written code. GitHub issue/PR text generated by an agent should state
the agent and model when known. Do not invent client versions, model settings,
benchmark results, or test runs that were not actually observed.
