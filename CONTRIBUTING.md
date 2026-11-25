# Contributing to DeepXTB

DeepXTB is a research codebase. Contributions should remain easy to review,
reproduce, and distinguish from unvalidated scientific claims.

## Workflow

1. Start from the current GitHub `main` branch.
2. Work from an existing scoped issue whenever one owns the behavior. Create a
   new issue before implementation only when no current issue covers the work.
3. Create a dedicated branch such as `fix/64-scc-validation` or
   `feat/69-data-manifest`.
4. Implement one reviewable deliverable. Large issues may be completed through
   several named PR slices instead of being split into artificial issues.
5. Run focused tests first, then the broader checks required by the changed
   capability.
6. Open a PR that states its scope, evidence, and explicit non-scope.
7. Address review and CI results without weakening scientific gates.
8. Merge only when the PR's own claims are supported. Leave the parent issue
   open when acceptance criteria remain.

## Filing issues and label colors

Search existing issues before filing a new one, then use the appropriate bug or
feature/research-task form. Reuse existing labels rather than creating synonyms.
During triage, choose one applicable `kind:*`, `priority:*`, and `effort:*` label,
plus the relevant `area:*` labels when they fit the issue. Use `tracking` for a
parent roadmap/tracker. Reporters without label permissions can still file an
issue; a maintainer can apply the labels during triage.

Label names and colors are separate GitHub settings: names such as `kind:bug`
do not automatically acquire a meaningful color. Use this palette for the
custom issue labels (hex values omit the leading `#`):

| Label | Color | Meaning |
| --- | --- | --- |
| `priority:high` | `b60205` | High priority; red |
| `priority:medium` | `fbca04` | Medium priority; yellow |
| `kind:bug` | `d73a4a` | Defect; red |
| `kind:feature` | `2da44e` | New capability; green |
| `kind:task` | `0075ca` | Repository, tooling, or research task; blue |
| `area:backend` | `1d76db` | Backend integration; blue |
| `area:data` | `006b75` | Data and reference sets; teal |
| `area:inference` | `5319e7` | Prediction and evaluation; purple |
| `area:model` | `7057ff` | Models and representations; violet |
| `area:training` | `0052cc` | Training and gradients; blue |
| `area:validation` | `008672` | Tests and scientific validation; teal |
| `effort:small` | `c2e0c6` | Small estimated effort; pale green |
| `effort:medium` | `fef2c0` | Medium estimated effort; pale yellow |
| `tracking` | `d876e3` | Parent roadmap/tracker; pink-purple |

When creating a missing label, explicitly choose a color that fits its meaning
and add its name/color to this table. Do not leave new semantic labels at the
default gray `ededed`. Reuse the family convention: red/yellow for priority,
red/green/blue for kind, distinct cool colors for areas, pale colors for effort,
and pink-purple for tracking. Keep descriptive names so color is not the only
way to recognize a label's meaning.

To update a color, open the repository's **Issues -> Labels**, select **Edit**
beside the existing label, enter the documented hex value, and save. The change
applies to every issue and PR using that label; do not recreate the label or
reassign issues just to change its color. GitHub's built-in labels keep their
existing colors.

## Branches and commits

Use a dedicated branch for each issue or PR slice. Keep commits focused and use
concise conventional subjects where practical, for example:

- `feat: add ...`
- `fix: reject ...`
- `test: cover ...`
- `docs: document ...`
- `ci: run ...`
- `refactor: separate ...`

Do not rewrite unrelated files or mix cleanup into a scientific fix unless the
cleanup is necessary for the scoped deliverable.

## Pull-request slices

An issue defines an outcome and acceptance contract; it does not have to map to
exactly one PR. If one issue needs several reviewable stages, name them in the
issue/PR, for example:

- Slice A: contract and unit-level mathematics;
- Slice B: native CPU integration and numerical evidence;
- Slice C: optional CUDA/performance integration.

Each PR must say what later slices remain. Use `Refs #N` for a partial slice.
Use `Closes #N` only when the merged result satisfies the issue's full
acceptance contract.

## Scientific evidence

Choose evidence based on the claim, not only on what is easy to run.

- **Unit/regression tests** check software behavior.
- **Identities/invariances** check mathematical structure and physical
  constraints.
- **Independent oracles** reduce the risk that two paths share the same bug.
- **Multi-step finite differences** are expected for derivative claims when an
  independent analytic reference is unavailable or complementary evidence is
  needed. Prefer convergence/error-plateau evidence over one hand-picked step.
- **Native SCC validation** must identify backend, precision, convergence,
  model/settings, and the native dependency used.
- **Training/evaluation claims** should record dataset/split identity, baseline,
  calibration, model/config identity, seed where relevant, coverage/failures,
  and metrics. Negative results are acceptable.

A smoke test showing finite outputs, a nonzero gradient, or a decreasing loss
must not be presented as proof of a complete self-consistent derivative.

## Test status language

Use test status precisely:

- `PASS`: executed and satisfied the stated gate;
- `FAIL`: executed and failed;
- `SKIP`: collected but intentionally skipped under a declared condition;
- `NOT RUN`: not executed;
- `UNAVAILABLE`: required infrastructure/backend was unavailable.

`SKIP`, `NOT RUN`, and `UNAVAILABLE` are not passes. Compile-only CUDA evidence
is not real-GPU runtime evidence.

## Scope and capability boundaries

Every scientific PR should include a `Not validated / out of scope` section.
Examples include CUDA, full DPA4, periodic systems, analytic force training,
higher derivatives, or a real-data accuracy claim when only synthetic fixtures
were used.

When adding or changing public behavior, update documentation so supported,
experimental, diagnostic-only, unvalidated, and unsupported paths remain
visibly distinct.

## Local checks

For the current Python-first repository, the basic local checks are:

```bash
ruff check deepxtb tests
pytest -q
```

When pre-commit is installed, also run:

```bash
pre-commit run --all-files
```

Issue-specific acceptance may require additional native CPU/CUDA or numerical
validation. Follow the active issue rather than treating these basic checks as
a complete scientific gate.

## Isolation

Do not commit credentials, private binary libraries,
developer-specific absolute paths, or unpublished sibling-worktree changes.
Do not silently replace a missing native dependency with `ToyBackend` and call
the native acceptance criterion satisfied.
