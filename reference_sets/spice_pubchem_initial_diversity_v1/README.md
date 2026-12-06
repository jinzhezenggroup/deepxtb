# Issue #136 PubChem molecule-diversity comparison

This is a diagnostic learned-GFN2-initial-state experiment under #136. It
compares more molecule identities with fewer conformers against fewer molecule
identities with more conformers at an approximately fixed 10,000-frame cohort
size. It does not change the native reduced-state ABI or establish SCC speedup.

## Frozen sources and chemical domain

The source is MolSSI ML QCArchive's SPICE PubChem Set 1 and Set 2 Single Points
Dataset v1.3, dataset IDs 405 and 406. Only source QCSchema geometries are used;
published DFT properties are never used as GFN2 SCC-state labels. The selection
requires nonperiodic, neutral restricted singlet molecules containing only H, C,
N and O, with at most 34 atoms. Both source datasets expose 50 geometries per
selected molecule. Dataset metadata, entry-name responses and first-entry
audits are pinned by SHA-256 in [selection.json](selection.json). Full source
responses remain outside Git; the generated DATA01 manifests record their
individual SHA-256 values.

The first-entry audit counted 2,372 groups in dataset 405 and 2,431 in 406.
After the declared element, charge, multiplicity and size filters, 523 unique
molecular graphs remained (265 from 405 and 258 from 406). The graph audit also
excluded graph duplicates with the previous 205-group DES cohort. The frozen
source-only SHA-256 ordering selected 500 groups before any GFN2 labels or model
errors were observed. The source selection file SHA-256 is
`a8764eb7af7225d4c57dfd354518847ea82e579411e1798c6df8a754486b01c3`.

The molecule split is 400 train, 50 validation and 50 test groups. The 160-group
low-diversity training subset is drawn from the 400 training groups, stratified
by source, atom-count bin and N/O presence. No molecule graph appears in more
than one partition. The 50 validation and 50 test groups are identical for both
training arms. The test groups by size are 7/12/14/17 in the 4–14, 15–22,
23–28 and 29–34 atom bins; validation has the same counts, and training has
44/95/119/142. Source and N/O-presence proportions are also similar across
partitions. This does not prove every functional-group distribution matches.

## Conformer selection and immutable geometry cohorts

For each molecule, the geometry selector computes all heavy-atom pair
distances, which are invariant to translation and rotation. It greedily chooses
widely separated conformers starting from a seeded SHA-256 choice and rejects
additional conformers within a 0.02-bohr RMS pair-distance difference. One
molecule has 16 selected conformers; four receive 21 to keep the partition frame
count fixed. All other molecules have 20. The exact frame IDs and rule are
frozen in [conformer_selection.json](conformer_selection.json), SHA-256
`b20c28baec184f06a918276ff09ba9765dcbb4f0db9f5e080ba89620f859ee74`.

| Arm | Train molecules | Train frames | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Higher diversity | 400 | 8,000 | 50 molecules / 1,000 frames | 50 molecules / 1,000 frames |
| Lower diversity | 160 | 8,000 | Same frames | Same frames |

The lower-diversity arm uses all 50 source conformers for each of its 160
training molecules. Its validation and test geometries exactly match the
higher-diversity arm. Both DATA01 manifests were independently reloaded and
passed structure-hash and whole-molecule-split checks. Manifest SHA-256 values:
high `74b40a397d00f2935209073e9dfd29eaca405cd59c6a11fcc5fdae6e785aef5e`;
low `9d4891d1821f587d27977969fd82dfd5b8be1e8f0af442c145ce7eafeaf2c7d7`.
The low-diversity arm retains all source conformers without the 0.02-bohr
near-duplicate thinning applied to the high-diversity arm. This is part of
the tested allocation rule and can affect effective sample diversity. The
frozen `selection.json` description says "mean pair-distance deviation";
the executed importer actually uses the root-mean-square pair-distance
difference shown above. The source selection bytes were preserved after
discovery of this wording error to retain provenance.
The run-specific selector and importer scripts are represented by portable
copies in `tools/experiments/issue136_pubchem_diversity/`; the executed scripts
had SHA-256 values `d186d34db18cf1d111c7a532b9d7f87314543748ad8a4bd838eb8e5b5afdcc79` and
`9c58bc411c6b88e6b7ef78cf3db953e1fb31f813e4a3036e3a9569d8ddf82d38`
for the initial importer attempt, then
`7f299f0cf76c070f72c07bc9538f5d7a7b501a1352ea76bb1f08619bb297b065`
for the successful corrected importer. The initial attempt failed before
writing any geometry artifacts because the older checkout lacked its importer
module.

## Strict native labels and training

Labels use the published howhere7/xtbloom fork at full source commit
`3554cc064baed8f63b84e94d22e2c69010fa6376`, header SHA-256
`98118da7869b5fae97abf0917419728466e0a0a842bd5826aaa529f1dfcc7c87`
and library SHA-256
`91f9bd1ef1c6d13153cb3cd60d2902cbc21828d8b25762159cc8e1b17a215410`.
The route is default-fresh CPU FP64 GFN2 SCC, zero electronic temperature,
500-iteration cap, charge tolerance `1e-10`, and energy tolerance `1e-12`
Hartree. No unconverged state is accepted as a training label.

The high-diversity label export recorded 9,928 PASS / 72 FAIL (7,932 train,
1,000 validation, 996 test PASS). The low-diversity export recorded 9,982 PASS /
18 FAIL (7,986 train, 1,000 validation, 996 test PASS). Every failure was a
strict SCC nonconvergence at 500 iterations; the same four test frames failed
in both arms. One high-diversity training molecule had all 20 labels fail, so
399 of its 400 assigned molecules contributed training labels; all 160
lower-diversity training molecules contributed.
These losses of coverage are preserved rather than hidden by a weaker native
solver setting. Label manifest SHA-256 values: high
`7e002fddd8d3b8a0df3b5c89fbeee4603a9fe20c7def5218b8f3bdd353aba3fc`;
low `8ae9393469ced23248f794dbf3923c666b420a85d6c4ba42b5ed98bd1acff3e3`.

The two models use the same published training code commit
`843e8f970d8fe9855f6d00f77a823e833b3559ab`, RTX 5090 CUDA FP64,
hidden width 32, 16 radial centers, Adam learning rate `1e-3`, seed 17,
batch 16 and 50 epochs, with a hard two-hour limit per model. An initial
100-epoch high-diversity attempt (Slurm job 2859) was canceled after about
24 minutes at epoch 18 because observed epoch duration projected beyond the
two-hour limit; its partial checkpoints and logs were retained outside Git.
The 50-epoch training jobs were Slurm 2880 (high) and 2881 (low), both `PASS`
on node4, RTX 5090 CUDA FP64. Each used Adam, batch 16, seed 17 and the
validation-loss minimum to choose its bundle. The 54-frame difference in
usable training labels caused 24,800 high-diversity versus 25,000
low-diversity optimizer updates. Training took 5,104.34 versus 2,695.67
seconds (85.1 versus 44.9 minutes); peak allocated CUDA memory was 95.8
versus 96.0 MB. The best validation epochs were 47 and 50, with normalized
validation losses 0.31666 and 0.35663. Both jobs finished below the two-hour
per-model limit. The training records have SHA-256
`cb95add20c67c2164446478f5f21e38f4dfc14336620edc912554c65100a2dda`
and `0d2b22b0af34585d9fff8153ed334b694e2efd3d9c229bd9c6c718f6a0632990`;
the selected bundle manifest hashes are
`4f85b17410fd1bf9e5a8f6a7db4c165f1182d64863571b81515b7f2d27a342cb`
and `9c240462e107cfd494847a417fde04467562e63fc8432d0d70accaabea653151`.
The full training histories and checkpoints remain on n4 outside Git.

## Common held-out test and paired SCC results

The test set contains the identical 996 strictly converged GFN2 label frames
from 50 unseen molecules for both arms. The scoring script checks frame IDs,
label-state SHA-256 values, model/geometry/label identities and CUDA FP64.
Its original Slurm job 2882 failed before scoring because the wrapper still
checked for obsolete `e100` history paths; the corrected wrapper ran as job
2916 (`PASS`). The original dependent SCC job 2883 was `NOT RUN` and was
replaced by job 2917 (`PASS`). No model, labels or split changed after the
wrapper correction. Aggregate output is in
[test_metrics.json](diagnostics/test_metrics.json), SHA-256
`50d52faf58cfe57b55fc1e25f86e4408f6348dad30984d7671b9e28fbf736741`.
The executed scoring script SHA-256 is
`8675ab0306e80e4b953a2adda72598c3f398113110eb4bbf5bae44140255fb56`.

| Test RMSE | Higher diversity | Lower diversity | Units |
| --- | ---: | ---: | --- |
| Shell charge | 0.05953 | 0.06835 | e |
| Atomic dipole | 0.04905 | 0.05148 | e bohr |
| Atomic quadrupole | 0.10827 | 0.11424 | e bohr² |

A paired, 2,000-replicate bootstrap resampling the 50 molecules gives 95%
intervals for high-minus-low RMSE of `[-0.02415, +0.01044] e` for shell
charge, `[-0.00320, -0.00157] e bohr` for dipole, and
`[-0.00670, -0.00532] e bohr²` for quadrupole. The shell-charge interval
crosses zero. Size-stratified RMSE appears in the JSON; on 29–34 atoms the
charge values are 0.02942 versus 0.03019 e, so the pooled charge advantage
is concentrated elsewhere, especially the 4–14 atom bin. These are
diagnostic intervals for one frozen split and one seed, not a broad chemistry
generalization claim.

Job 2917 ran an inference-inclusive, CPU-affinity-pinned GFN2 SCC diagnostic
on one frame from each of the same 50 test molecules, with 10 measured
default/learned pairs per frame and two warmups. Both arms completed all
500/500 measured pairs with strict convergence and the same final reduced
state within predeclared absolute gates. Raw attempt and pair records, with
hashes bound to [high summary](diagnostics/pair_high_summary.json) and
[low summary](diagnostics/pair_low_summary.json), remain on n4. The summary
SHA-256 values are
`cc99a9b6061f3e384d771d0afb4f3778fed0645740992fc8c63bb4b0a86c2676`
and `2d333277168f1e061dc1ee2a111b14dee3e02739b5bde000491a0a3ff34cbe85`.
The executed pair script SHA-256 is
`4fd98923a991ba3615514164bc8cf4653cd04e43dee08f59c252870d6360b4f0`.

| Paired SCC measure | Higher diversity | Lower diversity |
| --- | ---: | ---: |
| Pairs with fewer learned SCC iterations | 370/500 | 310/500 |
| Pairs with slower or equal learned total time | 400/500 | 449/500 |
| Median default total time | 25.58 ms | 25.61 ms |
| Median learned total time | 27.54 ms | 27.86 ms |
| Molecules with mean iteration reduction | 37/50 | 31/50 |
| Molecules with mean total-time reduction | 10/50 | 6/50 |
| Mean learned-minus-default iterations, by molecule | -1.04 | -0.84 |
| Mean learned-minus-default total time, by molecule | +0.645 ms | +0.868 ms |

An independent 10,000-replicate molecule-level paired bootstrap finds the
high-minus-low mean total-time penalty is `-0.223 ms`, 95% interval
`[-0.445, -0.005] ms`; the corresponding iteration-difference interval
`[-0.44, +0.06]` crosses zero. See
[molecule audit](diagnostics/pair_molecule_audit.json), SHA-256
`b26d4cc0a9a7697fae463e4f0ee42ac3441cf89af37d1eeb4eb58eb2d26c6fe4`.
The two model arms were timed sequentially rather than interleaved, so this
bootstrap interval captures molecule sampling, not time drift between arms.
The executed molecule-audit script SHA-256 is
`4cf885fb9c623e2d50deaa035981ab0d186a235a4da1e132d2f0c5854e2377e7`.
The portable [audit_pairs.py](../../tools/experiments/issue136_pubchem_diversity/audit_pairs.py)
replayed this aggregate byte for byte from the raw pair files in CPU Slurm
job 2926; Ruff check and format check also passed there.
More training molecules improved some offline state errors and reduced the
runtime penalty, but **neither arm accelerated end-to-end SCC**. No AO density
equivalence, force agreement, or broad chemical transferability was tested.
The single seed, unequal PASS training-frame counts, and different conformer
thinning rules limit causal attribution of every observed difference to
molecule count alone.

Refs #136. Agent: OpenAI Codex (GPT-6).
