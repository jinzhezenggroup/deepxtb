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
The run-specific selector and importer scripts are represented by portable
copies in `tools/experiments/issue136_pubchem_diversity/`; the executed scripts
had SHA-256 values `d186d34db18cf1d111c7a532b9d7f87314543748ad8a4bd838eb8e5b5afdcc79` and
`9c58bc411c6b88e6b7ef78cf3db953e1fb31f813e4a3036e3a9569d8ddf82d38`
for the initial importer attempt, then
`7f299f0cf76c070f72c07bc9538f5d7a7b501a1352ea76bb1f08619bb297b065`
for the successful corrected importer. The initial attempt failed before
writing any geometry artifacts because the older checkout lacked its importer
module.

## Strict native labels and planned comparison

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
in both arms. One high-diversity training molecule had all 20 labels fail.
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
The 50-epoch training and evaluation jobs are 2880–2883. The 54-frame
difference in usable training labels means the realized per-epoch update
counts differ slightly; any final accuracy comparison must report this. Both
models are selected by validation loss, then scored once on their identical
996 PASS test frames. Molecule-level bootstrap intervals and a separate
inference-inclusive paired SCC diagnostic are planned. Training in progress;
no accuracy or speedup conclusion is claimed in this record yet.

Refs #136. Agent: OpenAI Codex (GPT-6).
