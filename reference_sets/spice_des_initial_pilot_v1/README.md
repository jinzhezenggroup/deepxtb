# SPICE DES monomer geometry pilot for reduced GFN2 SCC states

This **geometry-only** selection is from MolSSI ML QCArchive singlepoint dataset
340, `SPICE DES Monomers Single Points Dataset v1.1`. The release identity and
SHA-256 of the public dataset, entry-name list, one-entry-per-group audit and
selected entries are frozen in `source.json`. The SPICE DFT energies, forces
and multipoles are never imported as GFN2 labels. Source: [SPICE article](https://doi.org/10.1038/s41597-022-01882-6),
[SPICE 2.0.1 release](https://doi.org/10.5281/zenodo.10975225); data license CC0.

The audit examines the first entry of all 374 source groups. It predeclares
neutral restricted singlet H/C/N/O, 3–14 atoms, zero electronic temperature,
and excludes the eight molecule groups in the original 32-frame fixture.
Every eligible new group contributes conformer indices 0–9, before any native
label or model result is seen. The 109 groups and 1,090 selected entry names
are fixed by `source.json`; SHA-256 sorting of `deepxtb-136-v1:group_id` freezes
87/11/11 whole-molecule train/validation/test groups. The 3–9, 10–12 and
13–14 atom strata are reported separately; native/model behavior for the larger
strata still needs validation before a scientific pilot claim.

`tools/import_qca_initial_geometries.py` checks the original response hashes,
all selected QCSchema charge/multiplicity and atom order, finite bohr
coordinates, source molecule IDs/hashes, mapped SMILES, exact bond-graph
identity across groups, and rigid/permutation-invariant structure fingerprints.
It records every audit rejection category and partition/size/element counts in
the DATA01 metadata. Any changed source, duplicate, missing row or unsupported
state fails before importing. The existing 32-frame importer and its artifact
are independent and unchanged.

## Selective source retrieval

These HTTP requests fetch only entry names and 1,464 QCSchema geometries. They
do not download the full SPICE release. Run them on a networked host; run the
Python importer and its verification in a pinned n4 Slurm compute allocation.
The response files are data artifacts and stay outside Git. Recheck the exact
response hashes in `source.json`; the importer rejects changes.

```bash
base=https://ml.qcarchive.molssi.org/api/v1
curl -fsSL "$base/datasets/singlepoint/340" -o dataset.json
curl -fsSL "$base/datasets/singlepoint/340/entry_names" -o entry_names.json
jq -n --slurpfile names entry_names.json \
  '{names:($names[0] | map({name:.,group:(sub("-[0-9]+$";""))}) \
    | group_by(.group) | map(.[0].name))}' > audit_request.json
curl -fsSL -H 'Content-Type: application/json' \
  --data-binary @audit_request.json \
  "$base/datasets/singlepoint/340/entries/bulkFetch" -o audit_entries.json
```

`source.json` contains the selected groups in `group_splits`. Request indices
0–9 for each group in bounded batches of 500 names:

```bash
jq -n --slurpfile names entry_names.json --slurpfile source \
  reference_sets/spice_des_initial_pilot_v1/source.json \
  '($source[0].group_splits | [.[][]]) as $groups |
   [$names[0][] | . as $name | (sub("-[0-9]+$";"")) as $group |
    (capture("-(?<number>[0-9]+)$").number|tonumber) as $index |
    select(($groups|index($group)) != null and $index < 10) | $name] | sort' \
  > selected_names.json
for segment in 0 1 2; do
  jq -n --slurpfile names selected_names.json --argjson segment "$segment" \
    '{names:($names[0][($segment*500):(($segment+1)*500)])}' \
    > "request-$segment.json"
  curl -fsSL -H 'Content-Type: application/json' \
    --data-binary "@request-$segment.json" \
    "$base/datasets/singlepoint/340/entries/bulkFetch" \
    -o "selected-$segment.json"
done
jq -s add selected-0.json selected-1.json selected-2.json \
  > selected_entries.json
```

The published selection hashes that combined file, so the parser will not
silently use a different response or group list.

```bash
uv run --locked --no-sync python -m tools.import_qca_initial_geometries \
  --selection reference_sets/spice_des_initial_pilot_v1/source.json \
  --dataset dataset.json --entry-names entry_names.json \
  --audit-entries audit_entries.json --selected-entries selected_entries.json \
  --output RUNS/issue136-geometries
```

The output is a DATA01 geometry manifest for `deepxtb.state_labels`. Source
entry names, molecule IDs/hashes, frozen splits and per-frame structure hashes
remain in the manifest; the raw responses and generated arrays remain outside
Git. A successful import verifies the new manifest by reloading it. Later,
independently verify its saved array hashes and split/structure identities with:

```bash
uv run --locked --no-sync python -m tools.import_qca_initial_geometries \
  --verify RUNS/issue136-geometries/manifest.json
```

Native
GFN2 labels and a GPU training result require separate exact library and
Slurm evidence.

## Expanded 10,250-frame follow-up

`source_10250.json` freezes a separate follow-up selection from the same
QCArchive dataset 340 release. It includes all 205 eligible new neutral
H/C/N/O singlet molecule groups with 3–22 atoms and conformers 0–49, for
10,250 geometries. The 109 pilot groups remain included. The 96 additional
groups enter training only; the pilot's 11 validation and 11 test molecule
groups remain identical. Thus the partitions contain 183/11/11 groups and
9,150/550/550 frames. The additional 15–22 atom stratum is experimental and
must be reported separately; the unchanged test molecules do not validate
generalization to that stratum.

The source manifest pins the pilot selection hash, all 21 bounded raw-response
hashes, and the SHA-256 of the combined 10,250 selected QCSchema entries. It
is an input to the same strict geometry importer. The importer checks that
every extra eligible group enters train, the original validation/test groups
stay fixed, and all included groups retain a deterministic order within their
partition. Source records and materialized DATA01 arrays stay outside Git.

To reproduce the expansion, fetch the 205 groups' 50 entries each in batches
of 500 from the `bulkFetch` endpoint described above. Save the 21 responses
under the exact filenames in `source.bulk_response_sha256`. Then run:

```bash
uv run --locked --no-sync python -m tools.merge_qca_initial_entries \
  --selection reference_sets/spice_des_initial_pilot_v1/source_10250.json \
  --response-dir RAW_RESPONSES --output selected_10250.json
```

The merge command verifies each response SHA-256, the complete selected name
set and the combined selected-entry SHA-256 before writing output. Run the importer with
`--selection reference_sets/spice_des_initial_pilot_v1/source_10250.json`
and the same dataset, entry-name and first-entry audit responses as the pilot.
Use `--verify` on the resulting DATA01 manifest before native labeling.

## Size-balanced 10,250-frame correction

`source_10250_balanced.json` is a separate, predeclared split over the same
205 molecule groups and 10,250 geometries. The original 11 validation and 11
test molecules stay in their respective partitions for comparison with the
earlier experiment. A fixed SHA-256 seed assigns nine more small molecules
from the former training partition and 20 of the new 15–22 atom molecules to
each holdout. Exact atom-count quotas include one 22-atom test molecule and
one 22-atom training molecule. Only two such groups exist, so validation has
no 22-atom molecule; report that limitation explicitly. The new partition
contains 125/40/40 molecule groups and 6,250/2,000/2,000 frames. Its six
declared size strata (3–9, 10–12, 13–14, 15–16, 17–18, 19–22 atoms) have
similar train and test proportions. The split uses source molecular identity
and atom count only, without consulting labels, model errors or SCC timing.

The balanced selection pins `source_10250.json` by SHA-256 and uses the same
QCArchive responses and 50 conformers per group. It has its own geometry,
native-label and training identities. The 10,250-frame model trained with the
old split has already seen these added holdout molecules; evaluating it on the
new split would leak training identities. A new model must be trained from
scratch, using only the new training partition for normalization and model
selection. Report results by atom-size stratum as well as over the complete
held-out partition. The old split remains an immutable comparison artifact.
An earlier coarse balanced candidate selected 161/22/22 groups but left
18-, 20-, 21- and 22-atom test molecules absent; its short training attempt
was canceled before selection or test. It must not be reported as size-wide
validation. The source selection SHA-256 for that canceled candidate was
`7507fb9621c10ec58b073d45f767c6654e43cebc643d9b2dd9832e80950ddbe5`.
