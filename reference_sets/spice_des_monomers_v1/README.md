# SPICE DES monomers starter subset

This frozen subset exercises the DeepXTB structure and total-label pipeline.
It contains 32 nonperiodic, neutral singlet conformations from eight H/C/N/O
molecules with 3–9 atoms. It has no charged species, radicals, transition-state
or dissociation series, or periodic cells. Its size does not support a general
accuracy or transferability claim.

| Partition | Whole molecule groups | Frames |
| --- | --- | ---: |
| Train | methane, methanol, methylamine, acetamide | 16 |
| Validation | water, ethene | 8 |
| Test | ethanol, acetonitrile | 8 |

The groups cover all four target elements in training. The source's eight
monomer entry prefixes and the same four indices (0, 12, 25, 37) in each were
chosen by molecule identity, size and split element coverage, before inspecting
reference label values or running xTB or any model on the subset. Upstream
SPICE generates these geometries with a force field and chooses diverse
configurations; indices 0 and 12 come from its initial 25 and indices 25 and 37
from their corresponding nearby configurations. Whole monomers stay together
even when configurations are related. Every selected record is retained.
For later fitting, consume the listed training IDs for energy offsets and fit
parameters, validation IDs for selection, and reserve test IDs for reporting.

## Verify or materialize

From the repository root in the project's locked environment:

```bash
uv run --locked python -m tools.import_spice_des_monomers
uv run --locked python -m tools.import_spice_des_monomers --output outputs/spice-des-v1
```

The first command verifies the source snapshot and split constraints offline.
The second also creates the DATA01 `manifest.json` and frame NPZ files. Use
`load_reference_dataset(..., require_energy=True, require_forces=True)` and
read the fixed frame IDs from `dataset.metadata["splits"]`. The materialized
files are generated output. `source.json` and `records.json` are the reviewable,
versioned source artifacts.

## Provenance

The source is [MolSSI ML QCArchive dataset 340](https://ml.qcarchive.molssi.org/api/v1/datasets/singlepoint/340),
*SPICE DES Monomers Single Points Dataset v1.1*, specification `spec_4`. All
records report the same Psi4 1.4.1 and QCEngine v0.20.1 provenance, with
`wB97M-D3BJ/def2-TZVPPD` and the gradient driver. The electronic temperature
entry is 0 K, the dataset convention for these ground-state single points.
The force-field sampling temperatures in the upstream generator apply to
geometry generation, not to the archived DFT energy.

The selected source fields preserve the QCSchema atom order, molecular
charge and multiplicity, archived geometry in bohr, and the reported
`dft total energy` in Hartree and `dft total gradient` in Hartree/bohr. The
importer passes the gradient convention to DATA01, which writes force as
the negative Cartesian gradient. It does not substitute the SPICE formation
energy. The source [release configuration](https://github.com/openmm/spice-dataset/blob/f14beb39133f25b19eb3df16cc377abd61b9ae90/downloader/config.yaml)
and [downloader](https://github.com/openmm/spice-dataset/blob/f14beb39133f25b19eb3df16cc377abd61b9ae90/downloader/downloader.py)
document the selected subset and source fields. The
[upstream geometry generator](https://github.com/openmm/spice-dataset/blob/f14beb39133f25b19eb3df16cc377abd61b9ae90/des370k/createDESMonomers.py)
documents the original conformer selection procedure.

The [SPICE data license statement](https://github.com/openmm/spice-dataset/blob/f14beb39133f25b19eb3df16cc377abd61b9ae90/README.md)
covers all SPICE data under CC0-1.0, including these recorded coordinates and
DFT properties from the listed DES monomers source subset.
Cite [the SPICE article](https://doi.org/10.1038/s41597-022-01882-6)
and [SPICE 2.0.1](https://doi.org/10.5281/zenodo.10975225) when using the data.
This subset takes the original QCArchive fields directly and does not
download or sample the SPICE release HDF5.

`records.json` is a field projection of the five source responses (518,666
bytes in total). Each joined row retains the QCArchive dataset entry,
specification, record ID, and QCSchema molecule ID/hash. The offline validator
checks the byte hash of the field projection. `source.json` also records the
hashes of the original JSON HTTP response bodies from 2026-11-26:

| File | Method and path, relative to `https://ml.qcarchive.molssi.org/api/v1` |
| --- | --- |
| `dataset.json` | GET `/datasets/singlepoint/340` |
| `specifications.json` | GET `/datasets/singlepoint/340/specifications` |
| `entries.json` | POST `/datasets/singlepoint/340/entries/bulkFetch`, with `names` |
| `records-map.json` | POST `/datasets/singlepoint/340/records/bulkFetch`, with `entry_names` and `specification_names: ["spec_4"]` |
| `singlepoints.json` | POST `/records/singlepoint/bulkGet`, with mapped record `ids` and `include: ["id", "status", "molecule_id", "specification", "properties", "compute_history"]` |

For the two entry requests, take the source entry names from
`records.json` in train, validation, test order as listed in
`source.json`. For the final request, retain the record ID order returned
by the record-mapping response. Use JSON bodies for the POST requests. If
the original responses are available locally, pass their directory as
`--raw-responses` to verify the recorded HTTP hashes too. A later upstream
response may differ in bytes, even when the selected scientific fields
agree. The included snapshot is the source for deterministic re-import.
