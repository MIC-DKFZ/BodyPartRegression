# Body Part Regression on FLAME

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its [license](../LICENSE).</sub>

Runs [Body Part Regression](../README.md) (BPR) on FLAME data nodes: for every CT volume of a node, BPR predicts a
score per slice (pelvis 0 to head 100) and derives the examined body part. Images never leave the node. The
result contains only opaque IDs and the BPR output per volume, no file names, paths, UIDs or patient attributes.

## How it works

1. **Input.** The analysis reads the node's S3 data store. DICOM files are found by content (with or without
   `.dcm`), grouped into series and split into single 3D volumes. NIfTI and NRRD are read only when listed in
   `--file_endings`. Archives (`.tar`, also compressed) are unpacked; nested folders are fine. DICOM is loaded
   in a separate process, so the analysis keeps answering the node's health check during long loads.
2. **IDs.** Images get the IDs `case-0001`, `case-0002`, …; a series with several volumes gets `case-0001-1`,
   `case-0001-2`, … in file order. The mapping from case ID to its source (path in the archive, series UID) is
   stored in node-local storage only (`save_intermediate_data(location="local", tag="input-mapping")`). The IDs
   follow the sorted paths, so the same data always gets the same IDs.
3. **Checks.** Only CT is processed: DICOM series of another modality are listed with a message. Volumes with
   fewer than 3 slices and images that cannot be read are listed as well.
4. **Body Part Regression.** Each CT volume is converted to NIfTI on the node and passed to the public BPR model
   (CPU).

## Running it on the FLAME Hub

1. Select the BPR master image (`python/use-cases/bpr` in
   [PrivateAIM/master-images](https://github.com/PrivateAIM/master-images)). It contains this repository and the
   public BPR model.
2. Upload `flame/analysis.py` and `flame/input_crawler.py`, and choose `analysis.py` as the entrypoint.
3. Optional arguments, one entry per argument (`--flag=value`, or the flag and each value as separate entries):

| Argument | Default | Description |
|---|---|---|
| `--image_data` | all files | S3 key of the input images |
| `--file_endings` | `.dcm` | file types to read, e.g. `.dcm .nii.gz .nii .nrrd` |
| `--query_keys` | | S3 keys to request; by default `--image_data` or all keys |

## Output

A pickle with a list of one dictionary per node:

```python
[
    {
        "case-0001": {"json": {"cleaned slice scores": [...], "body part examined tag": "CHEST", ...}},
        "case-0002": {"basic_error": "Modality MR is not supported, only CT."},
        "summary": {"n_cases": 2, "n_dicom_series": 2, "n_volume_files": 0, "n_invalid": 0, "skipped_files": {}},
        "node_id": "8f3c…",
    },
]
```

| Field | Meaning |
|---|---|
| `json` | the BPR result of a volume, see below |
| `basic_error` | why a case or volume has no result (fixed messages, no paths) |
| `summary` | counts of the input, no IDs; `skipped_files` counts files that were not used, by reason. If the input cannot be read at all (e.g. an archive with links), it only has an `error` |
| `node_id` | the FLAME ID of the node that sent this entry. The list is not ordered by node, so use this ID to tell the nodes apart |

The BPR result contains the cleaned and the unprocessed slice scores, the slice indices per body part (legs,
pelvis, abdomen, chest, shoulder-neck, head), the derived `body part examined tag` (e.g. `CHEST`,
`HEAD-NECK-CHEST-ABDOMEN-PELVIS`), the look-up table from scores to landmarks, `reverse z-ordering` (1 if the
patient height decreases with the slice index) and `valid z-spacing` (1 if the slice spacing looks plausible).

## Tests

```bash
cd flame
pip install pytest  # not part of the master image
python -m pytest tests
```

The tests use synthetic volumes only and need the packages and the model of the master image, so run them in
that image.

## License and citation

The code is under the Apache License 2.0 of this repository. The public BPR model
([Zenodo 5113483](https://zenodo.org/records/5113483)) is licensed under CC BY-SA 4.0; please also cite its
training data as listed there. If you use BPR, please cite it as given in the [main README](../README.md):

```text
Sarah Schuhegger. (2021). MIC-DKFZ/BodyPartRegression: (v1.0). Zenodo. https://doi.org/10.5281/zenodo.5195341
```

## Funding

This work is funded by the Medical Informatics Initiative project "PrivateAIM" (funding number 01ZZ2316M).
