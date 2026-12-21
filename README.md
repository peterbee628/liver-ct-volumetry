# liver-ct-volumetry

Open-source automated CT liver volumetry and attenuation measurement, built on
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator).

This is the code for the manuscript *"Open-source automated CT liver volumetry and attenuation
measurement: a multi-dataset validation"* (Chou L-F, Peng B-R, Chien S-W; submitted).

> **Research use only.** Not validated for clinical diagnosis. Attenuation-derived PDFF
> estimates have not been validated against MRI-PDFF in this work.

A Chinese description of the pipeline is in [README_zh.md](README_zh.md).

## What it does

`liver_ct_analysis.py` takes a CT (NIfTI file or DICOM folder) and reports:

| Output | Method |
|---|---|
| Liver volume (mL) | TotalSegmentator liver mask (fast 3-mm or normal 1.5-mm model) |
| Liver, spleen attenuation (HU) | Median within a 3D-eroded mask (5 mm liver, 3 mm spleen), HU window −100 to 150 |
| L − S, L/S | Liver − spleen difference and ratio |
| HU-derived PDFF | PDFF (%) = −0.58 × HU + 38.2 (Pickhardt et al., AJR 2018; 120 kVp), unenhanced CT only |
| Grade | S0 < 5%, S1 5–17.4%, S2 17.4–22.1%, S3 ≥ 22.1% |
| Standard liver volume (optional) | Urata or Vauthey formula from height and weight (`--slv-formula`) |
| Contrast phase | `totalseg_get_phase`; grading is done only for native (unenhanced) scans |
| Exclusion (optional) | Liver vessels and tumours from TotalSegmentator `liver_vessels` |

Results are written as JSON (with warnings for truncated livers, discordant indices and uncertain phase)
and optional overlay images.

> On truly unenhanced CT, the `liver_vessels` model detects almost no vessels and can label diffusely
> fatty parenchyma as "tumour" (see the manuscript). The median and the HU window provide most of the
> robustness; review focal lesions visually.

## Installation

```bash
python -m pip install -r requirements.txt
```

Model weights are downloaded by TotalSegmentator on first use. A GPU is optional; on 4 CPU cores a
study takes about 28 s (fast) or 86 s (normal).

## Usage

```bash
# fully automatic
python liver_ct_analysis.py patient01.nii.gz -o out/patient01 --overlay

# DICOM folder, with standard liver volume
python liver_ct_analysis.py ./dicom/patient01 -o out/p01 --height-cm 170 --weight-kg 72 --slv-formula vauthey

# existing masks
python liver_ct_analysis.py ct.nii.gz --liver-mask liver.nii.gz --spleen-mask spleen.nii.gz

# skip automatic phase detection
python liver_ct_analysis.py ct.nii.gz --phase non-contrast
```

`python liver_ct_analysis.py -h` lists all options.

## Tests

```bash
python test_synthetic.py
```

Synthetic phantoms with known volume and attenuation check volume error (< 0.1%), vessel and tumour
exclusion, grading, and phase-failure handling.

## Reproducing the manuscript

| Analysis | Script | Data |
|---|---|---|
| Volumetry (131 CTs) | `validation/volume_all.py` | MSD Task03 Liver |
| Simulation (oracle / masked / realistic) | `validation/sim_validate.py` | MSD Task03 Liver (first 20) |
| Simulation, fully automated (A1, A2) | `validation/sim_auto.py` | same |
| UNIFESP features, CV, classifier | `training/train_unifesp.py` | UNIFESP Chest CT Fatty Liver (Kaggle) |
| Ablation, calibration, acquisition | `training/revision_analyses.py` | same |
| Dataset-paper measurement settings | `training/a5_settings.py` | same |
| Vessel/tumour exclusion on unenhanced CT | `training/unifesp_vessels.py` | same |
| DICOM header extraction | `tools/fetch_dicom_headers.py` | same |
| Figures and tables | `manuscript/code/make_figures_tables.py` | outputs of the above |

Data sources:

- **MSD Task03 Liver** (CC BY-SA 4.0): http://medicaldecathlon.com
- **UNIFESP Chest CT Fatty Liver**: https://www.kaggle.com/competitions/unifesp-fatty-liver.
  Download it yourself under the competition rules; `tools/fetch_unifesp.py` reads only the needed
  series. UNIFESP-derived per-patient tables are **not** redistributed here.

`validation/results/` holds the per-case Task03 results used for Table 1, Table 2 and Figures 2–3.
`models/steatosis_logreg_unifesp.json` holds the deployed logistic-regression coefficients
(9 features, trained on 226 UNIFESP patients; prevalence 65%, so recalibrate before use elsewhere).

Software versions used: Python 3.13, TotalSegmentator 2.18.0, nnU-Net v2 2.8.1, PyTorch 2.15.0,
scikit-learn 1.9.1, xgboost 3.4.1, pydicom 3.0.2.

## Citation

If you use this code, please cite the manuscript (citation to be added on publication) and
TotalSegmentator (Wasserthal J et al., Radiol Artif Intell 2023;5:e230024).

## License

MIT — see [LICENSE](LICENSE). TotalSegmentator and its model weights have their own licences.
