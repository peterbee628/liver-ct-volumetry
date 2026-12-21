#!/usr/bin/env python3
"""A1 (revision): what does the liver_vessels model exclude on true non-contrast CT?

Runs TotalSegmentator liver_vessels on a stratified random sample of UNIFESP training
studies (seed 42; n per examination type from argv, default 20) and records the
excluded vessel / tumour volume inside the normal-mode liver mask, and the change in
median liver attenuation when the pipeline excludes them.
Output: training/results_normal/unifesp_vessels.csv
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liver_ct_analysis import analyze  # noqa: E402

DATA = ROOT / "data" / "unifesp"
WORK = ROOT / "training" / "work_normal"
OUT = ROOT / "training" / "results_normal" / "unifesp_vessels.csv"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    import torch
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    from totalsegmentator.python_api import totalsegmentator
    f = pd.read_csv(ROOT / "training/results_normal/features.csv")
    f = f[f.label.notna()]
    samp = pd.concat([g.sample(min(n, len(g)), random_state=42) for _, g in f.groupby(f.desc.str.lower())])
    rows = []
    for r in samp.itertuples():
        d = WORK / r.name / "vessels"
        ct_p = DATA / "nifti" / f"{r.name}.nii.gz"
        if not (d / "liver_vessels.nii.gz").exists():
            tmp = d / "_t"
            totalsegmentator(str(ct_p), str(tmp), task="liver_vessels", quiet=True, nr_thr_saving=1)
            d.mkdir(parents=True, exist_ok=True)
            for k in ("liver_vessels", "liver_tumor"):
                shutil.move(str(tmp / f"{k}.nii.gz"), str(d / f"{k}.nii.gz"))
            shutil.rmtree(tmp)
        img = nib.load(str(ct_p))
        liv = np.asarray(nib.load(str(WORK / r.name / "liver.nii.gz")).dataobj) > 0
        spl = np.asarray(nib.load(str(WORK / r.name / "spleen.nii.gz")).dataobj) > 0
        ves = np.asarray(nib.load(str(d / "liver_vessels.nii.gz")).dataobj) > 0
        tum = np.asarray(nib.load(str(d / "liver_tumor.nii.gz")).dataobj) > 0
        a = analyze(img, liv, spl if spl.any() else None, r.name, phase="non-contrast")
        b = analyze(img, liv, spl if spl.any() else None, r.name, phase="non-contrast", vessel_mask=ves, tumor_mask=tum)
        vml = float(np.prod(img.header.get_zooms()[:3])) / 1000
        rows.append(dict(name=r.name, case=r.case, desc=r.desc, label=r.label,
                         liver_ml=round(liv.sum() * vml, 1),
                         vessel_ml=round((ves & liv).sum() * vml, 1), tumor_ml=round((tum & liv).sum() * vml, 1),
                         liver_hu_noexcl=a.liver.hu_median, liver_hu_excl=b.liver.hu_median,
                         ls_noexcl=a.liver_minus_spleen_hu, ls_excl=b.liver_minus_spleen_hu))
        print(f"[vessels] {r.name} ({r.desc}): vessels {rows[-1]['vessel_ml']} mL, tumour {rows[-1]['tumor_ml']} mL, "
              f"HU {a.liver.hu_median} -> {b.liver.hu_median}", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
