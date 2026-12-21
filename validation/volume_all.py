#!/usr/bin/env python3
"""A7 (revision): liver volumetry on all 131 MSD Task03 training cases.

Downloads each remaining case from the public MSD tar (HTTP Range), runs
TotalSegmentator (normal model, same settings as sim_validate.stage_segment),
records Dice and volume against the expert mask, and deletes the CT of cases >= 20
afterwards to save disk (labels and automated masks are kept).
Output: validation/results/volume_validation_all.csv
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_validate import dice, stage_segment, write_csv  # noqa: E402

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"
DATA = HERE.parent / "data" / "Task03_Liver"
WORK = HERE / "work"
OUT = HERE / "results" / "volume_validation_all.csv"


def fetch(entry, dest: Path):
    if dest.exists() and dest.stat().st_size == entry["size"]:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    s, e = entry["offset"], entry["offset"] + entry["size"] - 1
    for _ in range(5):
        r = subprocess.run(["curl", "-s", "-f", "-m", "1800", "-r", f"{s}-{e}", "-o", str(dest), URL])
        if r.returncode == 0 and dest.stat().st_size == entry["size"]:
            return
    raise RuntimeError(f"download failed: {dest}")


def main():
    import torch
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    idx = {e["name"]: e for e in json.load(open(HERE.parent / "data" / "task03_index.json"))}
    cases = [f"liver_{i}" for i in range(131)]
    rows = []
    for c in cases:
        img_p, lab_p = DATA / "imagesTr" / f"{c}.nii.gz", DATA / "labelsTr" / f"{c}.nii.gz"
        have_mask = (WORK / c / "ts" / "liver.nii.gz").exists()
        if not lab_p.exists():
            fetch(idx[f"Task03_Liver/labelsTr/{c}.nii.gz"], lab_p)
        if not have_mask:
            fetch(idx[f"Task03_Liver/imagesTr/{c}.nii.gz"], img_p)
            stage_segment(DATA, WORK, [c], fast=False)
        lab_img = nib.load(str(lab_p))
        lab = np.asarray(lab_img.dataobj).astype(np.uint8)
        ts = np.asarray(nib.load(str(WORK / c / "ts" / "liver.nii.gz")).dataobj) > 0
        gt = lab > 0
        z = lab_img.header.get_zooms()[:3]
        vml = float(np.prod(z)) / 1000
        r = dict(case=c, slice_mm=round(float(z[2]), 2), n_slices=int(lab.shape[2]),
                 gt_ml=round(gt.sum() * vml, 1), ts_ml=round(ts.sum() * vml, 1),
                 tumor_ml=round((lab == 2).sum() * vml, 1), dice=round(dice(gt, ts), 4))
        r["err_ml"] = round(r["ts_ml"] - r["gt_ml"], 1)
        r["err_pct"] = round(100 * r["err_ml"] / r["gt_ml"], 2)
        rows.append(r)
        print(f"[volume_all] {c}: GT {r['gt_ml']} TS {r['ts_ml']} ({r['err_pct']:+.1f}%) Dice {r['dice']}", flush=True)
        if int(c.split("_")[1]) >= 20 and img_p.exists():
            img_p.unlink()
        write_csv(OUT, rows)


if __name__ == "__main__":
    main()
