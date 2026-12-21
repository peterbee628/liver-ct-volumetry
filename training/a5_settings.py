#!/usr/bin/env python3
"""A5 (revision): measurement settings of the UNIFESP dataset paper vs this pipeline.

Dataset paper (Serpa et al., arXiv 2611.28164): thickest series, TotalSegmentator 3-mm
model, masks eroded in the axial plane by 6 mm (liver and spleen), mean attenuation, no
HU window; positive when mean liver < mean spleen; patient positive if any study positive.

For every labelled study this script measures liver and spleen with both mask sources
(fast 3-mm, normal 1.5-mm), both erosion schemes (axial 6/6 mm, 3-D 5/3 mm), with and
without the -100..150 HU window, and records mean and median.
Output: training/results_normal/a5_settings_studies.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liver_ct_analysis import bbox_slices, erode_mm, largest_component  # noqa: E402

DATA = ROOT / "data" / "unifesp"


def erode_axial(mask, spacing, mm):
    sl = bbox_slices(mask, pad=1)
    out = np.zeros_like(mask)
    if sl is None:
        return out
    sub = mask[sl]
    res = np.zeros_like(sub)
    for z in range(sub.shape[2]):
        if sub[..., z].any():
            res[..., z] = ndimage.distance_transform_edt(sub[..., z], sampling=spacing[:2]) > mm
    out[sl] = res
    return out


def stats(ct, core, window):
    v = ct[core]
    if window:
        v = v[(v >= -100) & (v <= 150)]
    if v.size == 0:
        return np.nan, np.nan
    return float(v.mean()), float(np.median(v))


def main():
    feats = pd.read_csv(ROOT / "training/results_normal/features.csv")
    feats = feats[feats.label.notna()]
    rows = []
    for i, r in enumerate(feats.itertuples(), 1):
        img = nib.load(str(DATA / "nifti" / f"{r.name}.nii.gz"))
        ct = np.asarray(img.dataobj, dtype=np.float32)
        sp = tuple(float(s) for s in img.header.get_zooms()[:3])
        row = dict(name=r.name, case=r.case, label=r.label, desc=r.desc)
        for src, wd in (("fast", "work"), ("normal", "work_normal")):
            for organ in ("liver", "spleen"):
                f = ROOT / "training" / wd / r.name / f"{organ}.nii.gz"
                m = np.asarray(nib.load(str(f)).dataobj) > 0 if f.exists() else None
                if m is None or m.sum() == 0:
                    continue
                m = largest_component(m)
                for er, (mm_l, mm_s) in (("ax6", (6, 6)), ("3d53", (5, 3))):
                    mm = mm_l if organ == "liver" else mm_s
                    core = erode_axial(m, sp, mm) if er == "ax6" else erode_mm(m, sp, mm)
                    if core.sum() < 100:
                        core = m
                    for win in (0, 1):
                        mean, med = stats(ct, core, win)
                        row[f"{src}_{er}_w{win}_{organ}_mean"] = mean
                        row[f"{src}_{er}_w{win}_{organ}_median"] = med
        rows.append(row)
        if i % 20 == 0:
            print(f"[a5] {i}/{len(feats)}", flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "training/results_normal/a5_settings_studies.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "training/results_normal/a5_settings_studies.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
