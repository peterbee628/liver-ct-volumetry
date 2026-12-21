#!/usr/bin/env python3
"""
A1 + A2 (revision): fully automated analysis of the simulated non-contrast images.

For every case x PDFF level the simulated image is generated exactly as in
sim_validate.stage_simulate (same crop and random seed, so voxel values inside the
liver are identical to the oracle / realistic / masked scenarios). It is pasted into
the original CT and cropped to the liver + spleen region with a 30-mm margin. On
that image we rerun:

  * TotalSegmentator liver + spleen (fast 3-mm model)   -> A2: Dice vs expert mask
  * TotalSegmentator liver_vessels (vessels + tumours)  -> A1: pipeline exclusion

The scenarios written per image are:

  auto_noexcl   automated masks from the simulated image, no exclusion
  auto_excl     the same masks with the pipeline's own vessel and tumour exclusion

Usage: python validation/sim_auto.py [--cases N] [--levels 0,3,...] [--threads 4]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from sim_validate import (PDFF_LEVELS, bbox_slices, dice, hu_for_pdff, list_cases,  # noqa: E402
                          load_case, load_ts, make_truth_masks, simulate_native,
                          true_grade, write_csv)
from liver_ct_analysis import analyze  # noqa: E402


def run_ts(path: Path, out: Path, **kw) -> None:
    from totalsegmentator.python_api import totalsegmentator
    totalsegmentator(str(path), str(out), quiet=True, nr_thr_saving=1, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE.parent / "data" / "Task03_Liver")
    ap.add_argument("--work", type=Path, default=HERE / "work")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--levels", default=",".join(map(str, PDFF_LEVELS)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    levels = [int(x) for x in a.levels.split(",")]
    cases = list_cases(a.data, a.cases)
    rows = []
    out_csv = a.out / "sim_auto_results.csv"
    for ci, c in enumerate(cases):
        img0, lab0 = load_case(a.data, c)
        ct0 = np.asarray(img0.dataobj, dtype=np.float32)
        spacing = tuple(float(s) for s in img0.header.get_zooms()[:3])
        ts_liver0, ts_spleen0 = load_ts(a.work, c, img0)
        union0 = (lab0 > 0) | ts_liver0 | (ts_spleen0 if ts_spleen0 is not None else False)
        # crop identical to stage_simulate (pad 10 voxels)
        sl = bbox_slices(union0, pad=10)
        ct, lab = ct0[sl], lab0[sl]
        ts_spleen = ts_spleen0[sl] if ts_spleen0 is not None else None
        liver_all, parenchyma, vessels, tumor = make_truth_masks(ct, lab, spacing)
        # wider crop for segmentation (30 mm margin)
        padv = [int(np.ceil(30 / s)) for s in spacing]
        big = tuple(slice(max(s.start - p, 0), min(s.stop + p, n))
                    for s, p, n in zip(sl, padv, ct0.shape))
        inner = tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(sl, big))
        aff_big = img0.affine.copy()
        aff_big[:3, 3] = img0.affine[:3, :3] @ np.array([b.start for b in big]) + img0.affine[:3, 3]
        aff_small = img0.affine.copy()
        aff_small[:3, 3] = img0.affine[:3, :3] @ np.array([s.start for s in sl]) + img0.affine[:3, 3]
        vml = float(np.prod(spacing)) / 1000
        for pdff in levels:
            d = a.work / c / f"auto_pdff{pdff}"
            done = d / "liver_vessels.nii.gz"
            rng = np.random.default_rng(a.seed + 1000 * ci + pdff)  # same seed as stage_simulate
            sim = simulate_native(ct, parenchyma, vessels, tumor, ts_spleen, spacing, pdff, rng)
            t0 = time.time()
            if not done.exists():
                d.mkdir(parents=True, exist_ok=True)
                full = ct0[big].copy()
                full[inner] = sim
                p = d / "sim.nii.gz"
                nib.save(nib.Nifti1Image(full, aff_big), str(p))
                run_ts(p, d, roi_subset=["liver", "spleen"], fast=True)
                tv = d / "_v"
                run_ts(p, tv, task="liver_vessels")
                for k in ("liver_vessels", "liver_tumor"):
                    shutil.move(str(tv / f"{k}.nii.gz"), str(d / f"{k}.nii.gz"))
                shutil.rmtree(tv)
                p.unlink()
            secs = time.time() - t0

            def load(name):
                f = d / f"{name}.nii.gz"
                if not f.exists():
                    return None
                return np.asarray(nib.load(str(f)).dataobj)[inner] > 0
            liv, spl = load("liver"), load("spleen")
            ves, tum = load("liver_vessels"), load("liver_tumor")
            spl = spl if spl is not None and spl.any() else None
            simg = nib.Nifti1Image(sim, aff_small)
            base = dict(case=c, true_pdff=pdff, true_hu=round(hu_for_pdff(pdff), 1),
                        true_grade=true_grade(pdff),
                        dice_liver=round(dice(liver_all, liv), 4),
                        auto_liver_ml=round(liv.sum() * vml, 1), gt_liver_ml=round(liver_all.sum() * vml, 1),
                        true_vessel_ml=round(vessels.sum() * vml, 1), true_tumor_ml=round(tumor.sum() * vml, 1),
                        auto_vessel_ml=round((ves & liv).sum() * vml, 1),
                        auto_tumor_ml=round((tum & liv).sum() * vml, 1),
                        dice_vessel=round(dice(vessels, ves), 4) if vessels.any() else None,
                        dice_tumor=round(dice(tumor, tum), 4) if tumor.any() else None,
                        seg_seconds=round(secs, 1))
            for scen, vm, tm in (("auto_noexcl", None, None), ("auto_excl", ves, tum)):
                r = analyze(simg, liv, spl, c, phase="non-contrast", vessel_mask=vm, tumor_mask=tm)
                rows.append(dict(base, scenario=scen, meas_hu=r.liver.hu_median,
                                 est_pdff=r.estimated_pdff_percent, est_grade=r.steatosis_grade,
                                 ls_diff=r.liver_minus_spleen_hu))
            print(f"[auto] {c} PDFF {pdff:>2}%: Dice {base['dice_liver']:.3f}, "
                  f"vessels {base['auto_vessel_ml']} mL (true {base['true_vessel_ml']}), "
                  f"tumour {base['auto_tumor_ml']} mL (true {base['true_tumor_ml']}), "
                  f"PDFF {rows[-2]['est_pdff']} -> {rows[-1]['est_pdff']}  [{secs:.0f} s]", flush=True)
        write_csv(out_csv, rows)
    write_csv(out_csv, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
