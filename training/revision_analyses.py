#!/usr/bin/env python3
"""Revision analyses on the UNIFESP cohort (normal-mode features).

A3  feature-set ablation with identical repeated CV folds:
      full (10 features), no truncation (9), liver median only, L - S only
A6  calibration of out-of-fold probabilities: Brier score, calibration intercept and
    slope, 10-bin reliability curve
A4  acquisition parameters from DICOM headers (kVp, tube current, exposure, kernel,
    slice thickness) and exploratory stratification of fixed rules
A5  summary of measurement-setting steps (needs a5_settings_studies.csv)

Output: training/results_normal/revision_stats.json and revision_*.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training" / "results_normal"
DATA = ROOT / "data" / "unifesp"
FULL = ["liver_hu_median", "liver_hu_mean", "liver_hu_p25", "liver_hu_p75", "liver_hu_std",
        "spleen_hu_median", "spleen_hu_mean", "ls_diff", "ls_ratio", "liver_truncated"]
SETS = {"full10": FULL,
        "no_truncation9": [f for f in FULL if f != "liver_truncated"],
        "liver_median": ["liver_hu_median"],
        "ls_diff": ["ls_diff"]}
RNG = np.random.default_rng(42)
B = 2000


def cv_oof(X, y, repeats=10, seed=42):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    oof = np.zeros((repeats, len(y)))
    for i, (tr, te) in enumerate(cv.split(X, y)):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        oof[i // 5, te] = m.predict_proba(X[te])[:, 1]
    return oof


def boot_idx(n):
    for _ in range(B):
        b = RNG.integers(0, n, n)
        yield b


def cls(y, p, thr=0.5):
    yh = p >= thr
    tp = int((yh & (y == 1)).sum()); tn = int((~yh & (y == 0)).sum())
    return dict(sens=tp / (y == 1).sum(), spec=tn / (y == 0).sum(), acc=(tp + tn) / len(y), tp=tp, tn=tn,
                fp=int((yh & (y == 0)).sum()), fn=int((~yh & (y == 1)).sum()))


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope_m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    # calibration-in-the-large: intercept with logit as offset (one Newton fit)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp)))
        a += (y - q).sum() / (q * (1 - q)).sum()
    bins = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    curve = [dict(pred=float(p[idx == k].mean()), obs=float(y[idx == k].mean()), n=int((idx == k).sum()))
             for k in range(10) if (idx == k).any()]
    return dict(brier=float(brier_score_loss(y, p)), cal_intercept=float(a),
                cal_slope=float(slope_m.coef_[0, 0]), curve=curve)


def main():
    d = pd.read_csv(OUT / "patient_features.csv")
    y = d.label.values.astype(int)
    res: dict = {"n": int(len(y)), "prevalence": float(y.mean())}

    # ---------------- A3
    oofs = {k: cv_oof(d[v].values, y) for k, v in SETS.items()}
    pm = {k: o.mean(axis=0) for k, o in oofs.items()}
    a3 = {}
    for k, p in pm.items():
        aucs = [roc_auc_score(y[b], p[b]) for b in boot_idx(len(y)) if len(set(y[b])) == 2]
        per_rep = [roc_auc_score(y, o) for o in oofs[k]]
        a3[k] = dict(auc=float(roc_auc_score(y, p)), ci=list(np.percentile(aucs, [2.5, 97.5])),
                     auc_mean_over_repeats=float(np.mean(per_rep)), auc_sd_over_repeats=float(np.std(per_rep)),
                     **cls(y, p), brier=float(brier_score_loss(y, p)))
        if k != "full10":
            diffs = [roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], pm["full10"][b])
                     for b in boot_idx(len(y)) if len(set(y[b])) == 2]
            a3[k]["delta_vs_full"] = [float(roc_auc_score(y, p) - roc_auc_score(y, pm["full10"])),
                                      *np.percentile(diffs, [2.5, 97.5]).tolist()]
    res["A3"] = a3
    np.save(OUT / "revision_oof_sets.npy", np.stack([pm[k] for k in SETS]))

    # ---------------- A6
    res["A6"] = {k: calib(y, pm[k]) for k in SETS}
    # check with the stored OOF of the published model (same folds; should be identical to full10)
    old = np.load(OUT / "oof_mean.npy")[1]
    res["A6"]["stored_full10_max_abs_diff"] = float(np.abs(old - pm["full10"]).max())

    # ---------------- A4
    h = pd.read_csv(DATA / "series_headers.csv")
    meta = pd.read_csv(DATA / "series_meta.csv", header=None,
                       names=["name", "case", "study", "series", "n", "desc", "sxy", "sz"])
    j = meta.merge(h, on=["study", "series"], suffixes=("", "_h"))
    lab = set(pd.read_csv(DATA / "train.csv").iloc[:, 0])
    j["train"] = j.case.isin(lab)
    a4 = {"all_series": dict(n=int(len(h)), kvp=h.KVP.value_counts().to_dict(),
                             kernel=h.ConvolutionKernel.value_counts().to_dict(),
                             ctdivol_available=bool(h.CTDIvol.notna().any()),
                             manufacturer_available=bool(h.Manufacturer.notna().any()))}
    jt = j[j.train]
    a4["analysed_train_series"] = dict(
        n=int(len(jt)), kvp=jt.KVP.value_counts().to_dict(), kernel=jt.ConvolutionKernel.value_counts().to_dict(),
        mA_median_iqr=np.percentile(jt.XRayTubeCurrent, [50, 25, 75]).tolist(),
        mAs_median_iqr=np.percentile(jt.Exposure, [50, 25, 75]).tolist(),
        thickness=jt.SliceThickness.value_counts().to_dict(),
        non120_cases=jt.loc[jt.KVP != 120, "case"].tolist())
    # per-patient mean exposure and exploratory stratification (low vs high exposure)
    pe = jt.groupby("case").agg(mAs=("Exposure", "mean"), kvp=("KVP", "max"), thick=("SliceThickness", "max")).reset_index()
    dd = d.merge(pe, on="case", how="left")
    rules = {"liver_lt_40": dd.liver_hu_median < 40,
             "pdff_ge_5": (-0.58 * dd.liver_hu_median + 38.2) >= 5,
             "ls_lt_0": dd.ls_diff < 0}
    strata = {}
    for gname, gsel in (("chest", dd.is_chest == 1), ("abdomen", dd.is_chest == 0)):
        med = dd.loc[gsel, "mAs"].median()
        for lvl, sel in (("low_mAs", gsel & (dd.mAs <= med)), ("high_mAs", gsel & (dd.mAs > med))):
            yy = y[sel.values]
            strata[f"{gname}|{lvl}"] = {"n": int(sel.sum()), "mAs_cut": float(med),
                                        **{k: cls(yy, r[sel].values.astype(float)) for k, r in rules.items()}}
    a4["exposure_strata"] = strata
    pe.to_csv(OUT / "revision_patient_acquisition.csv", index=False)
    res["A4"] = a4

    # ---------------- A5
    f = OUT / "a5_settings_studies.csv"
    if f.exists():
        s = pd.read_csv(f)
        s = s.merge(d[["case", "is_chest"]], on="case")
        steps = [("Dataset paper: 3-mm model, axial 6/6 mm, mean, no window", "fast", "ax6", 0, "mean"),
                 ("+ median", "fast", "ax6", 0, "median"),
                 ("+ 3-D erosion 5/3 mm", "fast", "3d53", 0, "median"),
                 ("+ HU window -100 to 150", "fast", "3d53", 1, "median"),
                 ("+ 1.5-mm model (this pipeline)", "normal", "3d53", 1, "median")]
        a5 = []
        for nm, src, er, w, st in steps:
            L = s[f"{src}_{er}_w{w}_liver_{st}"]; S = s[f"{src}_{er}_w{w}_spleen_{st}"]
            ls = (L - S).values
            pos = ls < 0
            ys = s.label.values.astype(int)
            st_agree = float((pos == ys).mean())
            ch = s.is_chest.values == 1
            pt_any = s.assign(pos=pos).groupby("case").agg(pos=("pos", "max"), label=("label", "first"))
            s2 = s.assign(ls=ls).groupby("case").agg(ls=("ls", "mean"), label=("label", "first"))
            yp = pt_any.label.values.astype(int); pp = pt_any.pos.values.astype(int)
            po = (pp == yp).mean(); pe_ = yp.mean() * pp.mean() + (1 - yp.mean()) * (1 - pp.mean())
            a5.append(dict(step=nm, study_agree=st_agree, study_agree_n=int((pos == ys).sum()), n_studies=int(len(ys)),
                           study_agree_chest=float((pos == ys)[s.desc.str.lower().values == "chest"].mean()),
                           study_agree_abdomen=float((pos == ys)[s.desc.str.lower().values == "abdomen"].mean()),
                           study_auc=float(roc_auc_score(ys, -np.nan_to_num(ls))),
                           patient_agree_any=float(po), patient_agree_any_n=int((pp == yp).sum()),
                           patient_kappa_any=float((po - pe_) / (1 - pe_)),
                           patient_agree_meanfeat=float(((s2.ls.values < 0) == s2.label.values).mean()),
                           patient_auc_meanfeat=float(roc_auc_score(s2.label.values, -s2.ls.values))))
        res["A5"] = a5
        pd.DataFrame(a5).to_csv(OUT / "revision_a5_steps.csv", index=False)

    (OUT / "revision_stats.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "A6"}, indent=1, default=float)[:6000])
    print({k: (round(v["brier"], 4), round(v["cal_intercept"], 3), round(v["cal_slope"], 3))
           for k, v in res["A6"].items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
