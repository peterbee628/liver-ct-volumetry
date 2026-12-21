#!/usr/bin/env python3
"""Reproduce all manuscript figures (PNG 300 dpi + SVG), tables (CSV + Markdown) and statistics (JSON).

Inputs (produced by the pipeline in this repository):
  validation/results/{volume_validation,simulation_results,reseg_results}.csv   (MSD Task03 / LiTS)
  training/results_normal/{patient_features.csv, oof_mean.npy, train_summary.json}  (UNIFESP, normal mode)
  training/results/patient_features.csv                                         (UNIFESP, fast mode)
  data/unifesp/{series_meta.csv, train.csv}

Usage:  python manuscript/code/make_figures_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "manuscript"
FIG = MS / "figures"; TAB = MS / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2026)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
C = {"blue": "#3B6EA8", "red": "#D1495B", "green": "#4F9D69", "orange": "#E39B2D",
     "purple": "#8E6BB0", "grey": "#7F7F7F"}
STATS: dict = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def boot_auc(y, p, n=2000):
    rng = np.random.default_rng(2026)  # fixed per call: identical data give identical CIs
    idx = np.arange(len(y)); out = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if len(set(y[b])) == 2:
            out.append(roc_auc_score(y[b], p[b]))
    return np.percentile(out, [2.5, 97.5])


def fmt_ci(v, lo, hi, pct=True, d=1):
    if pct:
        return f"{100*v:.{d}f} ({100*lo:.{d}f}–{100*hi:.{d}f})"
    return f"{v:.3f} ({lo:.3f}–{hi:.3f})"


def md_table(df: pd.DataFrame, path: Path, title: str):
    lines = [f"**{title}**", "", "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(x) for x in r.values) + " |")
    path.write_text("\n".join(lines) + "\n")
    df.to_csv(path.with_suffix(".csv"), index=False)


# ============================================================== Figure 1: pipeline
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 50)

    def box(x, y, w, h, text, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=col, ec="#333333", lw=0.8, alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))

    box(1, 34, 15, 11, "Chest or\nabdominal CT\n(NIfTI / DICOM)", "#E8EEF6")
    box(21, 34, 17, 11, "Contrast-phase\nclassification\n(native / arterial / PV)", "#E8EEF6")
    box(43, 34, 17, 11, "Liver + spleen\nsegmentation\n(TotalSegmentator)", "#E8EEF6")
    box(65, 34, 16, 11, "Vessel / tumour\nexclusion\n(liver_vessels)", "#E8EEF6")
    box(84, 34, 15, 11, "5-mm erosion,\nHU window\n−100…150", "#E8EEF6")
    for x0, x1 in ((16.8, 20.2), (38.8, 42.2), (60.8, 64.2), (81.8, 83.2)):
        arrow(x0, 39.5, x1, 39.5)
    box(3, 13, 22, 13, "Liver volume (mL)\nvs. standard liver\nvolume (Urata/Vauthey)", "#EAF4EC")
    box(29, 13, 22, 13, "Liver HU, spleen HU,\nL − S, L/S\n(non-contrast only)", "#EAF4EC")
    box(55, 13, 20, 13, "HU → PDFF\n(−0.58·HU + 38.2)\nS0–S3 grade", "#FBEFE0")
    box(78, 13, 21, 13, "Learned steatosis\nprobability\n(logistic regression,\nUNIFESP)", "#FBEFE0")
    arrow(91, 33.3, 91, 27); arrow(91, 33.3, 65, 27); arrow(91, 33.3, 40, 27); arrow(52, 33.3, 14, 27)
    nvol = len(load_volume())
    ax.text(50, 4.5, f"Validation: (i) liver volume vs. expert masks (MSD Task03, n = {nvol});  "
                     "(ii) simulated steatosis on real CT (20 × 11 PDFF levels × 4 scenarios);\n"
                     "(iii) agreement with liver–spleen labels on UNIFESP non-contrast CT (226 patients, repeated 5-fold CV)",
            ha="center", va="center", fontsize=7.2, style="italic")
    save(fig, "Figure1_pipeline")


# ============================================================== Figure 2: volume
def vol_stats(v):
    diff = v.ts_ml - v.gt_ml; bias, sd = diff.mean(), diff.std(ddof=1)
    r = np.corrcoef(v.gt_ml, v.ts_ml)[0, 1]
    ccc = 2 * np.cov(v.gt_ml, v.ts_ml)[0, 1] / (v.gt_ml.var() + v.ts_ml.var() + (v.gt_ml.mean() - v.ts_ml.mean()) ** 2)
    return dict(n=len(v), dice_mean=v.dice.mean(), dice_sd=v.dice.std(), dice_min=v.dice.min(), dice_median=v.dice.median(),
                dice_max=v.dice.max(), bias_ml=bias, loa=[bias - 1.96 * sd, bias + 1.96 * sd],
                abs_pct_mean=v.err_pct.abs().mean(), abs_pct_median=v.err_pct.abs().median(), abs_pct_max=v.err_pct.abs().max(),
                pearson_r=r, ccc=ccc, gt_ml_mean=v.gt_ml.mean(), gt_ml_sd=v.gt_ml.std(),
                within5pct=int((v.err_pct.abs() <= 5).sum()), within10pct=int((v.err_pct.abs() <= 10).sum()))


def load_volume():
    f = ROOT / "validation/results/volume_validation_all.csv"
    v = pd.read_csv(f) if f.exists() else pd.read_csv(ROOT / "validation/results/volume_validation.csv")
    return v


VOL_STRATA = [("All cases", lambda v: np.ones(len(v), bool)),
              ("Tumour < 50 mL", lambda v: v.tumor_ml < 50), ("Tumour ≥ 50 mL", lambda v: v.tumor_ml >= 50),
              ("Slice ≤ 1.5 mm", lambda v: v.slice_mm <= 1.5), ("Slice > 1.5 mm", lambda v: v.slice_mm > 1.5)]


def fig2():
    v = load_volume()
    STATS["volume"] = vol_stats(v)
    STATS["volume_strata"] = {nm: vol_stats(v[f(v)]) for nm, f in VOL_STRATA[1:]}
    old = pd.read_csv(ROOT / "validation/results/volume_validation.csv")
    STATS["volume_first20"] = vol_stats(old)
    st = STATS["volume"]; bias = st["bias_ml"]; lo, hi = st["loa"]
    mean = (v.gt_ml + v.ts_ml) / 2; diff = v.ts_ml - v.gt_ml
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    big = v.tumor_ml >= 50
    ax[0].scatter(v.gt_ml[~big], v.ts_ml[~big], s=10, c=C["blue"], alpha=0.8, label="tumour < 50 mL")
    ax[0].scatter(v.gt_ml[big], v.ts_ml[big], s=14, c=C["red"], marker="D", alpha=0.8, label="tumour ≥ 50 mL")
    lim = [min(v.gt_ml.min(), v.ts_ml.min()) * 0.9, max(v.gt_ml.max(), v.ts_ml.max()) * 1.05]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Expert liver volume (mL)", ylabel="Automated volume (mL)")
    ax[0].text(0.04, 0.88, f"n = {len(v)}\nr = {st['pearson_r']:.3f}\nCCC = {st['ccc']:.3f}", transform=ax[0].transAxes, fontsize=7)
    ax[0].legend(fontsize=6, frameon=False, loc="lower right"); panel(ax[0], "a")
    ax[1].scatter(mean, diff, s=10, c=np.where(big, C["red"], C["blue"]), alpha=0.8)
    for yv, ls in ((bias, "-"), (lo, "--"), (hi, "--")):
        ax[1].axhline(yv, c="k", ls=ls, lw=0.8)
    xr = mean.max()
    for yv, lab in ((bias, f"bias {bias:+.0f}"), (hi, f"+1.96 SD {hi:+.0f}"), (lo, f"−1.96 SD {lo:+.0f}")):
        ax[1].text(xr, yv + 8, lab, ha="right", fontsize=6.5)
    ax[1].set(xlabel="Mean of methods (mL)", ylabel="Automated − expert (mL)"); panel(ax[1], "b")
    groups = [(nm, v.dice[f(v)].values) for nm, f in VOL_STRATA]
    ax[2].boxplot([g for _, g in groups], vert=False, widths=0.55, showfliers=False,
                  medianprops=dict(color="k"), boxprops=dict(color="#555555"))
    for i, (nm, g) in enumerate(groups, 1):
        ax[2].scatter(g, i + RNG.uniform(-0.18, 0.18, len(g)), s=4, alpha=0.6,
                      c=C["red"] if "≥ 50" in nm else C["blue"])
    ax[2].set_yticks(range(1, len(groups) + 1), [f"{nm}\n(n = {len(g)})" for nm, g in groups], fontsize=6)
    ax[2].invert_yaxis()
    ax[2].set(xlabel="Dice similarity coefficient", xlim=(max(0.85, v.dice.min() - 0.01), 1.0)); panel(ax[2], "c")
    plt.tight_layout(); save(fig, "Figure2_volume_validation")


# ============================================================== Figure 3: simulation
SCEN = [("oracle", "Oracle: expert mask, reference exclusion", C["grey"]),
        ("masked", "Automated mask + reference exclusion", C["blue"]),
        ("realistic", "Automated mask, no exclusion", C["red"]),
        ("auto_excl", "Fully automated incl. pipeline exclusion", C["green"])]


def load_sim():
    s = pd.read_csv(ROOT / "validation/results/simulation_results.csv")
    f = ROOT / "validation/results/sim_auto_results.csv"
    a = pd.read_csv(f) if f.exists() else None
    if a is not None:
        a = a.rename(columns={"true_tumor_ml": "tumor_ml"})
        s = pd.concat([s, a[["case", "scenario", "true_pdff", "true_hu", "true_grade", "meas_hu", "est_pdff",
                             "est_grade", "ls_diff", "tumor_ml"]]], ignore_index=True)
    return s, a


def fig3():
    s, a = load_sim()
    s["err"] = s.est_pdff - s.true_pdff
    grades = ["S0", "S1", "S2", "S3"]; STATS["simulation"] = {}
    for sc, g in s.groupby("scenario"):
        sd = g.err.std(ddof=1); acc = (g.true_grade == g.est_grade).mean()
        anyt = g.true_grade != "S0"; anye = g.est_grade != "S0"
        k_acc = int((g.true_grade == g.est_grade).sum())
        STATS["simulation"][sc] = dict(
            n=len(g), n_cases=g.case.nunique(), mae=g.err.abs().mean(), bias=g.err.mean(), loa=[g.err.mean() - 1.96 * sd, g.err.mean() + 1.96 * sd],
            grade_acc=acc, grade_acc_ci=wilson(k_acc, len(g)),
            within1=(abs(g.true_grade.map(grades.index) - g.est_grade.map(grades.index)) <= 1).mean(),
            sens=(anye & anyt).sum() / anyt.sum(), spec=(~anye & ~anyt).sum() / (~anyt).sum(),
            mae_tumor_lt50=g[g.tumor_ml < 50].err.abs().mean(), mae_tumor_ge50=g[g.tumor_ml >= 50].err.abs().mean(),
            kappa_w=weighted_kappa(g.true_grade.map(grades.index).values, g.est_grade.map(grades.index).values))
    if a is not None:
        # paired comparison restricted to the case x level pairs already processed
        key = a[["case", "true_pdff"]].drop_duplicates()
        sub = s.merge(key, on=["case", "true_pdff"])
        STATS["simulation_paired_subset"] = {sc: float(g.err.abs().mean()) for sc, g in sub.groupby("scenario")}
        ex = a[a.scenario == "auto_excl"]
        STATS["auto_exclusion"] = dict(
            n=len(ex), vessel_ml_median_iqr=np.percentile(ex.auto_vessel_ml, [50, 25, 75]).tolist(),
            tumor_ml_median_iqr=np.percentile(ex.auto_tumor_ml, [50, 25, 75]).tolist(),
            true_vessel_ml_median=float(ex.true_vessel_ml.median()),
            dice_vessel_median=float(ex.dice_vessel.median()), dice_tumor_median=float(ex.dice_tumor.dropna().median()),
            tumor_detected_big=float((ex[ex.tumor_ml >= 50].auto_tumor_ml > 0.5 * ex[ex.tumor_ml >= 50].tumor_ml).mean())
            if (ex.tumor_ml >= 50).any() else None,
            seg_seconds_median=float(a.seg_seconds[a.seg_seconds > 1].median()) if (a.seg_seconds > 1).any() else None)
        # A2: Dice versus simulated PDFF (all re-segmented images), slope with case-bootstrap CI
        dd = ex[["case", "true_pdff", "dice_liver"]]
        slope = np.polyfit(dd.true_pdff, dd.dice_liver, 1)[0]
        cases = dd.case.unique(); bs = []
        rng = np.random.default_rng(1)
        for _ in range(2000):
            pick = rng.choice(cases, len(cases))
            b = pd.concat([dd[dd.case == c] for c in pick])
            if b.true_pdff.nunique() > 1:
                bs.append(np.polyfit(b.true_pdff, b.dice_liver, 1)[0])
        STATS["reseg_trend"] = dict(n_images=len(dd), n_cases=int(dd.case.nunique()),
                                    slope_per_10pp=float(10 * slope), ci_per_10pp=(10 * np.percentile(bs, [2.5, 97.5])).tolist(),
                                    dice_by_level={int(k): float(g.dice_liver.mean()) for k, g in dd.groupby("true_pdff")},
                                    dice_min=float(dd.dice_liver.min()))
    rs = pd.read_csv(ROOT / "validation/results/reseg_results.csv")
    STATS["reseg"] = {int(k): dict(dice=g.dice.mean(), dice_min=g.dice.min(), mae=(g.est_pdff - g.true_pdff).abs().mean(),
                                   grade_acc=(g.est_grade == g.true_grade).mean(), n=len(g))
                      for k, g in rs.groupby("true_pdff")}

    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.2))
    present = [x for x in SCEN if x[0] in set(s.scenario)]
    offs = np.linspace(-0.6, 0.6, len(present))
    for (sc, lab, col), o in zip(present, offs):
        g = s[s.scenario == sc].groupby("true_pdff").est_pdff
        ax[0, 0].errorbar(g.mean().index + o, g.mean(), yerr=g.std(), fmt="o", ms=3, capsize=1.5,
                          lw=0.8, c=col, label=lab)
    ax[0, 0].plot([0, 34], [0, 34], "k--", lw=0.7)
    for t in (5, 17.4, 22.1):
        ax[0, 0].axhline(t, c="#BBBBBB", lw=0.6, zorder=0); ax[0, 0].axvline(t, c="#BBBBBB", lw=0.6, zorder=0)
    ax[0, 0].set(xlabel="Simulated PDFF (%)", ylabel="Estimated PDFF (%), mean ± SD")
    ax[0, 0].legend(frameon=False, fontsize=5.8, loc="upper left"); panel(ax[0, 0], "a")

    g = s[s.scenario == "realistic"]
    cm = pd.crosstab(g.true_grade, g.est_grade).reindex(index=grades, columns=grades, fill_value=0)
    ax[0, 1].imshow(cm.values, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax[0, 1].text(j, i, cm.values[i, j], ha="center", va="center",
                          color="white" if cm.values[i, j] > 40 else "black", fontsize=8)
    ax[0, 1].set_xticks(range(4), grades); ax[0, 1].set_yticks(range(4), grades)
    ax[0, 1].set(xlabel="Estimated grade", ylabel="Simulated grade", title="Automated mask, no exclusion")
    ax[0, 1].spines[:].set_visible(True); panel(ax[0, 1], "b")

    w = 0.8 / len(present)
    for i, (sc, lab, col) in enumerate(present):
        gg = s[s.scenario == sc]
        vals = [gg[gg.tumor_ml < 50].err.abs().mean(), gg[gg.tumor_ml >= 50].err.abs().mean()]
        ax[1, 0].bar(np.arange(2) + (i - (len(present) - 1) / 2) * w, vals, w, color=col, label=lab)
    n_small = s[s.scenario == "oracle"].query("tumor_ml < 50").case.nunique()
    n_big = s[s.scenario == "oracle"].query("tumor_ml >= 50").case.nunique()
    ax[1, 0].set_xticks(range(2), [f"tumour < 50 mL\n(n = {n_small} CTs)", f"tumour ≥ 50 mL\n(n = {n_big} CTs)"])
    ax[1, 0].set(ylabel="PDFF mean absolute error (pp)"); panel(ax[1, 0], "c")

    if a is not None:
        ex = a[a.scenario == "auto_excl"]
        for c_, gc in ex.groupby("case"):
            ax[1, 1].plot(gc.true_pdff, gc.dice_liver, "-", c="#CCCCCC", lw=0.6, zorder=0)
        m = ex.groupby("true_pdff").dice_liver.mean()
        ax[1, 1].plot(m.index, m.values, "o-", c=C["blue"], ms=3.5, label="mean")
        tr = STATS["reseg_trend"]
        ax[1, 1].text(0.03, 0.06, f"slope {tr['slope_per_10pp']:+.4f} per 10 pp\n(95% CI {tr['ci_per_10pp'][0]:+.4f} to {tr['ci_per_10pp'][1]:+.4f});"
                                  f" {tr['n_cases']} CTs", transform=ax[1, 1].transAxes, fontsize=6.3)
        ax[1, 1].set(xlabel="Simulated PDFF (%)", ylabel="Liver Dice after re-segmentation",
                     ylim=(max(0.8, ex.dice_liver.min() - 0.02), 1.0))
        ax[1, 1].set_title("Re-segmentation of simulated images", fontsize=8.5)
    panel(ax[1, 1], "d")
    plt.tight_layout(); save(fig, "Figure3_steatosis_simulation")


def weighted_kappa(a, b, k=4):
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


# ============================================================== Figure 4 + Tables: UNIFESP
RULES = [("L − S < 0 HU or L/S < 1.0 (labelling criterion) ‡", lambda d: d.ls_diff < 0),
         ("L − S < −10 HU", lambda d: d.ls_diff < -10),
         ("Liver < 40 HU", lambda d: d.liver_hu_median < 40),
         ("HU-derived PDFF ≥ 5%", lambda d: (-0.58 * d.liver_hu_median + 38.2) >= 5)]


def classify_row(name, y, pred, prob=None):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    se, sp = tp / (tp + fn), tn / (tn + fp); acc = (tp + tn) / len(y)
    row = {"Method": name,
           "Sensitivity, % (95% CI)": fmt_ci(se, *wilson(tp, tp + fn)),
           "Specificity, % (95% CI)": fmt_ci(sp, *wilson(tn, tn + fp)),
           "Accuracy, % (95% CI)": fmt_ci(acc, *wilson(tp + tn, len(y))),
           "AUC (95% CI)": "—"}
    if prob is not None:
        lo, hi = boot_auc(y, prob); row["AUC (95% CI)"] = fmt_ci(roc_auc_score(y, prob), lo, hi, pct=False)
    return row, dict(tp=tp, tn=tn, fp=fp, fn=fn, sens=se, spec=sp, acc=acc)


def unifesp():
    d = pd.read_csv(ROOT / "training/results_normal/patient_features.csv")
    oof = np.load(ROOT / "training/results_normal/oof_mean.npy")  # rows: thr_LminusS, logreg, xgb
    summ = json.load(open(ROOT / "training/results_normal/train_summary.json"))
    y = d.label.values.astype(int); chest = d.is_chest.values > 0.5
    meta = pd.read_csv(ROOT / "data/unifesp/series_meta.csv", header=None,
                       names=["name", "case", "study", "series", "n", "desc", "sxy", "sz"])
    lab = set(pd.read_csv(ROOT / "data/unifesp/train.csv").iloc[:, 0])
    meta["train"] = meta.case.isin(lab)
    fe = pd.read_csv(ROOT / "training/results_normal/features.csv")

    # ---- Table 1: dataset characteristics
    def med_iqr(x):
        q = np.nanpercentile(x, [25, 50, 75]); return f"{q[1]:.1f} ({q[0]:.1f} to {q[2]:.1f})"
    acq = pd.read_csv(ROOT / "training/results_normal/revision_patient_acquisition.csv")
    hdr = pd.read_csv(ROOT / "data/unifesp/series_headers.csv")
    ana = meta.merge(hdr, on=["study", "series"], suffixes=("", "_h"))
    rows = []
    for nm, sel in (("All", np.ones(len(d), bool)), ("Chest CT", chest), ("Abdominal CT", ~chest)):
        dd = d[sel]; m = meta[meta.train & meta.case.isin(dd.case)]
        aa = ana[ana.case.isin(dd.case) & ana.case.isin(meta[meta.train].case)]
        rows.append({"Characteristic": nm, "Patients": len(dd), "CT studies": f"{len(m)}",
                     "Steatosis label, n (%)": f"{int(dd.label.sum())} ({100*dd.label.mean():.0f})",
                     "Slice spacing, mm": med_iqr(m.sz),
                     "Tube voltage 120 kVp, studies": f"{int((aa.KVP == 120).sum())}/{len(aa)}",
                     "Tube current–time product, mAs": med_iqr(aa.Exposure),
                     "Liver HU": med_iqr(dd.liver_hu_median),
                     "Spleen HU": med_iqr(dd.spleen_hu_median), "L − S, HU": med_iqr(dd.ls_diff),
                     "Aorta HU": med_iqr(d.aorta_hu[sel]),
                     "Liver truncated, n (%)": f"{int((dd.liver_truncated > 0.5).sum())} ({100*(dd.liver_truncated > 0.5).mean():.0f})"})
    t1 = pd.DataFrame(rows).set_index("Characteristic").T.reset_index().rename(columns={"index": "Characteristic"})
    md_table(t1, TAB / "Table3_unifesp_characteristics.md",
             "Table 3. Characteristics of the UNIFESP training cohort (patient level; values are median (IQR) unless otherwise stated)")
    test = meta[~meta.train]
    STATS["unifesp_cohort"] = dict(patients=len(d), positive=int(y.sum()), chest=int(chest.sum()), abdomen=int((~chest).sum()),
                                   studies=int(meta.train.sum()), test_patients=int(test.case.nunique()),
                                   test_studies=len(test), aorta_max=float(d.aorta_hu.max()),
                                   images_analyzed=int(meta[meta.train].n.sum()))

    # ---- Table 4: classification
    rows, raw = [], {}
    for nm, f in RULES:
        r, k = classify_row(nm, y, f(d).astype(int).values); rows.append(r); raw[nm] = k
    r, k = classify_row("L − S < learned cut-off (CV)", y, (oof[0] >= 0.5).astype(int), -d.ls_diff.fillna(0).values)
    r["AUC (95% CI)"] = r["AUC (95% CI)"] + " †"; rows.append(r); raw["thr"] = k
    for i, nm in ((1, "Logistic regression (CV)"), (2, "Gradient boosting, XGBoost (CV)")):
        r, k = classify_row(nm, y, (oof[i] >= 0.5).astype(int), oof[i]); rows.append(r); raw[nm] = k
    md_table(pd.DataFrame(rows), TAB / "Table4_unifesp_classification.md",
             "Table 4. Agreement of fixed rules and learned models with the liver-lower-than-spleen label in 226 UNIFESP patients")
    STATS["unifesp_class"] = raw
    STATS["unifesp_auc"] = {}
    for i, nm in ((1, "logreg"), (2, "xgb")):
        STATS["unifesp_auc"][nm] = [roc_auc_score(y, oof[i]), *boot_auc(y, oof[i])]
    ls = -d.ls_diff.fillna(0).values
    STATS["unifesp_auc"]["ls_alone"] = [roc_auc_score(y, ls), *boot_auc(y, ls)]
    STATS["unifesp_auc"]["liver_alone"] = [roc_auc_score(y, -d.liver_hu_median.values), *boot_auc(y, -d.liver_hu_median.values)]
    # paired bootstrap: logistic regression vs L−S alone
    diffs = []
    for _ in range(2000):
        b = RNG.choice(len(y), len(y))
        if len(set(y[b])) == 2:
            diffs.append(roc_auc_score(y[b], oof[1][b]) - roc_auc_score(y[b], ls[b]))
    obs = roc_auc_score(y, oof[1]) - roc_auc_score(y, ls)  # observed difference (not the bootstrap mean)
    STATS["unifesp_auc"]["delta_logreg_minus_ls"] = [float(obs), *np.percentile(diffs, [2.5, 97.5])]
    # check that the merged rules really are identical patient by patient
    STATS["ls_ratio_equals_ls_diff_rule"] = bool(((d.ls_ratio < 1.0) == (d.ls_diff < 0)).all())
    STATS["unifesp_cv_summary"] = summ["cv"]; STATS["unifesp_thr"] = summ["cv"]["thr_LminusS"]
    STATS["unifesp_final"] = summ["final"]

    # ---- Table 5: subgroups
    rows = []
    for gname, sel in (("Chest CT", chest), ("Abdominal CT", ~chest)):
        for nm, pred, prob in (("L − S < 0 HU", (d.ls_diff < 0).astype(int).values, -d.ls_diff.fillna(0).values),
                               ("Liver < 40 HU", (d.liver_hu_median < 40).astype(int).values, None),
                               ("Logistic regression (CV)", (oof[1] >= 0.5).astype(int), oof[1])):
            r, k = classify_row(nm, y[sel], pred[sel], None if prob is None else prob[sel])
            r = {"Subgroup": f"{gname} (n = {int(sel.sum())})", **r}; rows.append(r)
            STATS.setdefault("subgroup", {})[f"{gname}|{nm}"] = k | ({"auc": roc_auc_score(y[sel], prob[sel])} if prob is not None else {})
    md_table(pd.DataFrame(rows), TAB / "Table5_unifesp_subgroups.md",
             "Table 5. Agreement with the liver-lower-than-spleen label by examination type (UNIFESP)")
    # discordant abdominal cases
    disc = d[(~chest) & ((d.ls_diff < 0) != (d.label == 1))]
    STATS["abdomen_discordant"] = dict(n=len(disc), pos_label_liver_ge_spleen=int(((disc.label == 1) & (disc.ls_diff >= 0)).sum()),
                                       liver_hu_median=float(disc.liver_hu_median.median()))

    # ---- Figure 4
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for lb, c, nm in ((0, C["blue"], "No steatosis"), (1, C["red"], "Steatosis")):
        sel = y == lb
        ax[0, 0].scatter(d.spleen_hu_median[sel], d.liver_hu_median[sel], s=10, c=c, alpha=0.75, label=nm,
                         marker="o")
    ax[0, 0].plot([20, 75], [20, 75], "k--", lw=0.8, label="L = S")
    ax[0, 0].plot([20, 75], [10, 65], ":", c=C["grey"], lw=0.9, label="L − S = −10 HU")
    ax[0, 0].axhline(40, c=C["grey"], lw=0.7, ls="-.", label="L = 40 HU")
    ax[0, 0].set(xlim=(25, 70), ylim=(-10, 75), xlabel="Spleen attenuation (HU)", ylabel="Liver attenuation (HU)")
    ax[0, 0].legend(frameon=False, fontsize=6.2, loc="lower left"); panel(ax[0, 0], "a")
    bins = np.arange(-60, 32, 3)
    ax[0, 1].hist(d.ls_diff[y == 0], bins, color=C["blue"], alpha=0.65, label="No steatosis")
    ax[0, 1].hist(d.ls_diff[y == 1], bins, color=C["red"], alpha=0.65, label="Steatosis")
    ax[0, 1].axvline(-10, c=C["grey"], ls=":", lw=1, label="conventional −10 HU")
    t = summ["final"]["LminusS_threshold"]
    ax[0, 1].axvline(t, c="k", ls="--", lw=1, label=f"learned {t:+.0f} HU")
    ax[0, 1].set(xlabel="Liver − spleen attenuation (HU)", ylabel="Patients"); ax[0, 1].legend(frameon=False, fontsize=6.5)
    panel(ax[0, 1], "b")
    for prob, c, nm in ((oof[1], C["green"], "Logistic regression"), (oof[2], C["purple"], "XGBoost"),
                        (ls, C["orange"], "L − S alone"), (-d.liver_hu_median.values, C["grey"], "Liver HU alone")):
        fpr, tpr, _ = roc_curve(y, prob)
        ax[1, 0].plot(fpr, tpr, c=c, lw=1.2, label=f"{nm} ({roc_auc_score(y, prob):.3f})")
    for nm, mk in (("L − S < −10 HU", "s"), ("Liver < 40 HU", "^"), ("HU-derived PDFF ≥ 5%", "v"),
                   ("L − S < 0 HU or L/S < 1.0 (labelling criterion) ‡", "o")):
        k = raw[nm]; ax[1, 0].plot(1 - k["spec"], k["sens"], mk, c="k", ms=5, mfc="white")
        ax[1, 0].annotate(nm.split(" (")[0], (1 - k["spec"], k["sens"]), fontsize=6, xytext=(5, -9), textcoords="offset points")
    ax[1, 0].plot([0, 1], [0, 1], ":", c="#999999", lw=0.8)
    ax[1, 0].set(xlabel="1 − specificity", ylabel="Sensitivity"); ax[1, 0].legend(frameon=False, fontsize=6.5, loc="lower right", title="AUC", title_fontsize=7)
    panel(ax[1, 0], "c")
    names = ["L − S < −10 HU", "Liver < 40 HU", "HU-derived PDFF ≥ 5%", "L − S < 0 HU or L/S < 1.0 (labelling criterion) ‡",
             "Logistic regression (CV)"]
    short = ["L−S<−10", "L<40 HU", "PDFF≥5%", "L−S<0", "LogReg"]
    se = [raw[n]["sens"] for n in names]; sp = [raw[n]["spec"] for n in names]
    x = np.arange(len(names))
    ax[1, 1].bar(x - 0.18, se, 0.36, color=C["red"], label="Sensitivity")
    ax[1, 1].bar(x + 0.18, sp, 0.36, color=C["blue"], label="Specificity")
    ax[1, 1].set_xticks(x, short, fontsize=7.5); ax[1, 1].set(ylim=(0, 1.22), ylabel="Proportion")
    ax[1, 1].legend(frameon=False, fontsize=7, ncol=2, loc="upper center"); panel(ax[1, 1], "d")
    plt.tight_layout(); save(fig, "Figure4_unifesp_classification")

    # ---- Supplementary Figure S1: fast vs normal
    a = pd.read_csv(ROOT / "training/results/patient_features.csv").set_index("case")
    b = d.set_index("case")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for i, (col, lab_) in enumerate((("liver_hu_median", "Liver attenuation (HU)"), ("ls_diff", "Liver − spleen (HU)"))):
        m = (a[col] + b[col]) / 2; df_ = (b[col] - a[col]); ok = df_.notna()
        ax[i].scatter(m[ok], df_[ok], s=8, c=C["blue"], alpha=0.7)
        mu, sd_ = df_.mean(), df_.std()
        for yv, ls_ in ((mu, "-"), (mu - 1.96 * sd_, "--"), (mu + 1.96 * sd_, "--")):
            ax[i].axhline(yv, c="k", ls=ls_, lw=0.8)
        ax[i].set(xlabel=f"Mean {lab_}", ylabel="Normal − fast (HU)", title=lab_); panel(ax[i], "ab"[i])
        STATS.setdefault("fast_vs_normal", {})[col] = dict(bias=float(mu), loa=[float(mu - 1.96 * sd_), float(mu + 1.96 * sd_)])
    plt.tight_layout(); save(fig, "FigureS1_fast_vs_normal")
    fast = json.load(open(ROOT / "training/results/train_summary.json"))
    STATS["fast_vs_normal"]["cv_fast"] = fast["cv"]; STATS["fast_vs_normal"]["cv_normal"] = summ["cv"]
    STATS["fast_vs_normal"]["sub_fast"] = fast["subgroup"]["logreg"]; STATS["fast_vs_normal"]["sub_normal"] = summ["subgroup"]["logreg"]


def tables_validation():
    v = load_volume()
    cols = {}
    for nm, f in VOL_STRATA:
        st = vol_stats(v[f(v)]) if f(v).sum() > 1 else None
        if st is None:
            continue
        cols[f"{nm} (n = {st['n']})"] = [
            f"{st['gt_ml_mean']:.0f} ± {st['gt_ml_sd']:.0f}",
            f"{st['dice_mean']:.3f} ± {st['dice_sd']:.3f}",
            f"{st['dice_median']:.3f} ({st['dice_min']:.3f}–{st['dice_max']:.3f})",
            f"{st['bias_ml']:+.0f} ({st['loa'][0]:+.0f} to {st['loa'][1]:+.0f})",
            f"{st['abs_pct_mean']:.1f} ({st['abs_pct_max']:.1f})",
            f"{st['within5pct']}/{st['n']}",
            f"{st['ccc']:.3f}"]
    t = pd.DataFrame({"Metric": ["Expert volume, mL, mean ± SD", "Dice, mean ± SD", "Dice, median (range)",
                                 "Bias, mL (95% LoA)", "Absolute error, %, mean (max)", "Absolute error ≤ 5%, n",
                                 "Lin's CCC"], **cols})
    md_table(t, TAB / "Table1_volume_validation.md",
             f"Table 1. Automated liver volumetry versus expert segmentation (MSD Task03 training set, n = {len(v)})")
    rows = []
    labels = dict((k, l) for k, l, _ in SCEN)
    labels["auto_noexcl"] = "Fully automated, no exclusion (re-segmented)"
    for sc in ("oracle", "masked", "realistic", "auto_noexcl", "auto_excl"):
        if sc not in STATS["simulation"]:
            continue
        s = STATS["simulation"][sc]
        rows.append({"Scenario": labels[sc], "n": s["n"], "MAE, pp": f"{s['mae']:.2f}",
                     "Bias, pp (95% LoA)": f"{s['bias']:+.2f} ({s['loa'][0]:+.1f} to {s['loa'][1]:+.1f})",
                     "Grade accuracy, % (95% CI)": fmt_ci(s["grade_acc"], *s["grade_acc_ci"]),
                     "Weighted κ": f"{s['kappa_w']:.3f}",
                     "Sens / Spec (≥S1), %": f"{100*s['sens']:.1f} / {100*s['spec']:.1f}",
                     "MAE tumour <50 / ≥50 mL, pp": f"{s['mae_tumor_lt50']:.2f} / {s['mae_tumor_ge50']:.2f}"})
    md_table(pd.DataFrame(rows), TAB / "Table2_simulation.md",
             "Table 2. PDFF estimation and grading in simulated steatosis (20 CTs × 11 PDFF levels per scenario)")


# ============================================================== revision analyses (ESM)
def revision():
    R = json.load(open(ROOT / "training/results_normal/revision_stats.json"))
    STATS["revision"] = R
    d = pd.read_csv(ROOT / "training/results_normal/patient_features.csv")
    y = d.label.values.astype(int)
    names = {"full10": "10 features (original, incl. truncation)", "no_truncation9": "9 features, no truncation (deployed)",
             "liver_median": "Liver median attenuation only", "ls_diff": "L − S only"}
    rows = []
    for k, nm in names.items():
        a, c = R["A3"][k], R["A6"][k]
        dl = a.get("delta_vs_full")
        rows.append({"Logistic regression input": nm,
                     "AUC (95% CI)": f"{a['auc']:.3f} ({a['ci'][0]:.3f}–{a['ci'][1]:.3f})",
                     "ΔAUC vs 10 features (95% CI)": "—" if dl is None else f"{dl[0]:+.3f} ({dl[1]:+.3f} to {dl[2]:+.3f})",
                     "Sens / Spec, %": f"{100*a['sens']:.1f} / {100*a['spec']:.1f}",
                     "Brier score": f"{c['brier']:.3f}",
                     "Calibration intercept / slope": f"{c['cal_intercept']:+.2f} / {c['cal_slope']:.2f}"})
    md_table(pd.DataFrame(rows), TAB / "TableS2_ablation_calibration.md",
             "Supplementary Table S2. Feature ablation and calibration of cross-validated logistic regression (UNIFESP, n = 226)")
    if "A5" in R:
        rows = []
        for st in R["A5"]:
            rows.append({"Measurement setting (cumulative)": st["step"],
                         "Study agreement, n/243 (%)": f"{st['study_agree_n']} ({100*st['study_agree']:.1f})",
                         "Chest / abdomen studies, %": f"{100*st['study_agree_chest']:.1f} / {100*st['study_agree_abdomen']:.1f}",
                         "Study AUC of L − S": f"{st['study_auc']:.3f}",
                         "Patient agreement, any study (κ)": f"{st['patient_agree_any_n']}/226 ({100*st['patient_agree_any']:.1f}%; κ {st['patient_kappa_any']:.2f})",
                         "Patient AUC, averaged features": f"{st['patient_auc_meanfeat']:.3f}"})
        md_table(pd.DataFrame(rows), TAB / "TableS3_measurement_settings.md",
                 "Supplementary Table S3. Agreement with the UNIFESP label under the dataset paper's measurement settings and stepwise changes to this pipeline's settings")
    # Supplementary Fig. S2: calibration
    oo = np.load(ROOT / "training/results_normal/revision_oof_sets.npy")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for (k, nm), col in zip(names.items(), (C["grey"], C["green"], C["orange"], C["purple"])):
        cv = R["A6"][k]["curve"]
        ax[0].plot([c["pred"] for c in cv], [c["obs"] for c in cv], "o-", ms=3, lw=1, c=col,
                   label=f"{nm.split(' (')[0]} (Brier {R['A6'][k]['brier']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set(xlabel="Predicted probability (decile mean)", ylabel="Observed proportion label-positive")
    ax[0].legend(frameon=False, fontsize=5.8, loc="upper left"); panel(ax[0], "a")
    p = oo[1]
    ax[1].hist(p[y == 0], np.linspace(0, 1, 21), alpha=0.65, color=C["blue"], label="label negative")
    ax[1].hist(p[y == 1], np.linspace(0, 1, 21), alpha=0.65, color=C["red"], label="label positive")
    ax[1].set(xlabel="Predicted probability, deployed model", ylabel="Patients"); ax[1].legend(frameon=False, fontsize=6.5)
    panel(ax[1], "b")
    plt.tight_layout(); save(fig, "FigureS2_calibration")
    # UNIFESP liver_vessels exclusion on true non-contrast CT
    f = ROOT / "training/results_normal/unifesp_vessels.csv"
    if f.exists():
        u = pd.read_csv(f)
        STATS["unifesp_vessels"] = dict(
            n=len(u), n_chest=int((u.desc.str.lower() == "chest").sum()),
            vessel_ml_median_iqr=np.percentile(u.vessel_ml, [50, 25, 75]).tolist(),
            vessel_frac_median=float((u.vessel_ml / u.liver_ml).median()),
            tumor_ml_median_iqr=np.percentile(u.tumor_ml, [50, 25, 75]).tolist(),
            n_tumor_gt5ml=int((u.tumor_ml > 5).sum()),
            hu_change_median_iqr=np.percentile(u.liver_hu_excl - u.liver_hu_noexcl, [50, 25, 75]).tolist(),
            hu_change_absmax=float((u.liver_hu_excl - u.liver_hu_noexcl).abs().max()),
            label_flips=int(((u.ls_noexcl < 0) != (u.ls_excl < 0)).sum()))


if __name__ == "__main__":
    fig1(); fig2(); fig3(); tables_validation(); unifesp(); revision()

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (tuple, np.ndarray)):
            return [conv(x) for x in o]
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(x) for x in o]
        return o
    (MS / "stats.json").write_text(json.dumps(conv(STATS), indent=2, ensure_ascii=False))
    print("figures:", sorted(p.name for p in FIG.iterdir()))
    print("tables:", sorted(p.name for p in TAB.iterdir()))
