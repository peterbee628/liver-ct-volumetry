#!/usr/bin/env python3
"""用 UNIFESP Chest CT Fatty Liver 資料集（Kaggle）訓練並校正脂肪肝判讀。

資料：226 位有公開標籤的病人（非顯影胸部或腹部 CT），標籤為「肝臟 CT 值 < 脾臟」
（放射科住院醫師以 ROI 判定，二元）。

流程：
  segment   TotalSegmentator（fast，3 mm）分割肝、脾、主動脈
  features  以本程式的 organ_stats 抽取肝脾 CT 值特徵（每次檢查一列）
  train     以病人為單位重複分層 5-fold 交叉驗證，比較：
              - 現行規則（L−S < −10、L/S < 1.0、L < 40、PDFF ≥ 5%）
              - 單一門檻 L−S < t（由訓練折找最佳 t）
              - 邏輯迴歸、XGBoost（多特徵）
            回報 AUC、正確率、敏感度、特異度、log loss，並依胸部／腹部分組。

用法：
  python train_unifesp.py segment features train
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from liver_ct_analysis import Thresholds, organ_stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "unifesp"
# LIVER_SEG_MODE=normal → TotalSegmentator normal（1.5 mm）模式，另存於 work_normal / results_normal
SEG_MODE = os.environ.get("LIVER_SEG_MODE", "fast")
_SUFFIX = "" if SEG_MODE == "fast" else f"_{SEG_MODE}"
WORK = ROOT / "training" / f"work{_SUFFIX}"
OUT = ROOT / "training" / f"results{_SUFFIX}"
T = Thresholds()


# ------------------------------------------------------------------ 分割
def _seg_one(name: str) -> str:
    nthr = int(os.environ.get("LIVER_THREADS", "2"))
    os.environ.setdefault("OMP_NUM_THREADS", str(nthr))
    import torch
    torch.set_num_threads(nthr)
    from totalsegmentator.python_api import totalsegmentator

    out = WORK / name
    if (out / "done.txt").exists():
        return f"{name} cached"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        totalsegmentator(str(DATA / "nifti" / f"{name}.nii.gz"), str(out),
                         roi_subset=["liver", "spleen", "aorta"], fast=(SEG_MODE == "fast"), quiet=True,
                         nr_thr_saving=1, nr_thr_resamp=1)
    except Exception as e:  # noqa: BLE001
        (out / "error.txt").write_text(repr(e))
        return f"{name} ERROR {e!r}"
    (out / "done.txt").write_text(f"{time.time() - t0:.1f}")
    return f"{name} {time.time() - t0:.0f} s"


def stage_segment(workers: int) -> None:
    names = sorted(p.name[:-7] for p in (DATA / "nifti").glob("*.nii.gz"))
    with ProcessPoolExecutor(workers) as ex:
        for i, msg in enumerate(ex.map(_seg_one, names), 1):
            print(f"[segment {i}/{len(names)}] {msg}", flush=True)


# ------------------------------------------------------------------ 特徵
def load_meta() -> dict[str, dict]:
    meta = {}
    for r in csv.reader(open(DATA / "series_meta.csv")):
        name, case, study, series, n, desc, sxy, sz = r
        meta[name] = dict(case=int(case), desc=desc.strip(), n_slices=int(n), slice_mm=float(sz))
    return meta


def load_labels() -> dict[int, int]:
    rows = list(csv.reader(open(DATA / "train.csv")))[1:]
    return {int(r[0]): int(float(r[2])) for r in rows}


def _feat_one(name: str) -> dict | None:
    d = WORK / name
    if not (d / "done.txt").exists():
        return None
    img = nib.load(str(DATA / "nifti" / f"{name}.nii.gz"))
    ct = np.asarray(img.dataobj, dtype=np.float32)
    sp = tuple(float(x) for x in img.header.get_zooms()[:3])
    row = {"name": name}
    for organ in ("liver", "spleen", "aorta"):
        m = np.asarray(nib.load(str(d / f"{organ}.nii.gz")).dataobj) > 0
        row[f"{organ}_voxels"] = int(m.sum())
        if organ == "aorta":
            core = m
            row["aorta_hu"] = float(np.median(ct[core])) if m.sum() > 50 else np.nan
            continue
        if m.sum() < 200:
            for k in ("volume_ml", "hu_mean", "hu_median", "hu_std", "hu_p25", "hu_p75"):
                row[f"{organ}_{k}"] = np.nan
            row[f"{organ}_truncated"] = 1
            continue
        # 與主程式 analyze() 一致：肝臟侵蝕 5 mm、脾臟 3 mm
        s = organ_stats(ct, m, sp, 5.0 if organ == "liver" else 3.0, (-100.0, 150.0))
        for k in ("volume_ml", "hu_mean", "hu_median", "hu_std", "hu_p25", "hu_p75"):
            v = getattr(s, k)
            row[f"{organ}_{k}"] = np.nan if v is None else v
        zs = np.where(m.any(axis=(0, 1)))[0]
        row[f"{organ}_truncated"] = int(zs.min() == 0 or zs.max() == m.shape[2] - 1)
    return row


def stage_features(workers: int) -> None:
    meta, labels = load_meta(), load_labels()
    names = sorted(meta)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_feat_one, names) if r]
    for r in rows:
        m = meta[r["name"]]
        r.update(case=m["case"], desc=m["desc"], slice_mm=m["slice_mm"], label=labels.get(m["case"]))
        L, S = r["liver_hu_median"], r["spleen_hu_median"]
        r["ls_diff"] = L - S
        r["ls_ratio"] = L / S if S and S > 0 else np.nan
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[features] {len(rows)} 次檢查 → {OUT / 'features.csv'}")


# ------------------------------------------------------------------ 訓練
FEATS = ["liver_hu_median", "liver_hu_mean", "liver_hu_p25", "liver_hu_p75", "liver_hu_std",
         "spleen_hu_median", "spleen_hu_mean", "ls_diff", "ls_ratio"]
# 修訂版：移除 liver_truncated（胸部 78%／腹部 2%，等同檢查類型的代理變數）；
# 交叉驗證 AUC 不變（ΔAUC 0.000），見 revision_analyses.py
AGG_EXTRA = ["liver_truncated"]
# 刻意不放「胸部／腹部」：兩者陽性率不同（56% vs 74%），放入會讓模型學到掃描部位而非肝臟本身


def patient_table():
    import pandas as pd

    df = pd.read_csv(OUT / "features.csv")
    df = df[df.label.notna()].copy()
    # 檢查類型依資料集慣例：病人只要有任何一個序列的 StudyDescription 為 Chest 即歸為胸部組
    # （114 胸部／112 腹部；cases 59、267 同一檢查含胸、腹兩序列，分析的是較厚的腹部序列）
    hdr = DATA / "series_headers.csv"
    if hdr.exists():
        h = pd.read_csv(hdr)
        chest_cases = set(h.loc[h.StudyDescription.str.lower() == "chest", "case"])
        df["is_chest"] = df.case.isin(chest_cases).astype(int)
    else:
        df["is_chest"] = (df.desc.str.lower() == "chest").astype(int)
    n0 = df.case.nunique()
    # 有多次檢查的病人：取各特徵平均（標籤為病人層級）
    agg = df.groupby("case").agg({**{c: "mean" for c in FEATS + AGG_EXTRA}, "label": "first", "desc": "first",
                                  "aorta_hu": "median", "liver_volume_ml": "max", "is_chest": "max"}).reset_index()
    return agg, n0


def metrics(y, p, thr=0.5):
    from sklearn.metrics import log_loss, roc_auc_score

    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    out = dict(n=int(len(y)), acc=(tp + tn) / len(y), sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1))
    if len(set(y)) == 2 and len(set(np.round(p, 6))) > 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["logloss"] = float(log_loss(y, np.clip(p, 1e-3, 1 - 1e-3)))
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def best_threshold(x, y):
    """在訓練資料上找使 Youden index 最大的 L−S 門檻（x 越小越可能為脂肪肝）。"""
    cand = np.unique(np.round(x, 1))
    best, bt = -1, 0.0
    for t in cand:
        pred = x < t
        sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best:
            best, bt = sens + spec - 1, t
    return float(bt)


def stage_train(repeats: int, seed: int) -> None:
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    df, n_all = patient_table()
    contrast = df.aorta_hu > 100  # 標示可能誤含顯影劑的檢查
    print(f"[train] 病人 {len(df)}（陽性 {int(df.label.sum())}），主動脈 >100 HU（疑似顯影）{int(contrast.sum())} 人")
    y = df.label.values.astype(int)
    X = df[FEATS].values

    # --- 現行規則（不需訓練）
    rules = {
        "rule_LminusS_lt_0（=標註定義）": (df.ls_diff < 0).astype(float).values,
        "rule_LminusS_lt_-10（現行）": (df.ls_diff < T.ls_diff_steatosis).astype(float).values,
        "rule_LS_ratio_lt_1.0（現行）": (df.ls_ratio < T.ls_ratio_steatosis).astype(float).values,
        "rule_L_lt_40HU（現行）": (df.liver_hu_median < T.liver_hu_moderate_severe).astype(float).values,
        "rule_PDFF_ge_5（現行）": ((T.pdff_slope * df.liver_hu_median + T.pdff_intercept) >= T.pdff_s1).astype(float).values,
    }
    res = {"n_patients": int(len(df)), "n_positive": int(y.sum()), "rules": {}, "cv": {}, "subgroup": {}}
    for k, p in rules.items():
        ok = ~np.isnan(df.ls_diff.values) | ("L_lt" in k) | ("PDFF" in k)
        res["rules"][k] = metrics(y[ok], np.nan_to_num(p[ok]))

    # --- 交叉驗證
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    oof = {m: np.zeros((repeats, len(y))) for m in ("thr_LminusS", "logreg", "xgb")}
    thr_list = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        r = i // 5
        ls = np.nan_to_num(df.ls_diff.values, nan=0.0)
        t = best_threshold(ls[tr], y[tr]); thr_list.append(t)
        oof["thr_LminusS"][r, te] = (ls[te] < t).astype(float)
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=1.0, max_iter=2000))
        lr.fit(X[tr], y[tr]); oof["logreg"][r, te] = lr.predict_proba(X[te])[:, 1]
        xg = XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=3, eval_metric="logloss",
                           random_state=seed, n_jobs=2)
        xg.fit(X[tr], y[tr]); oof["xgb"][r, te] = xg.predict_proba(X[te])[:, 1]
    chest = df.is_chest.values > 0.5
    for m, P in oof.items():
        per = [metrics(y, P[r]) for r in range(repeats)]
        keys = per[0].keys()
        res["cv"][m] = {k: round(float(np.mean([p[k] for p in per])), 3) for k in keys if k != "n"}
        res["cv"][m]["sd_auc"] = round(float(np.std([p.get("auc", np.nan) for p in per])), 3) if "auc" in keys else None
        pm = P.mean(axis=0)
        res["subgroup"][m] = {"chest": metrics(y[chest], pm[chest]), "abdomen": metrics(y[~chest], pm[~chest])}
    res["cv"]["thr_LminusS"]["threshold_mean"] = round(float(np.mean(thr_list)), 2)
    res["cv"]["thr_LminusS"]["threshold_range"] = [float(np.min(thr_list)), float(np.max(thr_list))]
    for k, p in rules.items():
        res["subgroup"][k] = {"chest": metrics(y[chest], np.nan_to_num(p[chest])),
                              "abdomen": metrics(y[~chest], np.nan_to_num(p[~chest]))}

    # --- 以全部資料擬合最終模型，存檔
    final_t = best_threshold(np.nan_to_num(df.ls_diff.values), y)
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X, y)
    coefs = dict(zip(FEATS, np.round(lr[-1].coef_[0], 3).tolist()))
    res["final"] = {"LminusS_threshold": final_t, "logreg_coef_standardized": coefs}
    imp, sc, clf = lr[0], lr[1], lr[2]
    export = {
        "name": "UNIFESP steatosis logistic regression",
        "label_definition": "liver attenuation < spleen attenuation (radiology resident ROI), non-contrast CT",
        "features": FEATS,
        "impute_median": imp.statistics_.round(4).tolist(),
        "scale_mean": sc.mean_.round(4).tolist(),
        "scale_std": sc.scale_.round(4).tolist(),
        "coef": clf.coef_[0].round(5).tolist(),
        "intercept": round(float(clf.intercept_[0]), 5),
        "cv_auc": res["cv"]["logreg"]["auc"],
        "n_train_patients": int(len(y)),
    }
    export["segmentation_mode"] = SEG_MODE
    json.dump(export, open(OUT / "steatosis_logreg_unifesp.json", "w"), indent=2)
    if SEG_MODE == "fast":  # 預設部署 fast 版；normal 版需比較後手動決定
        (ROOT / "models").mkdir(exist_ok=True)
        json.dump(export, open(ROOT / "models" / "steatosis_logreg_unifesp.json", "w"), indent=2)
    xg = XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       min_child_weight=3, eval_metric="logloss", random_state=seed, n_jobs=2)
    xg.fit(X, y); xg.save_model(str(OUT / "xgb_unifesp.json"))
    np.save(OUT / "oof_mean.npy", np.stack([oof[m].mean(axis=0) for m in oof]))
    df.to_csv(OUT / "patient_features.csv", index=False)
    json.dump(res, open(OUT / "train_summary.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    plot(df, y, oof, final_t)


def plot(df, y, oof, final_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for lab, c in ((0, "#4C78A8"), (1, "#E45756")):
        sel = y == lab
        ax[0].scatter(df.spleen_hu_median[sel], df.liver_hu_median[sel], s=14, c=c, alpha=.75,
                      label="steatosis" if lab else "no steatosis")
    lim = [0, 80]
    ax[0].plot(lim, lim, "k--", lw=1, label="L = S")
    ax[0].plot(lim, [v - 10 for v in lim], ":", c="gray", lw=1, label="L − S = −10")
    ax[0].axhline(40, c="gray", lw=.8, ls="-.", label="L = 40 HU")
    ax[0].set(xlabel="Spleen HU (median)", ylabel="Liver HU (median)", title="UNIFESP: liver vs spleen", xlim=lim, ylim=[-10, 80])
    ax[0].legend(fontsize=8)
    bins = np.arange(-60, 31, 3)
    ax[1].hist(df.ls_diff[y == 0], bins, alpha=.6, color="#4C78A8", label="no steatosis")
    ax[1].hist(df.ls_diff[y == 1], bins, alpha=.6, color="#E45756", label="steatosis")
    ax[1].axvline(-10, c="gray", ls=":", label="current −10")
    ax[1].axvline(final_t, c="k", ls="--", label=f"fitted {final_t:+.1f}")
    ax[1].set(xlabel="Liver − spleen (HU)", ylabel="Patients", title="L − S distribution")
    ax[1].legend(fontsize=8)
    names = {"logreg": "Logistic regression", "xgb": "XGBoost"}
    for m, c in (("logreg", "#54A24B"), ("xgb", "#B279A2")):
        p = oof[m].mean(axis=0)
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        ax[2].plot(fpr, tpr, c=c, label=f"{names[m]} (AUC {roc_auc_score(y, p):.3f})")
    ls = np.nan_to_num(df.ls_diff.values)
    fpr, tpr, _ = roc_curve(y, -ls)
    from sklearn.metrics import roc_auc_score
    ax[2].plot(fpr, tpr, c="#F58518", label=f"L − S alone (AUC {roc_auc_score(y, -ls):.3f})")
    ax[2].plot([0, 1], [0, 1], "k:", lw=.8)
    ax[2].set(xlabel="1 − specificity", ylabel="Sensitivity", title="ROC (cross-validated)")
    ax[2].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT / "unifesp_training.png", dpi=150)
    print(f"[plot] {OUT / 'unifesp_training.png'}")


def stage_predict() -> None:
    """以匯出的邏輯迴歸（與主程式同一份參數）預測 38 位測試病人，產生 Kaggle 提交檔。"""
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from liver_ct_analysis import load_steatosis_model, steatosis_probability

    model = load_steatosis_model()
    df = pd.read_csv(OUT / "features.csv")
    sub = pd.read_csv(DATA / "sample_submission.csv")
    test = df[df.case.isin(sub.Id)]
    agg = test.groupby("case")[FEATS].mean()
    preds = {c: steatosis_probability(model, {k: (None if pd.isna(v) else float(v)) for k, v in row.items()})
             for c, row in agg.iterrows()}
    missing = [i for i in sub.Id if i not in preds]
    if missing:
        print(f"[predict] 缺少 {missing}，以訓練集陽性率 0.65 代替")
    sub["Predicted"] = [round(float(np.clip(preds.get(i, 0.65), 0.02, 0.98)), 4) for i in sub.Id]
    sub.to_csv(OUT / "submission_unifesp.csv", index=False)
    print(f"[predict] {len(sub)} 位病人 → {OUT / 'submission_unifesp.csv'}；預測陽性（≥0.5）{int((sub.Predicted >= .5).sum())} 人")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["segment", "features", "train", "predict"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for s in a.stages:
        if s == "segment":
            stage_segment(a.workers)
        elif s == "features":
            stage_features(a.workers)
        elif s == "train":
            stage_train(a.repeats, a.seed)
        elif s == "predict":
            stage_predict()


if __name__ == "__main__":
    main()
