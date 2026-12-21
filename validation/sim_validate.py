#!/usr/bin/env python3
"""
用公開資料庫（MSD Task03 Liver）做「肝體積驗證」與「脂肪肝模擬驗證」。

階段（可分開執行，結果會快取）：
  segment   對每個病例的原始 CT 執行 TotalSegmentator（肝臟、脾臟）
  volume    比較 TotalSegmentator 肝臟遮罩與專家標註：Dice、體積誤差
  simulate  在真實 CT 上模擬不同 PDFF 的「非顯影脂肪肝」，再用主程式量測，
            比較推估 PDFF／分級與模擬真值
  reseg     在部分模擬影像上「重新」執行 TotalSegmentator，檢查脂肪肝是否影響分割

模擬方法（pseudo-native steatosis）
  Task03 是門脈期顯影 CT，沒有脂肪肝真值，因此：
  * 肝實質（專家標註 label 1，去掉血管）：保留原本紋理，把中位數平移到
    目標 HU = (38.2 − PDFF) / 0.58，再加上平滑的區域不均勻（SD 5 HU）、
    額外雜訊（SD 8 HU），PDFF ≥ 10% 時再加一個 +20 HU 的局部脂肪豁免區（fatty sparing）
  * 肝內血管（顯影 CT 上明顯高於實質者）：改成非顯影血液 ≈ 42 HU
  * 腫瘤（label 2）：改成非顯影 ≈ 35 HU
  * 脾臟：平移到非顯影 ≈ 48 HU
  注意：模擬用的 HU↔PDFF 換算式與主程式相同，所以這裡驗證的是
  「分割誤差、血管／腫瘤污染、不均勻與雜訊」對量測的影響，
  不是換算式本身是否正確（那需要真實 MRI-PDFF 配對資料）。

情境
  oracle     專家肝遮罩＋排除真實血管與腫瘤（量測上限）
  realistic  TotalSegmentator 肝／脾遮罩，不給血管與腫瘤遮罩
             （對應真實非顯影 CT：liver_vessels 模型在非顯影 CT 上偵測不到血管）
  masked     realistic ＋ 提供血管與腫瘤遮罩（評估排除血管／腫瘤的效益）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liver_ct_analysis import analyze, bbox_slices, grade_from_pdff, Thresholds  # noqa: E402

T = Thresholds()
PDFF_LEVELS = [0, 3, 6, 10, 14, 17, 19, 21, 24, 28, 33]
GRADES = ["S0", "S1", "S2", "S3"]


def hu_for_pdff(pdff: float) -> float:
    return (pdff - T.pdff_intercept) / T.pdff_slope


def true_grade(pdff: float) -> str:
    return grade_from_pdff(pdff, T)[0]


# ------------------------------------------------------------------ 資料


def list_cases(data_dir: Path, n: int, start: int = 0) -> list[str]:
    imgs = sorted((data_dir / "imagesTr").glob("liver_*.nii.gz"),
                  key=lambda p: int(p.name.split("_")[1].split(".")[0]))
    imgs = [p for p in imgs if not p.name.startswith("._")]
    return [p.name.replace(".nii.gz", "") for p in imgs[start:start + n]]


def load_case(data_dir: Path, case: str):
    img = nib.load(str(data_dir / "imagesTr" / f"{case}.nii.gz"))
    lab = np.asarray(nib.load(str(data_dir / "labelsTr" / f"{case}.nii.gz")).dataobj).astype(np.uint8)
    return img, lab


# ------------------------------------------------------------------ 分割


def stage_segment(data_dir: Path, work: Path, cases: list[str], fast: bool) -> None:
    from totalsegmentator.python_api import totalsegmentator

    for c in cases:
        out = work / c / "ts"
        if (out / "liver.nii.gz").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        src = data_dir / "imagesTr" / f"{c}.nii.gz"
        img = nib.load(str(src))
        if np.prod(img.shape) > 150e6:
            # 大體積：先重取樣到 1.5 mm（TotalSegmentator 內部本來就用 1.5 mm），
            # 避免 CPU 上存檔時多行程卡死／記憶體不足，再以最近鄰插回原網格
            from nibabel.processing import resample_from_to, resample_to_output
            small = resample_to_output(img, voxel_sizes=(1.5, 1.5, 1.5), order=1)
            tmp = out / "_small"
            tmp.mkdir(exist_ok=True)
            sp = tmp / "ct.nii.gz"
            nib.save(small, str(sp))
            totalsegmentator(str(sp), str(tmp), roi_subset=["liver", "spleen"], fast=fast,
                             quiet=True, nr_thr_saving=1)
            for organ in ("liver", "spleen"):
                m = nib.load(str(tmp / f"{organ}.nii.gz"))
                m = nib.Nifti1Image(np.asarray(m.dataobj).astype(np.float32), m.affine)
                r = resample_from_to(m, img, order=1)
                nib.save(nib.Nifti1Image((np.asarray(r.dataobj) >= 0.5).astype(np.uint8), img.affine),
                         str(out / f"{organ}.nii.gz"))
            shutil.rmtree(tmp)
        else:
            totalsegmentator(str(src), str(out), roi_subset=["liver", "spleen"], fast=fast,
                             quiet=True, nr_thr_saving=1)
        (out / "time.txt").write_text(f"{time.time() - t0:.1f}")
        print(f"[segment] {c}: {time.time() - t0:.0f} s", flush=True)


def load_ts(work: Path, c: str, ref) -> tuple[np.ndarray, np.ndarray | None]:
    d = work / c / "ts"
    liver = np.asarray(nib.load(str(d / "liver.nii.gz")).dataobj) > 0
    sp = d / "spleen.nii.gz"
    spleen = np.asarray(nib.load(str(sp)).dataobj) > 0 if sp.exists() else None
    if spleen is not None and not spleen.any():
        spleen = None
    return liver, spleen


# ------------------------------------------------------------------ 體積驗證


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def stage_volume(data_dir: Path, work: Path, cases: list[str], out: Path) -> list[dict]:
    rows = []
    for c in cases:
        if not (work / c / "ts" / "liver.nii.gz").exists():
            continue
        img, lab = load_case(data_dir, c)
        ts_liver, _ = load_ts(work, c, img)
        gt = lab > 0  # 肝臟體積包含腫瘤
        vml = float(np.prod(img.header.get_zooms()[:3])) / 1000
        r = dict(case=c, slice_mm=round(float(img.header.get_zooms()[2]), 2),
                 gt_ml=round(gt.sum() * vml, 1), ts_ml=round(ts_liver.sum() * vml, 1),
                 tumor_ml=round((lab == 2).sum() * vml, 1), dice=round(dice(gt, ts_liver), 4))
        r["err_ml"] = round(r["ts_ml"] - r["gt_ml"], 1)
        r["err_pct"] = round(100 * r["err_ml"] / r["gt_ml"], 2)
        rows.append(r)
        print(f"[volume] {c}: GT {r['gt_ml']} mL, TS {r['ts_ml']} mL ({r['err_pct']:+.1f}%), Dice {r['dice']}", flush=True)
    write_csv(out / "volume_validation.csv", rows)
    return rows


# ------------------------------------------------------------------ 模擬


def smooth_field(shape, spacing, sigma_mm, sd, rng) -> np.ndarray:
    f = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32),
                                sigma=[sigma_mm / s for s in spacing])
    f -= f.mean()
    return f * (sd / (f.std() + 1e-6))


def make_truth_masks(ct: np.ndarray, lab: np.ndarray, spacing):
    """由專家標註與原始顯影 CT 定義實質、血管、腫瘤的真值遮罩。"""
    liver_all = lab > 0
    tumor = lab == 2
    liver1 = lab == 1
    med = float(np.median(ct[liver1]))
    vessels = liver1 & (ct > med + 35)          # 門脈期中明顯高於實質者視為血管
    vessels = ndimage.binary_opening(vessels, iterations=1)
    vessels = ndimage.binary_dilation(vessels, iterations=1) & liver1
    parenchyma = liver1 & ~vessels
    return liver_all, parenchyma, vessels, tumor


def simulate_native(ct, parenchyma, vessels, tumor, spleen, spacing, pdff, rng,
                    realistic=True) -> np.ndarray:
    sim = ct.copy()
    target = hu_for_pdff(pdff)
    med = float(np.median(ct[parenchyma]))
    add = np.zeros(ct.shape, np.float32)
    if realistic:
        # 只在肝臟外框範圍內產生，節省記憶體
        zz = np.where(parenchyma.any(axis=(0, 1)))[0]
        sl = (slice(None), slice(None), slice(zz.min(), zz.max() + 1))
        sub = np.zeros(parenchyma[sl].shape, np.float32)
        sub += smooth_field(sub.shape, spacing, 15.0, 5.0, rng)      # 區域不均勻
        sub += rng.normal(0, 8.0, sub.shape).astype(np.float32)       # 額外雜訊
        if pdff >= 10:                                                # 局部脂肪豁免
            core = np.argwhere(ndimage.binary_erosion(parenchyma[sl], iterations=8))
            if len(core):
                cx = core[rng.integers(len(core))]
                grid = np.ogrid[tuple(slice(0, n) for n in sub.shape)]
                d2 = sum(((g - c0) * s) ** 2 for g, c0, s in zip(grid, cx, spacing))
                sub[d2 <= 15.0 ** 2] += 20.0
        add[sl] = sub
    sim[parenchyma] = ct[parenchyma] - med + target + add[parenchyma]
    if vessels.any():
        sim[vessels] = 42.0 + rng.normal(0, 10, int(vessels.sum()))
    if tumor.any():
        sim[tumor] = ct[tumor] - float(np.median(ct[tumor])) + 35.0
    if spleen is not None and spleen.any():
        sim[spleen] = ct[spleen] - float(np.median(ct[spleen])) + 48.0
    return sim


def stage_simulate(data_dir: Path, work: Path, cases: list[str], out: Path, seed: int) -> list[dict]:
    rows = []
    for ci, c in enumerate(cases):
        if not (work / c / "ts" / "liver.nii.gz").exists():
            continue
        img, lab = load_case(data_dir, c)
        ct = np.asarray(img.dataobj, dtype=np.float32)
        spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
        ts_liver, ts_spleen = load_ts(work, c, img)
        if ts_spleen is None:
            print(f"[simulate] {c}: 沒有脾臟遮罩（可能不在掃描範圍），只計算肝臟指標", flush=True)
        # 裁切到肝臟＋脾臟範圍（外加 10 體素），大幅減少計算量
        union = (lab > 0) | ts_liver | (ts_spleen if ts_spleen is not None else False)
        sl = bbox_slices(union, pad=10)
        ct, lab, ts_liver = ct[sl], lab[sl], ts_liver[sl]
        ts_spleen = ts_spleen[sl] if ts_spleen is not None else None
        affine = img.affine.copy()
        affine[:3, 3] = img.affine[:3, :3] @ np.array([s.start for s in sl]) + img.affine[:3, 3]
        img = nib.Nifti1Image(ct, affine, img.header)
        liver_all, parenchyma, vessels, tumor = make_truth_masks(ct, lab, spacing)
        for pdff in PDFF_LEVELS:
            rng = np.random.default_rng(seed + 1000 * ci + pdff)
            sim = simulate_native(ct, parenchyma, vessels, tumor, ts_spleen, spacing, pdff, rng)
            sim_img = nib.Nifti1Image(sim, img.affine, img.header)
            scen = {
                "oracle": dict(liver=liver_all, vessel=vessels, tumor=tumor),
                "realistic": dict(liver=ts_liver, vessel=None, tumor=None),
                "masked": dict(liver=ts_liver, vessel=vessels, tumor=tumor),
            }
            for name, m in scen.items():
                r = analyze(sim_img, m["liver"], ts_spleen, c, phase="non-contrast",
                            vessel_mask=m["vessel"], tumor_mask=m["tumor"])
                rows.append(dict(
                    case=c, scenario=name, true_pdff=pdff, true_hu=round(hu_for_pdff(pdff), 1),
                    true_grade=true_grade(pdff), meas_hu=r.liver.hu_median,
                    est_pdff=r.estimated_pdff_percent, est_grade=r.steatosis_grade,
                    ls_diff=r.liver_minus_spleen_hu, ls_ratio=r.liver_spleen_ratio,
                    tumor_ml=round(float(tumor.sum()) * np.prod(spacing) / 1000, 1),
                ))
        last = [x for x in rows if x["case"] == c]
        err = np.mean([abs(x["est_pdff"] - x["true_pdff"]) for x in last if x["scenario"] == "realistic"])
        print(f"[simulate] {c}: realistic 平均絕對誤差 {err:.2f} 個百分點", flush=True)
    write_csv(out / "simulation_results.csv", rows)
    return rows


# ------------------------------------------------------------------ 在模擬影像上重新分割


def stage_reseg(data_dir: Path, work: Path, cases: list[str], out: Path, seed: int, fast: bool) -> list[dict]:
    from totalsegmentator.python_api import totalsegmentator

    rows = []
    for ci, c in enumerate(cases):
        img, lab = load_case(data_dir, c)
        ct = np.asarray(img.dataobj, dtype=np.float32)
        spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
        _, ts_spleen = load_ts(work, c, img)
        liver_all, parenchyma, vessels, tumor = make_truth_masks(ct, lab, spacing)
        for pdff in (0, 17, 33):
            d = work / c / f"reseg_pdff{pdff}"
            d.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(seed + 1000 * ci + pdff)
            sim = simulate_native(ct, parenchyma, vessels, tumor, ts_spleen, spacing, pdff, rng)
            sim_path = d / "sim.nii.gz"
            if not (d / "liver.nii.gz").exists():
                nib.save(nib.Nifti1Image(sim, img.affine, img.header), str(sim_path))
                totalsegmentator(str(sim_path), str(d), roi_subset=["liver", "spleen"], fast=fast, quiet=True, nr_thr_saving=1)
                sim_path.unlink()
            liv = np.asarray(nib.load(str(d / "liver.nii.gz")).dataobj) > 0
            spp = d / "spleen.nii.gz"
            spl = np.asarray(nib.load(str(spp)).dataobj) > 0 if spp.exists() else None
            r = analyze(nib.Nifti1Image(sim, img.affine, img.header), liv,
                        spl if spl is not None and spl.any() else None, c, phase="non-contrast")
            vml = float(np.prod(spacing)) / 1000
            row = dict(case=c, true_pdff=pdff, dice=round(dice(liver_all, liv), 4),
                       gt_ml=round(liver_all.sum() * vml, 1), ts_ml=round(liv.sum() * vml, 1),
                       est_pdff=r.estimated_pdff_percent, est_grade=r.steatosis_grade,
                       true_grade=true_grade(pdff))
            rows.append(row)
            print(f"[reseg] {c} PDFF {pdff}%: Dice {row['dice']}, 推估 {row['est_pdff']}%", flush=True)
    write_csv(out / "reseg_results.csv", rows)
    return rows


# ------------------------------------------------------------------ 統計與圖


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def summarize(out: Path) -> dict:
    summ: dict = {}
    vp = out / "volume_validation.csv"
    if vp.exists():
        v = read_csv(vp)
        e = np.array([r["err_pct"] for r in v]); d = np.array([r["dice"] for r in v])
        diff = np.array([r["err_ml"] for r in v])
        summ["volume"] = dict(
            n=len(v), dice_mean=round(float(d.mean()), 4), dice_min=round(float(d.min()), 4),
            err_pct_mean=round(float(e.mean()), 2), abs_err_pct_mean=round(float(np.abs(e).mean()), 2),
            abs_err_pct_max=round(float(np.abs(e).max()), 2),
            bias_ml=round(float(diff.mean()), 1),
            loa_ml=[round(float(diff.mean() - 1.96 * diff.std(ddof=1)), 1),
                    round(float(diff.mean() + 1.96 * diff.std(ddof=1)), 1)] if len(v) > 1 else None)
    sp = out / "simulation_results.csv"
    if sp.exists():
        s = read_csv(sp)
        summ["simulation"] = {}
        for scen in ("oracle", "realistic", "masked"):
            rs = [r for r in s if r["scenario"] == scen]
            if not rs:
                continue
            t = np.array([r["true_pdff"] for r in rs]); p = np.array([r["est_pdff"] for r in rs])
            tg = [r["true_grade"] for r in rs]; pg = [r["est_grade"] for r in rs]
            cm = [[sum(1 for a, b in zip(tg, pg) if a == gi and b == gj) for gj in GRADES] for gi in GRADES]
            pos_t = t >= T.pdff_s1; pos_p = p >= T.pdff_s1
            summ["simulation"][scen] = dict(
                n=len(rs), mae=round(float(np.abs(p - t).mean()), 2),
                bias=round(float((p - t).mean()), 2),
                loa=[round(float((p - t).mean() - 1.96 * (p - t).std(ddof=1)), 2),
                     round(float((p - t).mean() + 1.96 * (p - t).std(ddof=1)), 2)],
                grade_accuracy=round(float(np.mean([a == b for a, b in zip(tg, pg)])), 3),
                within_one_grade=round(float(np.mean([abs(GRADES.index(a) - GRADES.index(b)) <= 1
                                                      for a, b in zip(tg, pg)])), 3),
                sens_any_steatosis=round(float((pos_t & pos_p).sum() / max(pos_t.sum(), 1)), 3),
                spec_any_steatosis=round(float((~pos_t & ~pos_p).sum() / max((~pos_t).sum(), 1)), 3),
                confusion_rows_true_cols_pred=cm)
        # 腫瘤負擔對 realistic 誤差的影響
        rs = [r for r in s if r["scenario"] == "realistic"]
        big = [abs(r["est_pdff"] - r["true_pdff"]) for r in rs if r["tumor_ml"] >= 50]
        small = [abs(r["est_pdff"] - r["true_pdff"]) for r in rs if r["tumor_ml"] < 50]
        summ["simulation"]["realistic_mae_by_tumor"] = {
            "tumor<50mL": round(float(np.mean(small)), 2) if small else None,
            "tumor>=50mL": round(float(np.mean(big)), 2) if big else None}
    rp = out / "reseg_results.csv"
    if rp.exists():
        r = read_csv(rp)
        summ["reseg"] = {str(int(p)): dict(
            dice_mean=round(float(np.mean([x["dice"] for x in r if x["true_pdff"] == p])), 4),
            pdff_mae=round(float(np.mean([abs(x["est_pdff"] - p) for x in r if x["true_pdff"] == p])), 2))
            for p in sorted({x["true_pdff"] for x in r})}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    return summ


def plots(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vp, sp = out / "volume_validation.csv", out / "simulation_results.csv"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    if vp.exists():
        v = read_csv(vp)
        g = np.array([r["gt_ml"] for r in v]); t = np.array([r["ts_ml"] for r in v])
        ax = axes[0]
        m = (g + t) / 2; d = t - g
        ax.scatter(m, d, s=18, color="#2a6fbb")
        ax.axhline(d.mean(), color="k", lw=1)
        if len(d) > 1:
            for k in (-1.96, 1.96):
                ax.axhline(d.mean() + k * d.std(ddof=1), color="gray", ls="--", lw=1)
        ax.set_xlabel("Mean of expert & auto liver volume (mL)")
        ax.set_ylabel("Auto − expert (mL)")
        ax.set_title("Liver volume: Bland–Altman")
    if sp.exists():
        s = read_csv(sp)
        colors = {"oracle": "#999999", "realistic": "#d9534f", "masked": "#2a6fbb"}
        ax = axes[1]
        for scen, col in colors.items():
            rs = [r for r in s if r["scenario"] == scen]
            ax.scatter([r["true_pdff"] + {"oracle": -0.4, "realistic": 0, "masked": 0.4}[scen] for r in rs],
                       [r["est_pdff"] for r in rs], s=10, alpha=0.6, color=col, label=scen)
        ax.plot([0, 35], [0, 35], "k--", lw=1)
        for c in (T.pdff_s1, T.pdff_s2, T.pdff_s3):
            ax.axvline(c, color="#ddd", lw=0.8); ax.axhline(c, color="#ddd", lw=0.8)
        ax.set_xlabel("Simulated true PDFF (%)"); ax.set_ylabel("Estimated PDFF (%)")
        ax.set_title("Steatosis simulation"); ax.legend(fontsize=8)
        ax = axes[2]
        rs = [r for r in s if r["scenario"] == "realistic"]
        cm = np.array([[sum(1 for r in rs if r["true_grade"] == a and r["est_grade"] == b) for b in GRADES]
                       for a in GRADES])
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(4), GRADES); ax.set_yticks(range(4), GRADES)
        ax.set_xlabel("Predicted grade"); ax.set_ylabel("True grade")
        ax.set_title("Grade confusion (realistic)")
    fig.tight_layout()
    fig.savefig(out / "validation_summary.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 主程式


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=["segment", "volume", "simulate", "reseg", "summary"])
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "Task03_Liver")
    p.add_argument("--work", type=Path, default=Path(__file__).resolve().parent / "work")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("-n", "--n-cases", type=int, default=20)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n-reseg", type=int, default=5)
    p.add_argument("--fast", action="store_true", help="TotalSegmentator 3 mm 快速模式")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    cases = list_cases(a.data, a.n_cases, a.start)
    a.out.mkdir(parents=True, exist_ok=True)
    if "segment" in a.stages:
        stage_segment(a.data, a.work, cases, a.fast)
    if "volume" in a.stages:
        stage_volume(a.data, a.work, cases, a.out)
    if "simulate" in a.stages:
        stage_simulate(a.data, a.work, cases, a.out, a.seed)
    if "reseg" in a.stages:
        stage_reseg(a.data, a.work, cases[: a.n_reseg], a.out, a.seed, a.fast)
    s = summarize(a.out)
    plots(a.out)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
