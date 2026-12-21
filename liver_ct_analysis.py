#!/usr/bin/env python3
"""
腹部電腦斷層（CT）自動辨識：肝臟體積與脂肪肝程度評估
Automated abdominal CT analysis: liver volume and hepatic steatosis grading.

流程
  1. 讀取 CT（DICOM 資料夾或 NIfTI 檔）
  2. 自動分割肝臟與脾臟（TotalSegmentator），或讀取既有的分割遮罩
     另以 TotalSegmentator liver_vessels 模型分割肝內血管與腫瘤，量測 CT 值時排除
  2b. 自動判斷顯影時相（totalseg_get_phase）；也可用 --phase 手動指定
  3. 計算肝臟體積（mL）
  4. 在侵蝕後的肝臟／脾臟內部量測 CT 值（HU），避開邊緣部分容積效應與大血管
  5. 計算肝脾差（L−S）、肝脾比（L/S）與推估 PDFF，並分級脂肪肝程度
  6. 輸出 JSON 報告（可選：輸出疊圖 PNG 供人工複核）

重要限制
  * 脂肪肝的 HU 門檻只適用於「非顯影（non-contrast）」CT。
    顯影 CT 的肝臟 CT 值會受顯影劑與注射時相影響；本程式在 --phase 非 non-contrast 時
    只回報量測值，不做分級。
  * 本工具僅供研究使用，未經臨床驗證，不可作為診斷依據。

門檻來源（皆可用參數修改）
  * 非顯影 CT 肝臟 < 40 HU：中重度脂肪肝的常用門檻
    （Starekova et al., Radiology 2021, doi:10.1148/radiol.2021204288）
  * 肝脾差 L−S < −10 HU、肝脾比 L/S < 1.0：常用的非顯影 CT 輔助指標
  * CT 推估 PDFF：PDFF(%) = −0.58 × 肝臟 HU + 38.2
    （Pickhardt 等人提出的非顯影 CT 換算式）
  * PDFF 分級：S0 < 5%、S1 5–17.4%、S2 17.4–22.1%、S3 ≥ 22.1%
    （常見的 MRI-PDFF 分級切點，例如 El Kaffas et al., UMB 2024）
  * 標準肝體積（選用，需身高體重）：Urata 公式 SLV(mL) = 706.2 × BSA(m²) + 2.4，
    或 Vauthey 公式 SLV(mL) = 1267.28 × BSA − 794.41（--slv-formula vauthey）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

# ---------------------------------------------------------------- 參數設定


@dataclass
class Thresholds:
    liver_hu_moderate_severe: float = 40.0   # 肝臟 HU 低於此值 → 中重度
    ls_diff_steatosis: float = -10.0         # L−S 低於此值 → 支持脂肪肝
    ls_ratio_steatosis: float = 1.0          # L/S 低於此值 → 支持脂肪肝
    pdff_slope: float = -0.58                # PDFF = slope × HU + intercept
    pdff_intercept: float = 38.2
    pdff_s1: float = 5.0
    pdff_s2: float = 17.4
    pdff_s3: float = 22.1


@dataclass
class OrganStats:
    volume_ml: float
    voxels: int
    sampled_voxels: int
    hu_mean: float | None
    hu_median: float | None
    hu_std: float | None
    hu_p25: float | None
    hu_p75: float | None


@dataclass
class Report:
    input: str
    phase: str
    voxel_spacing_mm: list[float]
    liver: OrganStats
    spleen: OrganStats | None
    phase_source: str = "manual"
    phase_detection: dict | None = None
    excluded_vessel_ml: float | None = None
    excluded_tumor_ml: float | None = None
    liver_minus_spleen_hu: float | None = None
    liver_spleen_ratio: float | None = None
    estimated_pdff_percent: float | None = None
    steatosis_grade: str | None = None
    steatosis_grade_label: str | None = None
    supporting_findings: list[str] = field(default_factory=list)
    standard_liver_volume_ml: float | None = None
    slv_formula: str | None = None
    liver_volume_to_slv_percent: float | None = None
    steatosis_probability: float | None = None      # UNIFESP 訓練之邏輯迴歸（標籤：肝 < 脾）
    steatosis_model: str | None = None
    warnings: list[str] = field(default_factory=list)
    thresholds: Thresholds = field(default_factory=Thresholds)
    disclaimer: str = "研究用途，未經臨床驗證，不可作為診斷依據。"


# ---------------------------------------------------------------- 讀取影像


def load_ct(path: Path) -> nib.Nifti1Image:
    """讀取 NIfTI 檔或 DICOM 資料夾，回傳 NIfTI 影像（HU）。"""
    if path.is_dir():
        import SimpleITK as sitk

        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesIDs(str(path))
        if not series:
            raise ValueError(f"資料夾內找不到 DICOM 序列：{path}")
        # 有多個序列時取切片數最多者
        files = max(
            (reader.GetGDCMSeriesFileNames(str(path), s) for s in series), key=len
        )
        reader.SetFileNames(files)
        img = reader.Execute()
        tmp = path.parent / f"{path.name}_ct.nii.gz"
        sitk.WriteImage(img, str(tmp))
        return nib.load(str(tmp))
    return nib.load(str(path))


def load_mask(path: Path, ref: nib.Nifti1Image) -> np.ndarray:
    m = nib.load(str(path))
    if m.shape != ref.shape:
        raise ValueError(f"遮罩尺寸 {m.shape} 與 CT {ref.shape} 不符：{path}")
    return np.asarray(m.dataobj) > 0


# ---------------------------------------------------------------- 自動分割


def segment_with_totalsegmentator(ct_path: Path, out_dir: Path, fast: bool) -> dict[str, Path]:
    """以 TotalSegmentator 分割肝臟與脾臟，回傳遮罩路徑。"""
    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as e:
        raise SystemExit(
            "未安裝 TotalSegmentator。請執行：pip install TotalSegmentator\n"
            "或改用 --liver-mask / --spleen-mask 提供既有遮罩。"
        ) from e
    out_dir.mkdir(parents=True, exist_ok=True)
    totalsegmentator(
        str(ct_path), str(out_dir), roi_subset=["liver", "spleen"], fast=fast
    )
    return {"liver": out_dir / "liver.nii.gz", "spleen": out_dir / "spleen.nii.gz"}


def segment_liver_vessels(ct_path: Path, out_dir: Path) -> dict[str, Path]:
    """以 TotalSegmentator liver_vessels 模型分割肝內血管與肝腫瘤。"""
    from totalsegmentator.python_api import totalsegmentator

    out_dir.mkdir(parents=True, exist_ok=True)
    totalsegmentator(str(ct_path), str(out_dir), task="liver_vessels")
    return {"vessels": out_dir / "liver_vessels.nii.gz", "tumor": out_dir / "liver_tumor.nii.gz"}


# TotalSegmentator 時相名稱 → 本程式時相名稱
_PHASE_MAP = {
    "native": "non-contrast",
    "arterial_early": "arterial",
    "arterial_late": "arterial",
    "portal_venous": "portal-venous",
    "delayed": "delayed",
}


def detect_phase(ct_path: Path, out_dir: Path) -> tuple[str, dict | None, str | None]:
    """用 totalseg_get_phase 判斷顯影時相。

    回傳 (時相, 原始結果, 錯誤訊息)。失敗時時相為 "unknown"。
    """
    import shutil
    import subprocess

    exe = shutil.which("totalseg_get_phase")
    if exe is None:
        return "unknown", None, "找不到 totalseg_get_phase（需安裝 TotalSegmentator 與 xgboost）"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "contrast_phase.json"
    try:
        subprocess.run([exe, "-i", str(ct_path), "-o", str(out_json)],
                       check=True, capture_output=True, text=True)
        res = json.loads(out_json.read_text())
    except (subprocess.CalledProcessError, OSError, ValueError) as e:
        return "unknown", None, f"時相判斷失敗：{e}"
    return parse_phase_result(res), res, None


def parse_phase_result(res: dict) -> str:
    return _PHASE_MAP.get(str(res.get("phase", "")).lower(), "unknown")


# ---------------------------------------------------------------- 量測


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def bbox_slices(mask: np.ndarray, pad: int = 0) -> tuple[slice, ...] | None:
    """遮罩的外框（含 pad 個體素邊界）；空遮罩回傳 None。"""
    idx = np.nonzero(mask.any(axis=tuple(i for i in range(mask.ndim) if i != 0)))[0]
    if idx.size == 0:
        return None
    sl = []
    for ax in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != ax)
        nz = np.nonzero(mask.any(axis=other))[0]
        sl.append(slice(max(int(nz[0]) - pad, 0), min(int(nz[-1]) + 1 + pad, mask.shape[ax])))
    return tuple(sl)


def erode_mm(mask: np.ndarray, spacing: tuple[float, ...], mm: float) -> np.ndarray:
    """依實際毫米數侵蝕遮罩（各軸體素數不同）。只在外框內計算以節省時間。"""
    if mm <= 0:
        return mask
    sl = bbox_slices(mask, pad=1)
    if sl is None:
        return mask
    out = np.zeros_like(mask)
    out[sl] = ndimage.distance_transform_edt(mask[sl], sampling=spacing) > mm
    return out


def grow_mm(mask: np.ndarray, spacing: tuple[float, ...], mm: float, within: np.ndarray) -> np.ndarray:
    """把 mask 向外擴 mm 毫米，只計算 within 的外框範圍內。"""
    sl = bbox_slices(within, pad=int(np.ceil(mm / min(spacing))) + 1)
    out = np.zeros_like(mask)
    if sl is None or not mask[sl].any():
        return out
    out[sl] = ndimage.distance_transform_edt(~mask[sl], sampling=spacing) <= mm
    return out


def organ_stats(
    ct: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, ...],
    erosion_mm: float,
    hu_window: tuple[float, float],
    exclude: np.ndarray | None = None,
) -> OrganStats:
    voxel_ml = float(np.prod(spacing)) / 1000.0
    n = int(mask.sum())
    core = erode_mm(mask, spacing, erosion_mm)
    if core.sum() < 100:  # 器官太小時退回不侵蝕
        core = mask
    if exclude is not None:
        kept = core & ~exclude
        if kept.sum() >= 100:
            core = kept
    vals = ct[core]
    # 排除顯著血管、鈣化、空氣等離群值
    vals = vals[(vals >= hu_window[0]) & (vals <= hu_window[1])]
    if vals.size == 0:
        return OrganStats(n * voxel_ml, n, 0, None, None, None, None, None)
    p25, med, p75 = np.percentile(vals, [25, 50, 75])
    return OrganStats(
        volume_ml=round(n * voxel_ml, 1),
        voxels=n,
        sampled_voxels=int(vals.size),
        hu_mean=round(float(vals.mean()), 1),
        hu_median=round(float(med), 1),
        hu_std=round(float(vals.std()), 1),
        hu_p25=round(float(p25), 1),
        hu_p75=round(float(p75), 1),
    )


def grade_from_pdff(pdff: float, t: Thresholds) -> tuple[str, str]:
    if pdff < t.pdff_s1:
        return "S0", "無明顯脂肪肝"
    if pdff < t.pdff_s2:
        return "S1", "輕度脂肪肝"
    if pdff < t.pdff_s3:
        return "S2", "中度脂肪肝"
    return "S3", "重度脂肪肝"


SLV_FORMULAS = {
    # Urata et al., Hepatology 1995（日本成人）
    "urata": lambda bsa: 706.2 * bsa + 2.4,
    # Vauthey et al., Liver Transpl 2002;8:233–240（西方成人）
    "vauthey": lambda bsa: -794.41 + 1267.28 * bsa,
}


def standard_liver_volume(height_cm: float, weight_kg: float, formula: str = "urata") -> float:
    """標準肝體積；BSA 以 Du Bois 公式計算。formula: urata 或 vauthey。"""
    bsa = 0.007184 * (height_cm ** 0.725) * (weight_kg ** 0.425)
    return SLV_FORMULAS[formula](bsa)


def analyze(
    ct_img: nib.Nifti1Image,
    liver_mask: np.ndarray,
    spleen_mask: np.ndarray | None,
    input_name: str,
    phase: str = "non-contrast",
    erosion_mm: float = 5.0,
    hu_window: tuple[float, float] = (-100.0, 150.0),
    height_cm: float | None = None,
    weight_kg: float | None = None,
    slv_formula: str = "urata",
    t: Thresholds | None = None,
    vessel_mask: np.ndarray | None = None,
    tumor_mask: np.ndarray | None = None,
    vessel_margin_mm: float = 2.0,
    phase_source: str = "manual",
    phase_detection: dict | None = None,
) -> Report:
    t = t or Thresholds()
    ct = np.asarray(ct_img.dataobj, dtype=np.float32)
    spacing = tuple(float(s) for s in ct_img.header.get_zooms()[:3])
    warnings: list[str] = []

    if ct.min() >= 0 and ct.max() > 2000:
        warnings.append("CT 數值看起來未轉換為 HU（缺少 rescale slope/intercept？），結果可能錯誤。")
    if max(spacing) > 5.0:
        warnings.append(f"切片厚度 {max(spacing):.1f} mm 偏厚，體積與 CT 值誤差可能較大。")

    liver_mask = largest_component(liver_mask)
    if liver_mask.sum() == 0:
        raise ValueError("肝臟遮罩為空，無法分析。")
    # 排除肝內血管（外擴 vessel_margin_mm 以避開部分容積）與腫瘤
    exclude = None
    vessel_ml = tumor_ml = None
    voxel_ml = float(np.prod(spacing)) / 1000.0
    if vessel_mask is not None and vessel_mask.any():
        vessel_ml = round(float((vessel_mask & liver_mask).sum()) * voxel_ml, 1)
        grown = grow_mm(vessel_mask, spacing, vessel_margin_mm, within=liver_mask)
        exclude = grown
    if tumor_mask is not None and tumor_mask.any():
        tumor_ml = round(float((tumor_mask & liver_mask).sum()) * voxel_ml, 1)
        exclude = tumor_mask if exclude is None else (exclude | tumor_mask)
        warnings.append(f"偵測到肝臟腫瘤約 {tumor_ml} mL，已自 CT 值量測中排除（仍計入肝臟體積）。")
    liver = organ_stats(ct, liver_mask, spacing, erosion_mm, hu_window, exclude)

    spleen = None
    if spleen_mask is not None and spleen_mask.sum() > 0:
        spleen = organ_stats(ct, largest_component(spleen_mask), spacing, 3.0, hu_window)
    else:
        warnings.append("未取得脾臟遮罩，無法計算肝脾差／肝脾比。")

    # 肝臟是否被掃描範圍截斷（遮罩碰到影像上下邊界）
    zs = np.where(liver_mask.any(axis=(0, 1)))[0]
    liver_truncated = bool(zs.size and (zs.min() == 0 or zs.max() == ct.shape[2] - 1))
    if liver_truncated:
        warnings.append("肝臟碰到掃描範圍上下邊界，可能未完整涵蓋，體積可能低估。")

    r = Report(
        input=input_name,
        phase=phase,
        voxel_spacing_mm=[round(s, 3) for s in spacing],
        liver=liver,
        spleen=spleen,
        phase_source=phase_source,
        phase_detection=phase_detection,
        excluded_vessel_ml=vessel_ml,
        excluded_tumor_ml=tumor_ml,
        warnings=warnings,
        thresholds=t,
    )

    L = liver.hu_median
    S = spleen.hu_median if spleen else None
    if L is not None and S is not None:
        r.liver_minus_spleen_hu = round(L - S, 1)
        r.liver_spleen_ratio = round(L / S, 2) if S != 0 else None

    if phase == "unknown":
        warnings.append("無法確定顯影時相，故不進行脂肪肝分級；請以 --phase 手動指定。")
    elif phase != "non-contrast":
        warnings.append(
            "顯影 CT：脂肪肝 HU 門檻與 PDFF 換算式只適用於非顯影 CT，故不進行分級。"
        )
    elif L is not None:
        pdff = t.pdff_slope * L + t.pdff_intercept
        r.estimated_pdff_percent = round(max(pdff, 0.0), 1)
        r.steatosis_grade, r.steatosis_grade_label = grade_from_pdff(pdff, t)
        if L < t.liver_hu_moderate_severe:
            r.supporting_findings.append(
                f"肝臟 CT 值 {L} HU < {t.liver_hu_moderate_severe} HU（符合中重度脂肪肝）"
            )
        if r.liver_minus_spleen_hu is not None and r.liver_minus_spleen_hu < t.ls_diff_steatosis:
            r.supporting_findings.append(
                f"肝脾差 {r.liver_minus_spleen_hu} HU < {t.ls_diff_steatosis} HU"
            )
        if r.liver_spleen_ratio is not None and r.liver_spleen_ratio < t.ls_ratio_steatosis:
            r.supporting_findings.append(
                f"肝脾比 {r.liver_spleen_ratio} < {t.ls_ratio_steatosis}"
            )
        if spleen is not None:
            model = load_steatosis_model()
            if model is not None:
                feats = {
                    "liver_hu_median": L, "liver_hu_mean": liver.hu_mean, "liver_hu_p25": liver.hu_p25,
                    "liver_hu_p75": liver.hu_p75, "liver_hu_std": liver.hu_std,
                    "spleen_hu_median": S, "spleen_hu_mean": spleen.hu_mean,
                    "ls_diff": r.liver_minus_spleen_hu, "ls_ratio": r.liver_spleen_ratio,
                    "liver_truncated": float(liver_truncated),
                }
                r.steatosis_probability = round(steatosis_probability(model, feats), 3)
                r.steatosis_model = f"{model['name']}（{model['n_train_patients']} 位病人，交叉驗證 AUC {model['cv_auc']}）"
        if r.steatosis_grade != "S0" and r.liver_minus_spleen_hu is not None \
                and r.liver_minus_spleen_hu >= t.ls_diff_steatosis \
                and (r.liver_spleen_ratio is None or r.liver_spleen_ratio >= t.ls_ratio_steatosis):
            warnings.append(
                f"指標不一致：PDFF 推估為 {r.steatosis_grade}，但肝脾差／肝脾比不支持脂肪肝，"
                "可能為臨界值或輕度脂肪肝，建議以 MRI-PDFF 或 FibroScan CAP 確認。"
            )

    if height_cm and weight_kg:
        slv = standard_liver_volume(height_cm, weight_kg, slv_formula)
        r.standard_liver_volume_ml = round(slv, 1)
        r.slv_formula = slv_formula
        r.liver_volume_to_slv_percent = round(100 * liver.volume_ml / slv, 1)

    return r


# ---------------------------------------------------------------- 訓練模型

MODEL_PATH = Path(__file__).resolve().parent / "models" / "steatosis_logreg_unifesp.json"


def load_steatosis_model(path: Path = MODEL_PATH) -> dict | None:
    """載入 training/train_unifesp.py 匯出的邏輯迴歸參數（純 JSON，推論不需 scikit-learn）。"""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def steatosis_probability(model: dict, feats: dict) -> float:
    z = model["intercept"]
    for i, name in enumerate(model["features"]):
        v = feats.get(name)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            v = model["impute_median"][i]
        z += model["coef"][i] * (float(v) - model["scale_mean"][i]) / model["scale_std"][i]
    return float(1.0 / (1.0 + np.exp(-z)))


# ---------------------------------------------------------------- 疊圖


def save_overlay(ct_img, liver_mask, spleen_mask, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 轉成 RAS+ 標準方向，再以放射科慣例顯示（病人右側在畫面左側、前方在上）
    canon = nib.as_closest_canonical(ct_img)
    def to_canon(m):
        return np.asarray(nib.as_closest_canonical(
            nib.Nifti1Image(m.astype(np.uint8), ct_img.affine)).dataobj) > 0
    ct = np.asarray(canon.dataobj, dtype=np.float32)
    liver_c = to_canon(liver_mask)
    spleen_c = to_canon(spleen_mask) if spleen_mask is not None else None

    def view(a):  # (x: 左→右, y: 後→前) → 列＝前到後、行＝病人右到左
        return a.T[::-1, ::-1]

    z = int(np.argmax(liver_c.sum(axis=(0, 1))))  # 肝臟面積最大的切面
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(view(np.clip(ct[:, :, z], -160, 240)), cmap="gray")
    ax.contour(view(liver_c[:, :, z]), levels=[0.5], colors="orange", linewidths=1.2)
    if spleen_c is not None and spleen_c[:, :, z].any():
        ax.contour(view(spleen_c[:, :, z]), levels=[0.5], colors="cyan", linewidths=1.2)
    ax.text(0.01, 0.5, "R", color="yellow", transform=ax.transAxes, fontsize=14, va="center")
    ax.text(0.97, 0.5, "L", color="yellow", transform=ax.transAxes, fontsize=14, va="center")
    ax.set_title(f"slice {z}: liver (orange) / spleen (cyan)")
    ax.axis("off")
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 主程式


def to_jsonable(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    return obj


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="腹部 CT 肝臟體積與脂肪肝程度自動評估")
    p.add_argument("ct", type=Path, help="CT：NIfTI 檔（.nii/.nii.gz）或 DICOM 資料夾")
    p.add_argument("-o", "--out", type=Path, default=Path("liver_ct_output"), help="輸出資料夾")
    p.add_argument("--liver-mask", type=Path, help="既有的肝臟遮罩（跳過自動分割）")
    p.add_argument("--spleen-mask", type=Path, help="既有的脾臟遮罩")
    p.add_argument("--phase", default="auto",
                   choices=["auto", "non-contrast", "arterial", "portal-venous", "delayed"],
                   help="掃描時相；auto＝以 totalseg_get_phase 自動判斷。只有 non-contrast 會做脂肪肝分級")
    p.add_argument("--vessel-mask", type=Path, help="既有的肝內血管遮罩")
    p.add_argument("--tumor-mask", type=Path, help="既有的肝腫瘤遮罩")
    p.add_argument("--no-vessel-seg", action="store_true",
                   help="不執行 TotalSegmentator liver_vessels（省時間；改靠 HU 視窗排除血管）")
    p.add_argument("--fast", action="store_true", help="TotalSegmentator 快速模式（3 mm）")
    p.add_argument("--erosion-mm", type=float, default=5.0, help="肝臟遮罩向內侵蝕距離（mm）")
    p.add_argument("--height-cm", type=float, help="身高，用於計算標準肝體積")
    p.add_argument("--weight-kg", type=float, help="體重，用於計算標準肝體積")
    p.add_argument("--slv-formula", choices=["urata", "vauthey"], default="urata",
                   help="標準肝體積公式：urata（日本成人）或 vauthey（西方成人）")
    p.add_argument("--overlay", action="store_true", help="輸出分割疊圖 PNG 供人工複核")
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    ct_img = load_ct(a.ct)
    ct_path = a.ct if a.ct.is_file() else Path(ct_img.get_filename())

    if a.liver_mask:
        liver = load_mask(a.liver_mask, ct_img)
        spleen = load_mask(a.spleen_mask, ct_img) if a.spleen_mask else None
    else:
        masks = segment_with_totalsegmentator(ct_path, a.out / "segmentations", a.fast)
        liver = load_mask(masks["liver"], ct_img)
        spleen = load_mask(masks["spleen"], ct_img) if masks["spleen"].exists() else None

    # 肝內血管與腫瘤
    vessels = tumor = None
    vessel_seg_empty = False
    if a.vessel_mask or a.tumor_mask:
        vessels = load_mask(a.vessel_mask, ct_img) if a.vessel_mask else None
        tumor = load_mask(a.tumor_mask, ct_img) if a.tumor_mask else None
    elif not a.no_vessel_seg:
        try:
            vm = segment_liver_vessels(ct_path, a.out / "segmentations_liver_vessels")
            vessels = load_mask(vm["vessels"], ct_img) if vm["vessels"].exists() else None
            tumor = load_mask(vm["tumor"], ct_img) if vm["tumor"].exists() else None
            vessel_seg_empty = (vessels is None or not vessels.any()) and (tumor is None or not tumor.any())
        except Exception as e:  # noqa: BLE001
            print(f"⚠ 肝血管分割未執行（{e}），改靠 HU 視窗排除血管。", file=sys.stderr)

    # 顯影時相
    phase, phase_src, phase_res = a.phase, "manual", None
    if a.phase == "auto":
        phase, phase_res, err = detect_phase(ct_path, a.out)
        phase_src = "auto"
        if err:
            print(f"⚠ {err}", file=sys.stderr)
        elif phase_res and float(phase_res.get("probability", 1.0)) < 1.0:
            print(f"⚠ 時相判斷信心度 {phase_res.get('probability')}，建議人工確認。", file=sys.stderr)

    rep = analyze(ct_img, liver, spleen, str(a.ct), phase, a.erosion_mm,
                  height_cm=a.height_cm, weight_kg=a.weight_kg, slv_formula=a.slv_formula,
                  vessel_mask=vessels, tumor_mask=tumor,
                  phase_source=phase_src, phase_detection=phase_res)
    if vessel_seg_empty:
        rep.warnings.append("liver_vessels 模型未偵測到肝內血管或腫瘤（非顯影 CT 常見），改靠 HU 視窗排除血管。")
    if phase_res and float(phase_res.get("probability", 1.0)) < 1.0:
        rep.warnings.append(f"自動時相判斷信心度 {phase_res.get('probability')}，建議人工確認。")
    data = to_jsonable(rep)
    (a.out / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.overlay:
        save_overlay(ct_img, liver, spleen, a.out / "overlay.png")

    # 終端摘要
    print(f"時相：{rep.phase}（{'自動判斷' if rep.phase_source == 'auto' else '手動指定'}）")
    print(f"肝臟體積：{rep.liver.volume_ml} mL")
    if rep.excluded_vessel_ml is not None:
        print(f"已排除肝內血管：{rep.excluded_vessel_ml} mL")
    print(f"肝臟 CT 值（中位數）：{rep.liver.hu_median} HU")
    if rep.spleen:
        print(f"脾臟 CT 值（中位數）：{rep.spleen.hu_median} HU")
        print(f"肝脾差：{rep.liver_minus_spleen_hu} HU，肝脾比：{rep.liver_spleen_ratio}")
    if rep.steatosis_grade:
        print(f"推估 PDFF：{rep.estimated_pdff_percent}% → {rep.steatosis_grade} {rep.steatosis_grade_label}")
    if rep.steatosis_probability is not None:
        print(f"脂肪肝機率（UNIFESP 訓練模型，標準為肝 < 脾）：{rep.steatosis_probability:.0%}")
    for f in rep.supporting_findings:
        print(f"  • {f}")
    if rep.standard_liver_volume_ml:
        print(f"標準肝體積（{rep.slv_formula}）：{rep.standard_liver_volume_ml} mL（實測為其 {rep.liver_volume_to_slv_percent}%）")
    for w in rep.warnings:
        print(f"⚠ {w}")
    print(f"報告：{a.out / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
