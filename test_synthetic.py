"""以合成假體驗證量測邏輯（不需 TotalSegmentator）。執行：python test_synthetic.py"""
import json
import math
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from liver_ct_analysis import analyze, main, parse_phase_result


def make_phantom(liver_hu, spleen_hu=50.0, spacing=(0.8, 0.8, 2.0), seed=0):
    rng = np.random.default_rng(seed)
    shape = (256, 256, 120)
    x, y, z = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing)], indexing="ij")
    ct = np.full(shape, -1000.0, dtype=np.float32)  # 空氣
    body = ((x - 102) / 95) ** 2 + ((y - 102) / 75) ** 2 <= 1
    ct[body] = 30.0  # 軟組織
    # 肝臟：橢球，半軸 70 × 55 × 60 mm → 體積 = 4/3 π abc
    liver = ((x - 80) / 70) ** 2 + ((y - 100) / 55) ** 2 + ((z - 120) / 60) ** 2 <= 1
    spleen = ((x - 165) / 25) ** 2 + ((y - 110) / 30) ** 2 + ((z - 120) / 40) ** 2 <= 1
    ct[liver] = liver_hu
    ct[spleen] = spleen_hu
    # 肝內一條強化血管（應被 HU 視窗排除）
    vessel = liver & (((x - 80) ** 2 + (y - 100) ** 2) <= 6 ** 2)
    ct[vessel] = 180.0
    ct += rng.normal(0, 12, shape).astype(np.float32)  # 雜訊
    aff = np.diag([*spacing, 1.0])
    true_vol = 4 / 3 * math.pi * 70 * 55 * 60 / 1000
    return nib.Nifti1Image(ct, aff), liver, spleen, true_vol


def check(liver_hu, expect_grade):
    img, liver, spleen, true_vol = make_phantom(liver_hu)
    r = analyze(img, liver, spleen, "phantom")
    err = abs(r.liver.volume_ml - true_vol) / true_vol
    exp_pdff = -0.58 * liver_hu + 38.2
    print(f"HU={liver_hu:>5}: 體積 {r.liver.volume_ml} mL（真值 {true_vol:.1f}，誤差 {err:.2%}），"
          f"中位 HU {r.liver.hu_median}，L-S {r.liver_minus_spleen_hu}，L/S {r.liver_spleen_ratio}，"
          f"PDFF {r.estimated_pdff_percent}%（預期 {max(exp_pdff,0):.1f}），{r.steatosis_grade}")
    assert err < 0.02, err
    assert abs(r.liver.hu_median - liver_hu) < 2, "血管或雜訊影響了 HU 量測"
    assert r.steatosis_grade == expect_grade, (r.steatosis_grade, expect_grade)


# 依 PDFF = -0.58*HU + 38.2：S0 需 HU > 57.2；S1 31.4–57.2；S2 27.4–31.4；S3 < 27.4
check(62, "S0")
check(45, "S1")
check(29, "S2")
check(10, "S3")

# 顯影時相不分級
img, liver, spleen, _ = make_phantom(45)
r = analyze(img, liver, spleen, "phantom", phase="portal-venous")
assert r.steatosis_grade is None and any("顯影" in w for w in r.warnings)

# 標準肝體積
r = analyze(img, liver, spleen, "phantom", height_cm=170, weight_kg=70)
print(f"標準肝體積（170 cm/70 kg）：{r.standard_liver_volume_ml} mL，實測佔 {r.liver_volume_to_slv_percent}%")

# 命令列端到端（使用既有遮罩）
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    img, liver, spleen, _ = make_phantom(29)
    nib.save(img, d / "ct.nii.gz")
    nib.save(nib.Nifti1Image(liver.astype(np.uint8), img.affine), d / "liver.nii.gz")
    nib.save(nib.Nifti1Image(spleen.astype(np.uint8), img.affine), d / "spleen.nii.gz")
    print("--- CLI ---")
    main([str(d / "ct.nii.gz"), "-o", str(d / "out"), "--liver-mask", str(d / "liver.nii.gz"),
          "--spleen-mask", str(d / "spleen.nii.gz"), "--overlay", "--phase", "non-contrast",
          "--no-vessel-seg"])
    assert (d / "out" / "report.json").exists() and (d / "out" / "overlay.png").exists()

    # 預設 --phase auto；沒有 totalseg_get_phase 時應判為 unknown 且不分級
    print("--- CLI（自動時相，工具不存在）---")
    import shutil
    from unittest import mock
    with mock.patch.object(shutil, "which", return_value=None):  # 模擬未安裝
        main([str(d / "ct.nii.gz"), "-o", str(d / "out2"), "--liver-mask", str(d / "liver.nii.gz"),
              "--spleen-mask", str(d / "spleen.nii.gz"), "--no-vessel-seg"])
    rj = json.loads((d / "out2" / "report.json").read_text())
    assert rj["phase"] == "unknown" and rj["steatosis_grade"] is None

# ---------------- 肝內血管／腫瘤排除
# 血管 120 HU、腫瘤 80 HU 都在 HU 視窗內，若不排除會把中位數往上拉
img, liver, spleen, _ = make_phantom(29)
ct = np.asarray(img.dataobj).copy()
sp = (0.8, 0.8, 2.0)
x, y, z = np.meshgrid(*[np.arange(n) * s for n, s in zip(ct.shape, sp)], indexing="ij")
vessels = liver & ((np.abs(x - 60) <= 8) | (np.abs(y - 80) <= 8))  # 兩片粗血管
tumor = liver & (((x - 110) / 22) ** 2 + ((y - 120) / 22) ** 2 + ((z - 120) / 22) ** 2 <= 1)
rng = np.random.default_rng(1)
ct[vessels] = 120 + rng.normal(0, 12, vessels.sum())
ct[tumor] = 80 + rng.normal(0, 12, tumor.sum())
img2 = nib.Nifti1Image(ct, img.affine)
r_no = analyze(img2, liver, spleen, "phantom")
r_ex = analyze(img2, liver, spleen, "phantom", vessel_mask=vessels, tumor_mask=tumor)
print(f"血管/腫瘤未排除：中位 {r_no.liver.hu_median} HU → {r_no.steatosis_grade}；"
      f"排除後：{r_ex.liver.hu_median} HU → {r_ex.steatosis_grade}；"
      f"血管 {r_ex.excluded_vessel_ml} mL、腫瘤 {r_ex.excluded_tumor_ml} mL")
assert abs(r_ex.liver.hu_median - 29) < 2 and abs(r_no.liver.hu_median - 29) > 5
assert r_ex.liver.volume_ml == r_no.liver.volume_ml  # 體積不受排除影響
assert any("腫瘤" in w for w in r_ex.warnings)

# ---------------- 時相名稱對應
assert parse_phase_result({"phase": "native", "probability": 1.0}) == "non-contrast"
assert parse_phase_result({"phase": "arterial_late"}) == "arterial"
assert parse_phase_result({"phase": "portal_venous"}) == "portal-venous"
assert parse_phase_result({}) == "unknown"
img, liver, spleen, _ = make_phantom(29)
r = analyze(img, liver, spleen, "phantom", phase="unknown")
assert r.steatosis_grade is None and any("時相" in w for w in r.warnings)

print("全部測試通過")
