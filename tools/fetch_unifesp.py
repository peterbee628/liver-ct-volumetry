"""下載 UNIFESP 選定的 series（每次檢查最厚層），轉成 NIfTI。"""
import io, json, os, sys, subprocess, zipfile, struct, zlib, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from remote_zip import kaggle_url
import SimpleITK as sitk
import pydicom

root = sys.argv[1]
idx = json.load(open(f"{root}/zipindex.json"))
sel = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f"{root}/selected_series.json"))
by_series = {}
for n, off, cs, fs, ct in idx:
    p = n.split("/")
    if len(p) == 6:
        by_series.setdefault(p[4], []).append((off, cs, ct, n))
out_dir = f"{root}/nifti"; os.makedirs(out_dir, exist_ok=True)
url = [kaggle_url("unifesp-fatty-liver")]


def get(s, e):
    for attempt in range(6):
        r = subprocess.run(["curl", "-s", "-f", "-m", "900", "-r", f"{s}-{e}", url[0]], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == e - s + 1:
            return r.stdout
        url[0] = kaggle_url("unifesp-fatty-liver")
    raise RuntimeError("download failed")


def job(item):
    case, study, series, n, start, end = item
    name = f"case{case:03d}_{study[-8:]}"
    dst = f"{out_dir}/{name}.nii.gz"
    if os.path.exists(dst):
        return name, "cached"
    blob = get(start, end + 30000)  # 多抓一點，含最後一個 local header 的尾端
    tmp = tempfile.mkdtemp(dir=root)
    desc = ""
    try:
        for off, cs, ct, fn in by_series[series]:
            o = off - start
            hdr = blob[o:o + 30]
            nl, el = struct.unpack("<HH", hdr[26:30])
            d0 = o + 30 + nl + el
            data = blob[d0:d0 + cs]
            if ct == 8:
                data = zlib.decompress(data, -15)
            open(f"{tmp}/{os.path.basename(fn)}", "wb").write(data)
        first = sorted(os.listdir(tmp))[0]
        desc = str(pydicom.dcmread(f"{tmp}/{first}", stop_before_pixels=True).get("StudyDescription", ""))
        r = sitk.ImageSeriesReader()
        files = r.GetGDCMSeriesFileNames(tmp)
        r.SetFileNames(files)
        img = r.Execute()
        sitk.WriteImage(img, dst)
    finally:
        shutil.rmtree(tmp)
    with open(f"{root}/series_meta.csv", "a") as f:
        sp = img.GetSpacing()
        f.write(f"{name},{case},{study},{series},{n},{desc},{sp[0]:.3f},{sp[2]:.3f}\n")
    return name, desc


with ThreadPoolExecutor(6) as ex:
    for i, (name, info) in enumerate(ex.map(job, sel), 1):
        print(f"[{i}/{len(sel)}] {name} {info}", flush=True)
print("done")
