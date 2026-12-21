#!/usr/bin/env python3
"""A4: read acquisition parameters from one DICOM header per UNIFESP series via HTTP Range.

Output: data/unifesp/series_headers.csv (case, study, series, n_files, StudyDescription,
SeriesDescription, KVP, XRayTubeCurrent, CTDIvol, ConvolutionKernel, SliceThickness, ...).
"""
import csv, io, json, struct, sys, zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pydicom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from remote_zip import fetch, kaggle_url  # noqa: E402

FIELDS = ["StudyDescription", "SeriesDescription", "KVP", "XRayTubeCurrent", "ExposureTime", "Exposure",
          "CTDIvol", "ConvolutionKernel", "FilterType", "SliceThickness", "SpacingBetweenSlices",
          "Manufacturer", "ManufacturerModelName", "ReconstructionDiameter", "PixelSpacing"]


def main():
    idx = json.load(open(ROOT / "data/unifesp/zipindex.json"))
    series = OrderedDict()
    for name, off, csize, usize, method in idx:
        if not name.endswith(".dcm"):
            continue
        parts = name.split("/")
        key = tuple(parts[2:5])  # case, study, series
        if key not in series:
            series[key] = [name, off, csize, method, 0]
        series[key][4] += 1
    print(len(series), "series", flush=True)
    url = kaggle_url("unifesp-fatty-liver")

    def one(item):
        key, (name, off, csize, method, n) = item
        raw = fetch(url, off, off + 30 + 1024 + min(csize, 65536))
        nlen, xlen = struct.unpack("<HH", raw[26:30])
        data = raw[30 + nlen + xlen:]
        buf = zlib.decompressobj(-15).decompress(data) if method == 8 else data
        ds = pydicom.dcmread(io.BytesIO(buf), stop_before_pixels=True, force=True)
        row = dict(case=int(key[0]), study=key[1], series=key[2], n_files=n)
        for f in FIELDS:
            v = ds.get(f, "")
            if hasattr(v, "value"):
                v = v.value
            if isinstance(v, (list, pydicom.multival.MultiValue)):
                v = "\\".join(str(x) for x in v)
            row[f] = str(v).strip()
        return row

    rows = []
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, series.items()), 1):
            rows.append(r)
            if i % 50 == 0:
                print(i, flush=True)
    out = ROOT / "data/unifesp/series_headers.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
