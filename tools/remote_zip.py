"""用 HTTP Range 讀取遠端 zip（Kaggle 下載連結），只抓需要的檔案。"""
import io, subprocess, zipfile


def kaggle_url(comp: str) -> str:
    out = subprocess.run(["curl", "-s", "-m", "60", "-o", "/dev/null", "-w", "%{redirect_url}",
                          f"https://www.kaggle.com/api/v1/competitions/data/download-all/{comp}"],
                         capture_output=True, text=True).stdout.strip()
    if not out:
        raise RuntimeError("無法取得下載連結")
    return out


def fetch(url: str, start: int, end: int) -> bytes:
    for _ in range(5):
        r = subprocess.run(["curl", "-s", "-f", "-m", "600", "-r", f"{start}-{end}", url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == end - start + 1:
            return r.stdout
    raise RuntimeError(f"range {start}-{end} 失敗")


class RangeFile(io.RawIOBase):
    def __init__(self, url, size, block=1 << 20):
        self.url, self.size, self.pos, self.block = url, size, 0, block
        self.cache = {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            b = self.pos // self.block
            if b not in self.cache:
                s = b * self.block
                self.cache[b] = fetch(self.url, s, min(s + self.block, self.size) - 1)
            o = self.pos - b * self.block
            chunk = self.cache[b][o:o + n]
            out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)


def open_remote(url, size):
    return zipfile.ZipFile(RangeFile(url, size, block=8 << 20))
