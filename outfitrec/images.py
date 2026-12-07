"""Item images for qualitative figures, without downloading the 8.7 GB image LMDB.

Lookup order for an item's JPEG bytes:
  1. data/image_cache/<name>        (images fetched earlier)
  2. data/polyvore-u/features/images (local LMDB, if `download --images` was run)
  3. the LMDB file on Hugging Face, read remotely with HTTP range requests.

(3) is a minimal read-only LMDB B+tree reader written for this project: it reads the
meta page to find the root, descends branch pages by binary search on the key (the
image file name), and reads the value from the leaf (or its overflow pages). Each
image costs about five 4 KB range requests; upper tree pages are cached.
Page layout follows the LMDB source (mdb.c): 16-byte page header, 2-byte node
offsets, nodes of (lo, hi, flags, ksize, key, data).
"""

import struct
import urllib.request
from functools import lru_cache

from .data import DATA_DIR, IMAGE_LMDB_DIR

HF_URL = ("https://huggingface.co/datasets/lzcn/outfit-datasets/resolve/main/"
          "polyvore-u/features/images/data.mdb")
CACHE_DIR = DATA_DIR / "image_cache"
PAGE = 4096
P_BRANCH, P_LEAF, F_BIGDATA = 0x01, 0x02, 0x01


class RemoteLMDB:
    def __init__(self, url=HF_URL):
        # resolve the Hugging Face redirect once so later range requests go straight to the CDN
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.geturl()
        meta = [self._read(i * PAGE, PAGE) for i in (0, 1)]
        best = None
        for pg in meta:  # the meta page with the larger txn id is current
            magic, = struct.unpack_from("<I", pg, 16)
            assert magic == 0xBEEFC0DE, "not an LMDB file"
            off = 16 + 4 + 4 + 8 + 8 + 48  # header, magic, version, address, mapsize, free-db
            _, _, depth, _, _, _, entries, root = struct.unpack_from("<IHHQQQQQ", pg, off)
            txnid, = struct.unpack_from("<Q", pg, off + 48 + 8)
            if best is None or txnid > best[0]:
                best = (txnid, root, depth, entries)
        _, self.root, self.depth, self.entries = best

    def _read(self, start, length):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + length - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) != length:
            raise IOError(f"range request returned {len(data)} bytes, expected {length}")
        return data

    @lru_cache(maxsize=4096)
    def _page(self, pgno):
        return self._read(pgno * PAGE, PAGE)

    @staticmethod
    def _nodes(pg):
        lower, = struct.unpack_from("<H", pg, 12)
        n = (lower - 16) // 2
        return [struct.unpack_from("<H", pg, 16 + 2 * i)[0] for i in range(n)]

    @staticmethod
    def _node(pg, off):
        lo, hi, flags, ksize = struct.unpack_from("<HHHH", pg, off)
        key = pg[off + 8 : off + 8 + ksize]
        return lo, hi, flags, key, off + 8 + ksize

    def get(self, key: bytes):
        pgno = self.root
        while True:
            pg = self._page(pgno)
            flags, = struct.unpack_from("<H", pg, 10)
            offs = self._nodes(pg)
            if flags & P_BRANCH:
                lo_i, hi_i = 1, len(offs) - 1  # node 0 has an implicit -infinity key
                chosen = 0
                while lo_i <= hi_i:
                    mid = (lo_i + hi_i) // 2
                    if self._node(pg, offs[mid])[3] <= key:
                        chosen, lo_i = mid, mid + 1
                    else:
                        hi_i = mid - 1
                lo, hi, nflags, _, _ = self._node(pg, offs[chosen])
                pgno = lo | (hi << 16) | (nflags << 32)
            elif flags & P_LEAF:
                for off in offs:
                    lo, hi, nflags, k, data_off = self._node(pg, off)
                    if k == key:
                        size = lo | (hi << 16)
                        if nflags & F_BIGDATA:
                            ovpg, = struct.unpack_from("<Q", pg, data_off)
                            return self._read(ovpg * PAGE + 16, size)
                        return pg[data_off : data_off + size]
                return None
            else:
                raise IOError(f"unexpected page flags {flags:#x} at page {pgno}")


_remote = None


def get_image(name: str) -> bytes:
    """JPEG bytes for an item image file name (as listed in items.json)."""
    global _remote
    path = CACHE_DIR / name
    if path.exists():
        return path.read_bytes()
    data = None
    if (IMAGE_LMDB_DIR / "data.mdb").exists():
        import lmdb
        env = lmdb.open(str(IMAGE_LMDB_DIR), readonly=True, lock=False, readahead=False)
        with env.begin() as txn:
            data = txn.get(name.encode())
        env.close()
    if data is None:
        if _remote is None:
            _remote = RemoteLMDB()
        data = _remote.get(name.encode())
    if data is None:
        raise KeyError(name)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def prefetch(names, workers=8):
    """Fetch many images in parallel into the local cache."""
    from concurrent.futures import ThreadPoolExecutor

    todo = sorted({n for n in names if not (CACHE_DIR / n).exists()})
    if todo:
        get_image(todo[0])  # initialize the remote reader once
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(get_image, todo[1:]))


def draw_outfits(groups, path, title=None, names=None):
    """Draw outfits as vertical strips (top / bottom / shoes), grouped left to right.

    groups: list of (label, [outfit, ...]) where an outfit is [top_id, bottom_id, shoe_id]
    or (outfit, caption) to print a caption under that outfit.
    """
    import io
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from .data import SPLIT_DIR

    if names is None:
        with open(SPLIT_DIR / "items.json") as f:
            names = json.load(f)

    def split(o):
        return (list(o[0]), o[1]) if len(o) == 2 and isinstance(o[1], str) else (list(o), None)

    cols = [(g, j, *split(o)) for g, (_, outfits) in enumerate(groups) for j, o in enumerate(outfits)]
    prefetch([names[c][o[c]] for _, _, o, _ in cols for c in range(3)])
    gap = 0.35
    xs, x = [], 0.0
    for i, (g, j, _, _) in enumerate(cols):
        if i and j == 0:
            x += gap
        xs.append(x)
        x += 1
    fig = plt.figure(figsize=(1.05 * x, 3.8))
    for (g, j, o, cap), x0 in zip(cols, xs):
        for c in range(3):
            ax = fig.add_axes([x0 / x, 1 - (c + 1) * 0.29 - 0.04, 0.95 / x, 0.28])
            ax.imshow(Image.open(io.BytesIO(get_image(names[c][o[c]]))).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d6d5d0")
        if cap:
            fig.text((x0 + 0.475) / x, 0.07, cap, fontsize=8, color="#52514e", ha="center", va="top")
        if j == 0:
            fig.text(x0 / x, 0.99, groups[g][0], fontsize=9, color="#0b0b0b", va="bottom")
    if title:
        fig.suptitle(title, fontsize=10, y=1.1, color="#52514e")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
