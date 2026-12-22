"""Recreate and verify the twelve IJCAI 2015 benchmark matrices."""
import argparse
import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import csc_matrix, issparse

MANIFEST = Path(__file__).with_name("inputs.csv")
SOURCE = {
    "mlc": "https://raw.githubusercontent.com/futuresun912/MLC_toolbox/"
           "b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile/",
    "mulan": "https://downloads.sourceforge.net/project/mulan/datasets/",
    "meka": "https://downloads.sourceforge.net/project/meka/Datasets/",
}


def download(meta, cache, offline):
    name = meta["file"]
    path = cache / name
    if path.is_file() or offline:
        buf = path.read_bytes()
    else:
        with urlopen(SOURCE[meta["source"]] + name, timeout=180) as response:
            buf = response.read()
    if hashlib.sha256(buf).hexdigest() != meta["source_sha256"]:
        raise ValueError(f"Unexpected bytes in {name}. Check the cache or source.")
    if not path.exists():
        with path.open("xb") as f:
            f.write(buf)
    return buf


def rar_members(blob, wanted):
    """Read only named members, without extracting filesystem paths."""
    import libarchive

    with libarchive.memory_reader(blob) as archive:
        return {e.name: b"".join(e.get_blocks()) for e in archive if e.name in wanted}


def dense_arff(blob):
    return np.loadtxt(io.BytesIO(blob), comments="@", delimiter=",")


def genbase(blob):
    # The unsplit ARFF has 662 distinct IDs. The archive's two partitions
    # together have only 661 distinct IDs, so use the original full file.
    blob = rar_members(blob, ["genbase.arff"])["genbase.arff"]
    header, body = re.split(br"(?i)@data", blob, maxsplit=1)
    attrs = re.findall(br"(?i)@attribute\s+(\S+)", header)
    if len(attrs) != 1213 or attrs[0].lower() != b"protein":
        raise ValueError("Unexpected Genbase schema")
    rows = [r.strip().split(b",", 1) for r in body.splitlines() if r.strip()]
    if len(rows) != 662 or len({r[0].strip() for r in rows}) != 662:
        raise ValueError("Unexpected Genbase protein IDs")
    fields = b"\n".join(r[1] for r in rows).upper().replace(b"NO", b"0").replace(b"YES", b"1")
    data = dense_arff(fields)
    return data[:, :1185], data[:, 1185:]


def languagelog(blob):
    # MEKA -C 75 puts the 75 labels FIRST. Sparse ARFF indices start at 0.
    if b"-C 75" not in blob.splitlines()[0]:
        raise ValueError("Expected MEKA LangLog label-first data")
    rows = [r.strip() for r in blob.splitlines() if r.startswith(b"{")]
    a = np.zeros((len(rows), 1079))
    for i, row in enumerate(rows):
        if row == b"{}":
            continue
        pairs = np.fromstring(row[1:-1].replace(b",", b" "), dtype=int, sep=" ").reshape(-1, 2)
        if not row.endswith(b"}") or np.any(pairs[:, 0] < 0):
            raise ValueError("Malformed ARFF row")
        a[i, pairs[:, 0]] = pairs[:, 1]
    return a[:, 75:], a[:, :75]


def convert(meta, raw):
    name = meta["dataset"]
    if name in ("flags", "birds"):
        members = [name + suffix for suffix in ("-train.arff", "-test.arff")]
        if name == "flags":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                parts = {key: z.read(key) for key in members}
        else:
            parts = rar_members(raw, members)
        data = np.vstack([dense_arff(parts[key]) for key in members])
        n = int(meta["features"])
        x, y = data[:, :n], data[:, n:]
    elif name == "genbase":
        x, y = genbase(raw)
    elif name == "languagelog":
        x, y = languagelog(raw)
    else:
        data = loadmat(io.BytesIO(raw))
        x, y = data["data"], data["target"].T
    x = csc_matrix(x, dtype=float) if meta["format"] == "sparse" else x.astype(float)
    return x, y.astype(float)


def fingerprint(x, y):
    # Stable across MAT writer timestamps, compression and sparse index widths.
    h = hashlib.sha256()
    for a in (x, y):
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        if issparse(a):
            a = a.tocsc(copy=True)
            a.sum_duplicates()
            a.eliminate_zeros()
            a.sort_indices()
            h.update(b"S")
            h.update(a.indptr.astype("<i8").tobytes())
            h.update(a.indices.astype("<i8").tobytes())
            a = a.data
        else:
            h.update(b"D")
        h.update(np.asarray(a, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def verify(meta, x, y):
    name = meta["dataset"]
    n, d, labels = (int(meta[k]) for k in ("instances", "features", "labels"))
    if x.shape != (n, d) or y.shape != (n, labels):
        raise ValueError(f"{name}: incorrect dimensions")
    if x.dtype != np.float64 or y.dtype != np.float64 or issparse(y):
        raise ValueError(f"{name}: expected doubles and dense labels")
    if not np.isfinite(x.data if issparse(x) else x).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError(f"{name}: invalid values")
    actual = (x.nnz if issparse(x) else np.count_nonzero(x), int(y.sum()),
              int((y.sum(1) == 0).sum()), len(np.unique(np.packbits(y.astype(bool), axis=1), axis=0)))
    keys = ("x_nonzero", "positives", "empty", "label_sets")
    if actual != tuple(int(meta[k]) for k in keys) or f"{y.sum()/n:.2f}" != meta["cardinality"]:
        raise ValueError(f"{name}: count mismatch")
    if fingerprint(x, y) != meta["matrix_sha256"]:
        raise ValueError(f"{name}: data content or row order differs from inputs.csv")


def main():
    with MANIFEST.open(encoding="ascii", newline="") as f:
        entries = {row["dataset"]: row for row in csv.DictReader(f)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="lowercase names, default all")
    parser.add_argument("--cache", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("input"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="only read cached original files")
    mode.add_argument("--verify", action="store_true", help="verify prepared outputs without downloads")
    args = parser.parse_args()
    if set(args.datasets) - set(entries):
        parser.error("available names: " + ", ".join(entries))
    if not args.verify:
        if args.cache.resolve() == args.out.resolve():
            parser.error("cache and output directories must differ")
        if not args.offline:
            args.cache.mkdir(parents=True, exist_ok=True)
        args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets or entries:
        meta = entries[name]
        dest = args.out / (name + ".mat")
        if not args.verify:
            x, y = convert(meta, download(meta, args.cache, args.offline))
            verify(meta, x, y)
            if not dest.exists():
                with dest.open("xb") as f:
                    savemat(f, {"X": x, "Y": y}, do_compression=True)
        saved = loadmat(dest)
        verify(meta, saved["X"], saved["Y"])
        print(f"Verified {dest}  X {saved['X'].shape}  Y {saved['Y'].shape}")


if __name__ == "__main__":
    main()
