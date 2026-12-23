"""Release allowlisted source files only. Canonical line endings and stable archive."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "NLP31_Direct"
NAMES = (
    "START.cmd",
    "FROZEN_ONLY.cmd",
    "README.txt",
    "protocol.md",
    "records.py",
    "network.py",
    "run.py",
    "report.py",
    "forecast.py",
    "analysis.py",
    "reference.json",
)


def build():
    dest = ROOT / "output" / "NLP31_Direct.zip"
    dest.parent.mkdir(exist_ok=True)
    with ZipFile(dest, "w") as z:
        for name in NAMES:
            s = (PACKAGE / name).read_text(encoding="utf-8-sig")
            if name.endswith((".cmd", ".txt")):
                s = s.replace("\n", "\r\n")
            enc = "ascii" if name.endswith(".cmd") else "utf-8-sig" if name.endswith(".txt") else "utf-8"
            inf = ZipInfo(PACKAGE.name + "/" + name, date_time=(2026, 12, 23, 0, 0, 0))
            inf.compress_type = ZIP_DEFLATED
            inf.external_attr = 0o100644 << 16
            z.writestr(inf, s.encode(enc))
    with ZipFile(dest) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(NAMES)
        for name in NAMES:
            data = z.read(PACKAGE.name + "/" + name)
            assert b"/Users/" not in data and b"PRIVATE KEY" not in data
            if name.endswith(".cmd"):
                assert b"\n" not in data.replace(b"\r\n", b"")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(sha + "  " + dest.name + "\n", encoding="ascii")
    print(dest, dest.stat().st_size, sha)


if __name__ == "__main__":
    build()
