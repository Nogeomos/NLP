"""Build the Windows deliverable from an explicit allowlist. Never include work or local data."""

from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "NLP31_Stage"
FILES = (
    "START.cmd",
    "README.txt",
    "protocol.md",
    "run.py",
    "predict.py",
    "gpu.py",
    "data.py",
    "report.py",
    "analysis.py",
    "review.py",
    "reference.json",
)


def build():
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    zip_path = output / "NLP31_Stage.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for filename in FILES:
            text = (BASE / filename).read_text(encoding="utf-8-sig")
            if filename.endswith((".cmd", ".txt")):
                text = text.replace("\n", "\r\n")
            payload = text.encode(
                "ascii"
                if filename.endswith(".cmd")
                else "utf-8-sig"
                if filename.endswith(".txt")
                else "utf-8"
            )
            info = zipfile.ZipInfo("NLP31_Stage/" + filename, (2026, 12, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, payload)
    with zipfile.ZipFile(zip_path) as z:
        assert z.namelist() == ["NLP31_Stage/" + s for s in FILES] and z.testzip() is None
        assert b"\r\n" in z.read("NLP31_Stage/START.cmd") and b"\r\r" not in z.read("NLP31_Stage/START.cmd")
    sig = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (output / (zip_path.name + ".sha256")).write_text(sig + "  " + zip_path.name + "\n", encoding="ascii")
    print(zip_path.name, zip_path.stat().st_size, sig)
    return zip_path


if __name__ == "__main__":
    build()
