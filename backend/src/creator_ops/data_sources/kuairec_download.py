"""KuaiRec official dataset downloader, verifier, and Raw-layer manifest manager."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

KUAIREC_ZENODO_RECORD = "18164998"
KUAIREC_REPO_URL = "https://github.com/chongminggao/KuaiRec"
KUAIREC_WEBSITE_URL = "https://kuairec.com/"
KUAIREC_README_URL = "https://raw.githubusercontent.com/chongminggao/KuaiRec/main/README.md"
KUAIREC_LICENSE = "CC BY-SA 4.0 (GitHub) / CC-BY-4.0 (Zenodo Record 18164998)"
KUAIREC_CITATION = (
    "Gao, Chongming, Shijun Li, Wenqiang Lei, Jiawei Chen, Biao Li, Peng Jiang, "
    "Xiangnan He, Jiaxin Mao, and Tat-Seng Chua. 'KuaiRec: A Fully-Observed Dataset "
    "and Insights for Evaluating Recommender Systems.' CIKM '22, pp. 540-550, 2022."
)


@dataclass(frozen=True, slots=True)
class KuaiRecRemoteFile:
    filename: str
    url: str
    expected_md5: str
    extract_zip: bool = False


KUAIREC_FILES: tuple[KuaiRecRemoteFile, ...] = (
    KuaiRecRemoteFile(
        filename="kuairec_caption_category.csv",
        url=f"https://zenodo.org/records/{KUAIREC_ZENODO_RECORD}/files/kuairec_caption_category.csv",
        expected_md5="31bc38cdccdf75a71df137779035f8cb",
    ),
    KuaiRecRemoteFile(
        filename="video_raw_categories_multi.csv",
        url=f"https://zenodo.org/records/{KUAIREC_ZENODO_RECORD}/files/video_raw_categories_multi.csv",
        expected_md5="d05eea147135d2cdf7759fba5c0d70d4",
    ),
    KuaiRecRemoteFile(
        filename="KuaiRec.zip",
        url=f"https://zenodo.org/records/{KUAIREC_ZENODO_RECORD}/files/KuaiRec.zip",
        expected_md5="261550d472c48eff4990fb13c0e5bcf7",
        extract_zip=True,
    ),
)


def compute_hashes(path: Path) -> tuple[str, str]:
    """Compute (md5, sha256) hex digests streaming in 4 MB chunks."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Idempotently download a file with HTTP Range resume and MD5/SHA256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5:
        actual_md5, actual_sha256 = compute_hashes(dest)
        if actual_md5 == expected_md5:
            return {
                "filename": dest.name,
                "url": url,
                "size_bytes": dest.stat().st_size,
                "md5": actual_md5,
                "sha256": actual_sha256,
                "status": "cached_verified",
            }

    part = dest.with_suffix(dest.suffix + ".part")
    existing_size = part.stat().st_size if part.exists() else 0
    headers: dict[str, str] = {}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    with (
        httpx.Client(follow_redirects=True, timeout=timeout) as client,
        client.stream("GET", url, headers=headers) as resp,
    ):
        if resp.status_code == 416:
            existing_size = 0
            part.unlink(missing_ok=True)
            with client.stream("GET", url) as retry_resp:
                retry_resp.raise_for_status()
                with part.open("wb") as out:
                    for chunk in retry_resp.iter_bytes(chunk_size=1024 * 1024):
                        out.write(chunk)
        else:
            resp.raise_for_status()
            mode = "ab" if (existing_size > 0 and resp.status_code == 206) else "wb"
            with part.open(mode) as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    out.write(chunk)

    actual_md5, actual_sha256 = compute_hashes(part)
    if expected_md5 and actual_md5 != expected_md5:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"Checksum mismatch for {dest.name}: expected md5={expected_md5}, got {actual_md5}"
        )
    part.replace(dest)
    return {
        "filename": dest.name,
        "url": url,
        "size_bytes": dest.stat().st_size,
        "md5": actual_md5,
        "sha256": actual_sha256,
        "status": "downloaded_verified",
    }


def extract_kuairec_zip(zip_path: Path, extract_dir: Path) -> list[dict[str, Any]]:
    """Safely extract KuaiRec.zip without overwriting raw archive or escaping extract_dir."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, Any]] = []
    root_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            target = (extract_dir / info.filename).resolve()
            if not str(target).startswith(str(root_resolved)):
                raise ValueError(f"Unsafe zip member path: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != info.file_size:
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while buf := src.read(4 * 1024 * 1024):
                        dst.write(buf)
            extracted.append(
                {
                    "member": info.filename,
                    "path": str(target),
                    "size_bytes": target.stat().st_size,
                }
            )
    return extracted


def ensure_kuairec_raw(raw_dir: Path) -> dict[str, Any]:
    """Download, verify, extract, and record Raw-layer manifest for KuaiRec dataset."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    readme_path = raw_dir / "OFFICIAL_README.md"
    if not readme_path.exists():
        try:
            resp = httpx.get(KUAIREC_README_URL, follow_redirects=True, timeout=20.0)
            if resp.status_code == 200:
                readme_path.write_text(resp.text, encoding="utf-8")
        except Exception:
            pass

    file_records: list[dict[str, Any]] = []
    extracted_files: list[dict[str, Any]] = []
    for spec in KUAIREC_FILES:
        dest = raw_dir / spec.filename
        rec = download_file_resumable(spec.url, dest, expected_md5=spec.expected_md5)
        file_records.append(rec)
        if spec.extract_zip:
            extracted_files.extend(extract_kuairec_zip(dest, raw_dir / "extracted"))

    manifest = {
        "dataset": "KuaiRec",
        "dataset_version": "KuaiRec_v2.0_zenodo_18164998",
        "zenodo_record": KUAIREC_ZENODO_RECORD,
        "source_repo": KUAIREC_REPO_URL,
        "website": KUAIREC_WEBSITE_URL,
        "license": KUAIREC_LICENSE,
        "citation": KUAIREC_CITATION,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "raw_files": file_records,
        "extracted_files": extracted_files,
    }
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    raw_dir = root / "data" / "kuairec" / "raw"
    manifest = ensure_kuairec_raw(raw_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
