#!/usr/bin/env python3
"""Fetch the files in a published AbGROLoop model lock from their official sources.

The lock is a separate release asset. This script never uses training data or
machine-local paths. It refuses to replace an existing file with a bad digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile


PROJECTS = ("selabgen", "acrrank", "abranklift")
BASES = (
    "mage", "progen2", "esmc-600m-2024-12",
    "palm-roformer-heavy", "palm-roformer-light",
)
FILE_COUNTS = {
    "selabgen": 1, "acrrank": 1, "abranklift": 1,
    "mage": 6, "progen2": 2, "esmc-600m-2024-12": 1,
    "palm-roformer-heavy": 5, "palm-roformer-light": 5,
}
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
ZENODO_DOI = re.compile(r"10\.5281/zenodo\.(\d+)\Z")
CHUNK = 4 * 1024 * 1024


class DownloadError(RuntimeError):
    """An untrusted lock, failed transfer, or checksum mismatch."""


def safe_path(value: object, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise DownloadError(f"{label} is not a portable relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise DownloadError(f"{label} contains an unsafe path")
    return path


def pin(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise DownloadError(f"{label} is not a file pin")
    path = safe_path(raw.get("path"), label)
    size = raw.get("size")
    digest = raw.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not HEX64.fullmatch(digest):
        raise DownloadError(f"{label} needs a byte size and SHA-256")
    return {"path": path.as_posix(), "size": size, "sha256": digest}


def revision(value: object, label: str) -> str:
    if not isinstance(value, str) or not HEX40.fullmatch(value):
        raise DownloadError(f"{label} must be an immutable 40-character revision")
    return value


def repository(value: object, label: str) -> str:
    if not isinstance(value, str) or not REPOSITORY.fullmatch(value):
        raise DownloadError(f"{label} has an invalid repository ID")
    return value


def load_lock(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise DownloadError("model lock must be an ordinary JSON file")
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DownloadError(f"cannot read model lock: {error}") from error
    if not isinstance(lock, dict) or lock.get("schema") != "abgroloop.models.lock.v1" or lock.get("release_ready") is not True:
        raise DownloadError("expected a release-ready abgroloop.models.lock.v1 asset")
    projects = lock.get("project_models")
    bases = lock.get("base_dependencies")
    if not isinstance(projects, dict) or not isinstance(bases, dict) or set(projects) != set(PROJECTS) or set(bases) != set(BASES):
        raise DownloadError("model lock must name exactly three project models and five base dependencies")
    destinations: set[str] = set()
    for section, names, prefix in (
        ("project_models", PROJECTS, "models"),
        ("base_dependencies", BASES, "base"),
    ):
        for name in names:
            entry = lock[section][name]
            if not isinstance(entry, dict) or entry.get("verification_status") != "PROVEN":
                raise DownloadError(f"{name} is not a proven release entry")
            files = entry.get("files")
            if not isinstance(files, list) or not files:
                raise DownloadError(f"{name} has no file pins")
            entry["files"] = [pin(item, name) for item in files]
            if len(files) != FILE_COUNTS[name]:
                raise DownloadError(f"{name} has an unexpected number of locked files")
            for item in entry["files"]:
                target = f"{prefix}/{name}/{item['path']}"
                if target in destinations:
                    raise DownloadError(f"duplicate target: {target}")
                destinations.add(target)
            if section == "project_models":
                repository(entry.get("repository"), name)
                revision(entry.get("revision"), name)
            elif not isinstance(entry.get("source"), dict):
                raise DownloadError(f"{name} has no official source")
    return lock


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, item: dict[str, object]) -> bool:
    if not path.exists():
        return False
    if path.is_symlink() or not path.is_file():
        raise DownloadError(f"artifact is not an ordinary file: {path}")
    size = item["size"]
    if path.stat().st_size != size or sha256_file(path) != item["sha256"]:
        raise DownloadError(f"existing artifact differs from the model lock: {path}")
    return True


def destination(root: Path, section: str, name: str, item: dict[str, object]) -> Path:
    prefix = "models" if section == "project_models" else "base"
    path = root / prefix / name / str(item["path"])
    if root.is_symlink():
        raise DownloadError(f"artifact root is a symbolic link: {root}")
    current = root
    for part in path.relative_to(root).parts[:-1]:
        current /= part
        if current.is_symlink():
            raise DownloadError(f"artifact directory is a symbolic link: {current}")
    return path


def _transfer(url: str, target: Path, *, expected_size: int | None, token: str | None = None, gated: bool = False) -> None:
    """Download to a resumable part file; caller verifies the final checksum."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if target.is_symlink() or partial.is_symlink():
        raise DownloadError(f"download target is a symbolic link: {target}")
    offset = partial.stat().st_size if partial.exists() else 0
    if expected_size is not None and offset > expected_size:
        raise DownloadError(f"partial file is larger than expected: {partial}")
    headers = {"User-Agent": "AbGROLoop-artifact-bootstrap/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    if token:
        # Keep HF credentials off redirects to the blob storage host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as error:
        if error.code == 416 and expected_size == offset:
            return
        if gated and error.code in (401, 403):
            raise DownloadError("Hugging Face denied gated MAGE access; accept its terms on the official page and set HF_TOKEN") from error
        raise DownloadError(f"HTTP {error.code} fetching {url}") from error
    except URLError as error:
        raise DownloadError(f"network error fetching {url}: {error.reason}") from error
    with response:
        code = response.status
        content_range = response.headers.get("Content-Range", "")
        if code == 206 and offset:
            if not content_range.startswith(f"bytes {offset}-"):
                raise DownloadError(f"server returned an invalid resume range for {url}")
            mode = "ab"
        elif code == 200:
            mode = "wb"
        else:
            raise DownloadError(f"unexpected HTTP status {code} fetching {url}")
        with partial.open(mode) as handle:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                handle.write(block)
                if expected_size is not None and handle.tell() > expected_size:
                    raise DownloadError(f"download exceeded locked size: {url}")
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise DownloadError(f"incomplete download ({partial.stat().st_size}/{expected_size} bytes): {url}")
    os.replace(partial, target)


def fetch_pinned(url: str, path: Path, item: dict[str, object], *, token: str | None = None, gated: bool = False) -> None:
    if verified(path, item):
        print(f"PASS existing {path}", flush=True)
        return
    partial_final = path.with_name(path.name + ".unverified")
    _transfer(url, partial_final, expected_size=int(item["size"]), token=token, gated=gated)
    if partial_final.stat().st_size != item["size"] or sha256_file(partial_final) != item["sha256"]:
        raise DownloadError(f"downloaded bytes differ from model lock: {url}")
    os.replace(partial_final, path)
    print(f"PASS downloaded {path}", flush=True)


def remote_url(source: dict, item: dict[str, object], *, project: bool = False) -> str:
    kind = "huggingface" if project else source.get("type")
    repo = repository(source.get("repository"), "source.repository")
    rev = revision(source.get("revision"), "source.revision")
    relative = str(item["path"])
    if kind == "huggingface":
        if source.get("source_path"):
            relative = safe_path(source["source_path"], "source.source_path").as_posix()
        elif source.get("source_subdirectory"):
            relative = (safe_path(source["source_subdirectory"], "source.source_subdirectory") / relative).as_posix()
        return f"https://huggingface.co/{repo}/resolve/{rev}/{quote(relative, safe='/')}?download=true"
    if kind == "github":
        return f"https://raw.githubusercontent.com/{repo}/{rev}/{quote(relative, safe='/')}"
    raise DownloadError(f"unsupported direct source type: {kind}")


def fetch_zenodo(lock: dict, root: Path) -> None:
    entries = [lock["base_dependencies"][name] for name in BASES if name.startswith("palm-")]
    source_a, source_b = [entry["source"] for entry in entries]
    if source_a.get("type") != "zenodo" or source_b.get("type") != "zenodo":
        raise DownloadError("PALM Heavy and Light need the official Zenodo source")
    if source_a.get("record_doi") != source_b.get("record_doi"):
        raise DownloadError("PALM Heavy and Light need the same Zenodo record")
    match = ZENODO_DOI.fullmatch(str(source_a.get("record_doi", "")))
    archive_name = safe_path(source_a.get("archive", "Model.zip"), "Zenodo archive")
    if not match or str(archive_name) != "Model.zip" or source_b.get("archive", "Model.zip") != "Model.zip":
        raise DownloadError("PALM source needs the pinned Zenodo record and Model.zip")
    needed: list[tuple[str, Path, dict[str, object]]] = []
    for name, expected_prefix, entry in zip(
        ("palm-roformer-heavy", "palm-roformer-light"),
        ("Model_Zenodo/Heavy_roformer", "Model_Zenodo/Light_roformer"),
        entries,
    ):
        prefix = safe_path(
            entry["source"].get("source_subdirectory", expected_prefix),
            "PALM archive directory",
        )
        if prefix.as_posix() != expected_prefix:
            raise DownloadError(f"{name} source directory differs from the official archive")
        for item in entry["files"]:
            path = destination(root, "base_dependencies", name, item)
            if not verified(path, item):
                needed.append(((prefix / str(item["path"])).as_posix(), path, item))
    if not needed:
        print("PASS existing PALM Heavy and Light", flush=True)
        return
    cache = root / ".downloads"
    if cache.is_symlink():
        raise DownloadError("download cache is a symbolic link")
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / str(archive_name)
    if archive.is_symlink():
        raise DownloadError("Zenodo archive cache is a symbolic link")
    url = f"https://zenodo.org/records/{match.group(1)}/files/{quote(str(archive_name))}?download=1"
    if not archive.is_file():
        _transfer(url, archive, expected_size=None)
    try:
        with zipfile.ZipFile(archive) as zipped:
            for member_name, path, item in needed:
                try:
                    info = zipped.getinfo(member_name)
                except KeyError as error:
                    raise DownloadError(f"official Zenodo archive lacks {member_name}") from error
                if info.is_dir() or info.file_size != item["size"] or (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise DownloadError(f"invalid Zenodo archive member: {member_name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".unverified")
                with zipped.open(info) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, CHUNK)
                if sha256_file(temporary) != item["sha256"]:
                    raise DownloadError(f"Zenodo archive member differs from lock: {member_name}")
                os.replace(temporary, path)
                print(f"PASS extracted {path}", flush=True)
    except zipfile.BadZipFile as error:
        raise DownloadError("Zenodo archive is incomplete or invalid; remove .downloads/Model.zip and retry") from error
    archive.unlink()
    try:
        cache.rmdir()
    except OSError:
        pass


def reuse_local_bases(lock: dict, root: Path, source_root: Path) -> None:
    if source_root.is_symlink() or not source_root.is_dir():
        raise DownloadError("reuse base root must be an ordinary directory")
    for name in BASES:
        for item in lock["base_dependencies"][name]["files"]:
            target = destination(root, "base_dependencies", name, item)
            if verified(target, item):
                continue
            source = destination(source_root, "base_dependencies", name, item)
            if not source.exists():
                continue
            if not verified(source, item):
                raise DownloadError(f"local base file differs from model lock: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".unverified")
            if temporary.is_symlink():
                raise DownloadError(f"local copy target is a symbolic link: {temporary}")
            shutil.copyfile(source, temporary)
            if sha256_file(temporary) != item["sha256"] or temporary.stat().st_size != item["size"]:
                raise DownloadError(f"local copy changed in transit: {source}")
            os.replace(temporary, target)
            print(f"PASS copied verified base {target}", flush=True)


def install(lock: dict, root: Path, *, reuse_base_root: Path | None = None) -> None:
    if root.is_symlink():
        raise DownloadError("artifact root is a symbolic link")
    root.mkdir(parents=True, exist_ok=True)
    if reuse_base_root is not None:
        reuse_local_bases(lock, root, reuse_base_root)
    for name in PROJECTS:
        entry = lock["project_models"][name]
        source = {"repository": entry["repository"], "revision": entry["revision"]}
        for item in entry["files"]:
            fetch_pinned(remote_url(source, item, project=True), destination(root, "project_models", name, item), item)
    for name in BASES:
        entry = lock["base_dependencies"][name]
        source = entry["source"]
        if source.get("type") == "zenodo":
            continue
        token = os.environ.get("HF_TOKEN") if name == "mage" else None
        for item in entry["files"]:
            fetch_pinned(remote_url(source, item), destination(root, "base_dependencies", name, item), item, token=token, gated=(name == "mage"))
    fetch_zenodo(lock, root)


def place_lock(source: Path, root: Path) -> None:
    """Install the exact release asset where the public runner expects it."""
    metadata = root / "metadata"
    if metadata.is_symlink():
        raise DownloadError("artifact metadata directory is a symbolic link")
    metadata.mkdir(parents=True, exist_ok=True)
    target = metadata / "AbGROLoop-models.lock.json"
    if target.is_symlink():
        raise DownloadError("installed model lock is a symbolic link")
    expected = sha256_file(source)
    if target.exists():
        if not target.is_file() or sha256_file(target) != expected:
            raise DownloadError("artifact root already contains a different model lock")
        return
    temporary = target.with_name(target.name + ".unverified")
    if temporary.is_symlink():
        raise DownloadError("model lock copy target is a symbolic link")
    shutil.copyfile(source, temporary)
    if sha256_file(temporary) != expected:
        raise DownloadError("model lock changed during copying")
    os.replace(temporary, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-lock", required=True, type=Path, help="published AbGROLoop-models.lock.json")
    parser.add_argument("--artifact-root", required=True, type=Path, help="directory to populate with models/ and base/")
    parser.add_argument("--reuse-base-root", type=Path, help="optional existing artifact root containing base/; verified files are copied")
    args = parser.parse_args(argv)
    try:
        model_lock = args.model_lock.expanduser()
        artifact_root = args.artifact_root.expanduser()
        install(
            load_lock(model_lock), artifact_root,
            reuse_base_root=args.reuse_base_root.expanduser() if args.reuse_base_root else None,
        )
        place_lock(model_lock, artifact_root)
    except (OSError, DownloadError, zipfile.BadZipFile) as error:
        print(f"AbGROLoop artifact download failed: {error}", file=sys.stderr)
        return 2
    print("AbGROLoop artifact download PASS: all 22 locked files have exact size and SHA-256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
