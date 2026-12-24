"""Binary size, signature, linkage, ISA, path hygiene, CI-local, and SHA-256 manifest tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_boottest"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 32768  # 32 KiB
ALLOWED_DYLIB = "/usr/lib/libSystem.B.dylib"
PERSONAL_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")


def test_binary_size_within_32kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY} (run scripts/verify.sh)"
    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"Binary too large: {size} bytes > {MAX_BINARY_BYTES} bytes"


def test_binary_codesign_valid() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed: {proc.stderr.strip()}"


def test_binary_nm_undefined_empty() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed: {proc.stderr.strip()}"
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols: {proc.stdout!r}"


def test_binary_zero_third_party_libraries() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) >= 2, f"Unexpected otool -L output: {proc.stdout!r}"
    deps = [line.split(" (", 1)[0] for line in lines[1:]]
    assert deps == [ALLOWED_DYLIB], f"Unexpected linked libraries: {deps}"


def test_binary_direct_xnu_syscalls_neon_and_zero_mov_sp() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    proc = subprocess.run(["otool", "-tv", str(BINARY)], capture_output=True, text=True, check=True)
    disasm = proc.stdout

    assert "svc\t#0x80" in disasm or "svc #0x80" in disasm, "Missing direct XNU svc #0x80 trap"
    mov_sp_hits = re.findall(r"\bmov\s+x\d+,\s*sp\b", disasm)
    assert not mov_sp_hits, f"Forbidden mov x*, sp instructions found: {mov_sp_hits}"

    neon_lines = [
        line
        for line in disasm.splitlines()
        if re.search(r"\.(2d|16b)\b|\b(ldr|ldp|str|stp)\s+q\d+|\bfaddp\b", line)
    ]
    assert len(neon_lines) >= 100, f"Expected >= 100 NEON instructions, found {len(neon_lines)}"


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden hosted CI directory exists: {workflows_dir}"


def test_no_personal_paths_in_tracked_text_files() -> None:
    scan_dirs = ("silicon", "baselines", "benchmarks", "scripts", "tests")
    scan_files = [REPO_ROOT / "README.md", REPO_ROOT / "pyproject.toml"]
    for d in scan_dirs:
        p = REPO_ROOT / d
        if p.is_dir():
            for child in p.rglob("*"):
                if child.is_file() and child.suffix in (".py", ".c", ".h", ".sh", ".md", ".json"):
                    scan_files.append(child)

    offenders: list[str] = []
    this_file = pathlib.Path(__file__).resolve()
    for path in scan_files:
        if not path.is_file() or path.resolve() == this_file:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if PERSONAL_PATH_RE.search(text):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Hardcoded local user/volume paths found in: {offenders}"


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 3, f"Expected >= 3 manifest entries, found {len(files)}"
    for entry in files:
        rel_path = entry["file"]
        target = REPO_ROOT / rel_path
        assert target.is_file(), f"Manifest file missing on disk: {target}"
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: actual={actual_size}, expected={entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: actual={digest}, expected={entry['sha256']}"
        )
