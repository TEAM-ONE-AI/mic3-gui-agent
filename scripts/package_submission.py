"""Bundle committed SCOPE code, tests, evidence and the local trained detector."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "checkpoints/gui_detector/best.pt"
# Explicitly exclude private runtime files, practice screenshots and the starter notebook.
INCLUDE = (
    "results/detector.sha256", "Makefile", "README.md", "SPEC.md", "my_agent.py", "pyproject.toml", "requirements.txt",
    "src/mic3/__init__.py", "src/mic3/data.py", "src/mic3/scope",
    "src/mic3/provenance.py", "src/mic3/safety.py",
    "scripts/env.sh", "scripts/setup.sh", "scripts/preflight.py", "scripts/check_results.py",
    "scripts/collect_gui_dataset.py", "scripts/train_gui_detector.py", "scripts/validate_parser.py",
    "scripts/summarize_eval.py", "scripts/plot_focus_physics.py", "scripts/package_submission.py",
    "tests/test_scope_contract.py", "tests/test_physics_and_perception.py", "tests/test_llm_budget.py",
    "tests/test_readouts.py", "results/benchmarks", "results/benchmark_summary.json",
    "results/submission_smoke.json", "results/parser_validation.json", "results/focus", "results/figures",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main() -> None:
    if git("status", "--porcelain", "--", *INCLUDE):
        raise SystemExit("Commit changes to submission files before packaging.")
    commit = git("rev-parse", "HEAD").decode().strip()
    weights = (ROOT / WEIGHTS).read_bytes()
    if hashlib.sha256(weights).hexdigest() != (ROOT / "results/detector.sha256").read_text().split()[0]:
        raise SystemExit("Detector weights differ from the validated checkpoint")
    archive = git("archive", "--format=zip", commit, "--", *INCLUDE)
    target = ROOT / "dist/SCOPE-3.12.zip"
    target.parent.mkdir(exist_ok=True)
    hashes = {}
    with ZipFile(io.BytesIO(archive)) as source, ZipFile(target.with_suffix(".tmp"), "w") as out:
        timestamp = source.getinfo("Makefile").date_time

        def add(name: str, data: bytes) -> None:
            entry = ZipInfo("SCOPE/" + name, timestamp)
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, data, compress_type=ZIP_DEFLATED)
            hashes[name] = hashlib.sha256(data).hexdigest()

        for entry in source.infolist():
            if not entry.is_dir():
                add(entry.filename, source.read(entry))
        add(WEIGHTS, weights)
        manifest = {"git_commit": commit, "sha256": hashes}
        add("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    # Import from the archive without access to the editable package or user credentials.
    with tempfile.TemporaryDirectory() as tmp, ZipFile(target.with_suffix(".tmp")) as bundle:
        bundle.extractall(tmp)
        subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path[:0] = ['src', '.']; import my_agent; "
             "from mic3.scope.parser import DEFAULT_DETECTOR_WEIGHTS; "
             "from pathlib import Path; "
             "assert DEFAULT_DETECTOR_WEIGHTS == Path.cwd() / 'checkpoints/gui_detector/best.pt'; "
             "assert DEFAULT_DETECTOR_WEIGHTS.is_file()"],
            cwd=Path(tmp) / "SCOPE", check=True,
        )
    target.with_suffix(".tmp").replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    print(f"{target}  {target.stat().st_size:,} bytes  {digest}")


if __name__ == "__main__":
    main()
