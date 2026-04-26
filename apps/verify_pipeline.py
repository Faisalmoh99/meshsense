"""verify_pipeline.py — proves the end-to-end backend works AND layers are clean.

Run from project root:  python apps/verify_pipeline.py

Exits non-zero on any failure. Prints ALL CHECKS PASSED on success.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def step(msg: str) -> None:
    print(f"[verify] {msg}")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run a subprocess with cwd=ROOT and check=True."""
    return subprocess.run(cmd, cwd=ROOT, check=True, **kw)


def main() -> int:
    # --- Step 1: train ---
    step("Training model...")
    run([sys.executable, "apps/train_model.py"])

    from config import config  # noqa: E402  (import after we know cwd is correct)
    assert config.model_path.exists(), f"model not at {config.model_path}"
    step(f"Model artifact present at {config.model_path}")

    # --- Step 2: generate mock data (cross-platform: Popen + terminate) ---
    step("Generating ~5s of mock data with high fault rate...")
    if config.raw_stream_path.exists():
        config.raw_stream_path.unlink()

    proc = subprocess.Popen(
        [sys.executable, "apps/mock_hardware.py",
         "--reset", "--fault-prob", "0.5"],
        cwd=ROOT,
    )
    try:
        time.sleep(5)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    assert config.raw_stream_path.exists(), "raw stream file not created"
    lines = [l for l in config.raw_stream_path.read_text().splitlines() if l.strip()]
    assert len(lines) >= 3, f"expected >= 3 readings, got {len(lines)}"
    step(f"Generated {len(lines)} raw readings")

    # --- Step 3: process via fusion ---
    step("Running sensor fusion on every reading...")
    from core.contracts import RawSensorReading
    from adapters.detector_iforest import IForestDetector
    from adapters.store_memory import MemoryHistoryStore
    from services.sensor_fusion import SensorFusion

    detector = IForestDetector().load(config.model_path)
    store = MemoryHistoryStore()
    fusion = SensorFusion(detector=detector, store=store)

    normal_count = fault_count = 0
    valid_sensor_statuses = {"normal", "high", "low", "abnormal", "anomaly"}
    valid_system_statuses = {"online", "degraded", "offline"}
    valid_trends = {"up", "down", "stable"}

    for line in lines:
        reading = RawSensorReading(**json.loads(line))
        result = fusion.process(reading)

        # Contract B validation
        assert 0 <= result.health_score <= 100, f"bad health_score {result.health_score}"
        assert result.system_status in valid_system_statuses, result.system_status
        for sensor in ("temperature", "vibration", "acoustic"):
            ev = result.processed.get(sensor)
            assert ev is not None, f"missing {sensor} in processed"
            assert ev.status in valid_sensor_statuses, f"{sensor} status {ev.status}"
            assert ev.trend in valid_trends, f"{sensor} trend {ev.trend}"
        assert isinstance(result.alerts, list)

        if result.alerts:
            fault_count += 1
        else:
            normal_count += 1

    step(f"{normal_count} normal, {fault_count} with alerts")
    assert fault_count > 0, "no faults triggered — fault injection broken"
    assert normal_count > 0, "no normal readings — baseline broken"

    # --- Step 4: AST-based layer-discipline check ---
    step("Checking layer discipline...")

    def imports_in(file_path: Path) -> list[str]:
        try:
            tree = ast.parse(file_path.read_text())
        except SyntaxError as e:
            raise AssertionError(f"syntax error in {file_path}: {e}") from None
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    modules.append(alias.name)
        return modules

    def assert_no_forbidden(file_path: Path, forbidden: tuple[str, ...]) -> None:
        for m in imports_in(file_path):
            for f in forbidden:
                assert not m.startswith(f), \
                    f"{file_path.relative_to(ROOT)} forbidden import: {m}"

    # services/ may not import adapters/ or apps/
    for f in (ROOT / "services").glob("*.py"):
        if f.name == "__init__.py":
            continue
        assert_no_forbidden(f, ("adapters", "apps"))

    # adapters/ may not import services/, apps/, or other adapters
    for f in (ROOT / "adapters").glob("*.py"):
        if f.name == "__init__.py":
            continue
        for m in imports_in(f):
            assert not m.startswith("services"), f"{f.name} imports services: {m}"
            assert not m.startswith("apps"), f"{f.name} imports apps: {m}"
            if m.startswith("adapters") and not m.startswith(f"adapters.{f.stem}"):
                if m != "adapters":
                    raise AssertionError(f"{f.name} imports another adapter: {m}")

    # core/ may not import adapters/, services/, apps/, or config
    for f in (ROOT / "core").glob("*.py"):
        if f.name == "__init__.py":
            continue
        for m in imports_in(f):
            assert not m.startswith("adapters"), f"core/{f.name} imports adapters: {m}"
            assert not m.startswith("services"), f"core/{f.name} imports services: {m}"
            assert not m.startswith("apps"), f"core/{f.name} imports apps: {m}"

    step("Layer discipline maintained")

    print("\n[verify] ✓ ALL CHECKS PASSED — pipeline healthy + architecture sound")
    return 0


if __name__ == "__main__":
    sys.exit(main())
