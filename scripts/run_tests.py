"""Тесты без интернета: pytest, если установлен, иначе встроенный мини-раннер (parametrize + tmp_path).

    python scripts/run_tests.py            # все тесты
    python scripts/run_tests.py theme      # только тесты, в имени которых есть «theme»
"""
import importlib
import inspect
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
only = sys.argv[1:]

try:
    import pytest  # noqa: F401
    args = ["-q", str(ROOT / "tests")] + (["-k", " or ".join(only)] if only else [])
    sys.exit(pytest.main(args))
except ImportError:
    pass

pt = types.ModuleType("pytest")


class _Mark:
    def parametrize(self, name, values):
        def deco(f):
            f.__dict__.setdefault("_params", []).insert(0, (name, values))
            return f
        return deco


pt.mark = _Mark()
sys.modules["pytest"] = pt
import os  # noqa: E402
os.chdir(ROOT)
mod = importlib.import_module("tests.test_pipeline")
fails = 0
for name, f in list(vars(mod).items()):
    if not name.startswith("test_") or (only and not any(o in name for o in only)):
        continue
    combos = [{}]
    for pname, vals in f.__dict__.get("_params", []):
        combos = [dict(c, **{pname: v}) for c in combos for v in vals]
    t0, ok = time.time(), True
    for c in combos:
        kw = dict(c)
        if "tmp_path" in inspect.signature(f).parameters:
            kw["tmp_path"] = Path(tempfile.mkdtemp())
        try:
            f(**kw)
        except Exception:
            ok = False
            traceback.print_exc()
            break
    fails += not ok
    print("PASS" if ok else "FAIL", name, f"{time.time() - t0:.1f}s", flush=True)
print("провалов:", fails)
sys.exit(1 if fails else 0)
