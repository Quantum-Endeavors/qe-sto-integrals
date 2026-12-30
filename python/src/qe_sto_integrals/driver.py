"""``qe-sto-integrals``: one command, one result file.

    qe-sto-integrals check input.json                 validate; print N, sizes and options (JSON)
    qe-sto-integrals plan input.json [-o plan.json]   the plan document ft_eri reads
    qe-sto-integrals run input.json -o result.h5      compute everything into one HDF5 file
        [--long-range OMEGA]                          also the erf(OMEGA r12)/r12 ERIs (range-separated DFT)
        [--no-eri]                                    without ERIs, for functionals without exact exchange
        [--x2c]                                       also the scalar relativistic (X2C) Hamiltonian
        [--accuracy geometry-step]                    faster ERIs for the steps of a geometry optimization
    qe-sto-integrals validate result.h5               recompute sampled blocks with gto-eri-gpu
    qe-sto-integrals selftest [--full]                check this machine: GPU unit tests, the bundled
                                                      examples run and validated, determinism

Exit status: 0 ok; 2 invalid input or usage; 3 no usable CUDA GPU; 4 out of GPU or host memory;
5 engine failure; 6 validation found a difference above tolerance; 130/143 interrupted.
Progress goes to stderr as ``progress: ...`` lines; stdout carries one JSON summary.

Programs are found through ``STO_CORE_MATRICES_BINARY``, ``FT_ERI_BINARY`` and
``GTO_ERI_GPU_BINARY``, else on PATH; data files (Legendre coefficients, Taylor-tail tables)
through ``QE_STO_DATA_DIR`` (default: ``data/`` of the source tree, then
``/opt/qe-sto-integrals/data``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gzip
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import __version__
from .envelope import ENVELOPE, HEAVY_ATOM_ENVELOPE, InputError, Problem, parse, validate
from .options import auto_options, check_omega, ft_eri_flags, geometry_step_options, legendre_file_name, long_range_options, x2c_options
from .planner import n_slots, plan

EXIT_OK, EXIT_INPUT, EXIT_NO_GPU, EXIT_MEMORY, EXIT_ENGINE, EXIT_MISMATCH = 0, 2, 3, 4, 5, 6


class EngineError(RuntimeError):
    def __init__(self, message: str, code: int = EXIT_ENGINE):
        super().__init__(message)
        self.code = code


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ---- locating programs and data ----------------------------------------------------------------

def _binary(env: str, name: str) -> str:
    path = os.environ.get(env) or shutil.which(name)
    if not path:
        raise EngineError(f"cannot find {name} (set {env} or put it on PATH)")
    return path


def _data_dir() -> Path:
    candidates = [os.environ.get("QE_STO_DATA_DIR"), Path(__file__).resolve().parents[3] / "data",
                  "/opt/qe-sto-integrals/data"]
    for c in candidates:
        if c and (Path(c) / "legendre").is_dir():
            return Path(c)
    raise EngineError("cannot find the data directory (set QE_STO_DATA_DIR)")


def _tail_tables(data: Path, work: Path) -> Path:
    raw = data / "taylor-tail" / "tail_tables_v1.bin"
    if raw.is_file():
        return raw
    packed = raw.with_suffix(".bin.gz")
    if not packed.is_file():
        raise EngineError(f"missing {raw} and {packed}")
    out = work / raw.name
    with gzip.open(packed, "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return out


# ---- running a program -------------------------------------------------------------------------

_CURRENT: list[subprocess.Popen] = []


def _on_signal(signum, _frame) -> None:
    for proc in _CURRENT:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(signal.SIGTERM)
    raise KeyboardInterrupt(signum)


def _classify(stderr_tail: str, returncode: int, program: str) -> EngineError:
    text = stderr_tail.lower()
    no_gpu = ("no cuda" in text or "cuda driver" in text or "no kernel image" in text
              or "cudaerrornodevice" in text or "no cuda-capable device" in text)
    if (returncode == 3 and "core-matrices" in program) or no_gpu:
        return EngineError(f"{program}: no usable CUDA GPU\n{stderr_tail}", EXIT_NO_GPU)
    if "out of memory" in text or "do not fit" in text or "bad_alloc" in text:
        return EngineError(f"{program}: out of memory\n{stderr_tail}", EXIT_MEMORY)
    return EngineError(f"{program} failed (exit {returncode})\n{stderr_tail}")


def _run(cmd: list[str], *, stage: str) -> str:
    """Run a program; relay its progress lines; return stdout."""
    _log(f"progress: stage={stage} started")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    _CURRENT.append(proc)
    tail: list[str] = []
    try:
        assert proc.stderr is not None and proc.stdout is not None
        for line in proc.stderr:
            line = line.rstrip()
            if line.startswith("progress:"):
                _log(f"progress: stage={stage} {line[len('progress:'):].strip()}")
            else:
                tail = (tail + [line])[-40:]
        stdout = proc.stdout.read()
        proc.wait()
    finally:
        _CURRENT.remove(proc)
    if proc.returncode != 0:
        raise _classify("\n".join(tail), proc.returncode, Path(cmd[0]).name)
    _log(f"progress: stage={stage} done")
    return stdout


def _report_lines(stdout: str) -> dict[str, dict[str, str]]:
    """``ONE_CENTRE``/``TWO_CENTRE``/``THREE_CENTRE`` report lines -> {name: {key: value}}."""
    out: dict[str, dict[str, str]] = {}
    for line in stdout.splitlines():
        head, _, rest = line.partition(" ")
        if head in ("ONE_CENTRE", "TWO_CENTRE", "THREE_CENTRE"):
            out[head.lower()] = dict(kv.split("=", 1) for kv in rest.split() if "=" in kv)
    return out


#: The exact passes in the order ft_eri applies them.
EXACT_PASSES = ("one_centre", "two_centre", "three_centre")


def _ms(report: dict[str, str], *keys: str) -> float:
    return sum(float(report.get(k, 0) or 0) for k in keys) / 1000.0


def exact_pass_timing(reports: dict[str, dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Per exact pass: ``mode``, ``entries`` (ERIs it overwrote with exact values), ``seconds``
    (its own compute time) and ``added_seconds`` (how much it lengthened the ERI step). The two-
    and three-centre passes run in the background while the contraction runs, so only their wait
    (and the two-centre patching) adds wall time; the one-centre pass runs inline."""
    out: dict[str, dict[str, Any]] = {}
    for name in EXACT_PASSES:
        r = reports.get(name)
        if r is None:
            continue
        if name == "one_centre":
            seconds = added = _ms(r, "evaluate_ms", "apply_ms")
        elif name == "two_centre":
            seconds, added = _ms(r, "evaluate_ms"), _ms(r, "wait_ms", "apply_ms")
        else:
            seconds, added = _ms(r, "evaluate_ms"), _ms(r, "wait_ms")
        out[name] = {"mode": r.get("mode", "exact"), "entries": int(r.get("count", 0) or 0),
                     "seconds": round(seconds, 3), "added_seconds": round(added, 3)}
    return out


# ---- commands ----------------------------------------------------------------------------------

def _load(path: str) -> Any:
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError([]) from exc


def _summary(document: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    n = document["n_basis_functions"]
    return {
        "n_atoms": len(document["centers"]),
        "n_basis_functions": n,
        "n_unique_eris": n_slots(n),
        "eri_bytes": 8 * n_slots(n) * (("eri" in options) + ("long_range" in options)),
        "options": options,
        "engine_version": __version__,
    }


def _envelope(args) -> dict[str, Any]:
    """Heavy atoms only with the relativistic matrices."""
    return HEAVY_ATOM_ENVELOPE if args.x2c else ENVELOPE


def _options(document: dict[str, Any], long_range: float | None, accuracy: str = "full", *,
             x2c: bool = False, no_eri: bool = False) -> dict[str, Any]:
    options = auto_options(document)
    if long_range is not None:
        options["long_range"] = long_range_options(long_range, document)
    if x2c:
        options = x2c_options(options)
    if no_eri:
        return {"core": options["core"]}
    return geometry_step_options(options) if accuracy == "geometry-step" else options


def _omega(text: str) -> float:
    try:
        check_omega(float(text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return float(text)


def cmd_check(args) -> int:
    document_in = _load(args.input)
    envelope = _envelope(args)
    problems = validate(document_in, envelope)
    if problems:
        print(json.dumps({"ok": False, "problems": [p.to_json() for p in problems]}, indent=2))
        return EXIT_INPUT
    doc = plan(parse(document_in, envelope)).document()
    options = _options(doc, args.long_range, args.accuracy, x2c=args.x2c, no_eri=args.no_eri)
    print(json.dumps({"ok": True, **_summary(doc, options)}, indent=2))
    return EXIT_OK


def cmd_plan(args) -> int:
    doc = plan(parse(_load(args.input))).document()
    options = _options(doc, args.long_range, args.accuracy)
    doc["options"] = (options["long_range"] if args.long_range is not None else options)["eri"]
    text = json.dumps(doc, indent=1)
    if args.output:
        Path(args.output).write_text(text)
    else:
        print(text)
    return EXIT_OK


def cmd_run(args) -> int:
    raw = Path(args.input).read_bytes() if args.input != "-" else sys.stdin.buffer.read()
    document_in = json.loads(raw)
    doc = plan(parse(document_in, _envelope(args))).document()
    options = _options(doc, args.long_range, args.accuracy, x2c=args.x2c, no_eri=args.no_eri)
    core_bin = _binary("STO_CORE_MATRICES_BINARY", "sto-build-core-matrices")
    eri_bin = "" if args.no_eri else _binary("FT_ERI_BINARY", "ft_eri")
    data = _data_dir()
    from .result import partial_path, write_result  # numpy/h5py only when needed

    output = Path(args.output)
    work_root = Path(args.work_dir) if args.work_dir else output.parent
    work_root.mkdir(parents=True, exist_ok=True)  # mkdtemp needs it; a missing one was an uncaught exit 1
    work = Path(tempfile.mkdtemp(prefix=".qe-sto-", dir=work_root))
    partial = partial_path(output)  # ft_eri writes the ERIs into it, the rest follows
    partial.unlink(missing_ok=True)
    timing: dict[str, Any] = {}
    t_start = time.monotonic()
    try:
        core_plan = work / "core_plan.json"
        core_plan.write_text(json.dumps({**doc, "options": options["core"]}))

        t0 = time.monotonic()
        _run([core_bin, str(core_plan), str(work / "core.h5")], stage="core")
        timing["core_seconds"] = time.monotonic() - t0

        def run_eri(step: dict[str, Any], stage: str) -> str:
            eri_plan = work / f"{stage}_plan.json"
            eri_plan.write_text(json.dumps({**doc, "options": step["eri"]}))
            coefficients = data / "legendre" / legendre_file_name(step["eri"]["lmax"])
            if not coefficients.is_file():
                raise EngineError(f"missing {coefficients}")
            tables = str(_tail_tables(data, work)) if step["tail"] == "taylor_model" else None
            return _run([eri_bin, str(eri_plan), "-c", str(coefficients), "-o", str(work / f"{stage}.h5"), "--progress",
                         "--values-into", f"{partial}:{stage}", *ft_eri_flags(step, tables)], stage=stage)

        reports: dict[str, dict[str, str]] = {}
        passes: dict[str, dict[str, Any]] = {}
        if not args.no_eri:
            t0 = time.monotonic()
            stdout = run_eri(options, "eri")
            timing["eri_seconds"] = time.monotonic() - t0
            reports = _report_lines(stdout)
            # ft_eri's device-memory breakdown and setup line, kept for the record (paper: memory residency)
            timing["eri_report"] = [ln.strip() for ln in stdout.splitlines() if ln.startswith(("memory", "setup"))]
            passes = exact_pass_timing(reports)
            timing["eri_contraction_seconds"] = max(
                0.0, timing["eri_seconds"] - sum(p["added_seconds"] for p in passes.values()))

        if args.long_range is not None:
            t0 = time.monotonic()
            run_eri(options["long_range"], "eri_lr")
            timing["eri_lr_seconds"] = time.monotonic() - t0

        t0 = time.monotonic()

        meta = {
            "engine_version": __version__,
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "options_json": options,
            "exact_reports_json": reports,
        }
        write_result(output, document=doc, core_path=work / "core.h5", eri_path=None if args.no_eri else work / "eri.h5",
                     meta=meta, x2c=args.x2c,
                     long_range=None if args.long_range is None else (args.long_range, work / "eri_lr.h5"))
        timing["write_seconds"] = time.monotonic() - t0
        timing["total_seconds"] = time.monotonic() - t_start
        timing["exact_passes"] = passes
        import h5py

        with h5py.File(output, "r+") as f:
            f["meta"].attrs["timing_json"] = json.dumps(timing)
    finally:
        partial.unlink(missing_ok=True)  # renamed by now, unless something failed
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        else:
            _log(f"work files kept in {work}")
    print(json.dumps({"ok": True, "output": str(output), **_summary(doc, options), "timing": timing}, indent=2))
    return EXIT_OK


def cmd_validate(args) -> int:
    import h5py
    import numpy as np

    from .result import eri_positions

    gto_bin = _binary("GTO_ERI_GPU_BINARY", "gto-eri-gpu")
    with h5py.File(args.result, "r") as f:
        if "eri" not in f:
            raise InputError([Problem("NO_ERIS", "The result file holds no ERIs to validate.", "Run without --no-eri.")])
        basis = {k: f["basis"][k][...] for k in ("atom", "n", "l", "m", "zeta")}
        centers = [{"center_id": i, "element": int(z), "coordinates": [float(c) for c in xyz]}
                   for i, (z, xyz) in enumerate(zip(f["geometry/Z"][...], f["geometry/coordinates"][...], strict=True))]
        omega_lr = float(f["eri_lr"].attrs["omega"]) if "eri_lr" in f else None
    n = len(basis["n"])
    orbitals = [{"orbital_index": i, "center_id": int(basis["atom"][i]), "n": int(basis["n"][i]), "l": int(basis["l"][i]),
                 "m": int(basis["m"][i]), "zeta": float(basis["zeta"][i])} for i in range(n)]
    shell_first = [i for i in range(n) if basis["m"][i] == -basis["l"][i]]
    shell_of = np.searchsorted(shell_first, np.arange(n), side="right") - 1
    def compare(dataset: str, omega: float, min_centres: int) -> dict[str, Any] | None:
        """Random blocks of ``dataset`` against gto-eri-gpu; None if no quartet spans enough centres."""
        rng = np.random.default_rng(args.seed)
        chosen: set[tuple[int, ...]] = set()
        for _ in range(100 * args.blocks):
            if len(chosen) >= args.blocks:
                break
            q = rng.integers(0, n, size=4)
            if len(set(basis["atom"][q].tolist())) >= min_centres:
                chosen.add(tuple(int(shell_of[i]) for i in q))
        if not chosen:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            plan_path, quartets_path, out_path = Path(tmp, "plan.json"), Path(tmp, "q.json"), Path(tmp, "out.json")
            plan_path.write_text(json.dumps({"centers": centers, "orbitals": orbitals}))
            quartets_path.write_text(json.dumps({"shell_quartets": sorted(chosen)}))
            try:
                _run([gto_bin, "blocks", str(plan_path), str(quartets_path), "-o", str(out_path),
                      *(["--omega", repr(omega)] if omega > 0 else [])], stage="validate")
            except EngineError as exc:
                if exc.code != EXIT_ENGINE or not out_path.exists():
                    raise
            reference = json.loads(out_path.read_text())
        quartets, ref_values = [], []
        for block in reference["blocks"]:
            fa, fb, fc, fd = block["first_orbitals"]
            la, lb, lc, ld = block["l"]
            idx = 0
            for i in range(2 * la + 1):
                for j in range(2 * lb + 1):
                    for k in range(2 * lc + 1):
                        for m in range(2 * ld + 1):
                            quartets.append((fa + i, fb + j, fc + k, fd + m))
                            ref_values.append(block["values"][idx])
                            idx += 1
        pos = eri_positions(np.array(quartets))
        unique, inverse = np.unique(pos, return_inverse=True)
        with h5py.File(args.result, "r") as f:
            ours = np.asarray(f[dataset][unique])[inverse]
        ref = np.asarray(ref_values)
        diff = np.abs(ours - ref)
        allowed = np.maximum(args.abs_tol, args.rel_tol * np.abs(ref))
        worst = int(np.argmax(diff))
        return {
            "ok": bool(np.all(diff <= allowed)),
            "blocks": len(reference["blocks"]),
            "not_converged_blocks": reference.get("not_converged", 0),
            "entries": int(len(ref)),
            "max_abs_diff": float(diff.max()),
            "worst_entry": {"ijkl": list(quartets[worst]), "result": float(ours[worst]), "reference": float(ref[worst])},
            "tolerance": {"abs": args.abs_tol, "rel": args.rel_tol},
        }

    report = compare("eri", 0.0, args.min_centres) or {
        "ok": True, "blocks": 0, "note": "no quartet with enough distinct centres"}
    if omega_lr is not None:
        # No exact pass covers these, so one- and two-centre blocks are checked too.
        report["long_range"] = {"omega": omega_lr, **(compare("eri_lr", omega_lr, 1) or {})}
        report["ok"] = report["ok"] and report["long_range"]["ok"]
    print(json.dumps(report, indent=2))
    return EXIT_OK if report["ok"] else EXIT_MISMATCH


# ---- selftest ----------------------------------------------------------------------------------

#: Examples run by ``selftest``; ``--full`` adds the large one (N = 260, 4.3 GiB of ERIs).
SELFTEST_EXAMPLES = ("water_dzp", "water_tight_core_diffuse_f", "cacl2", "carbon_atom_dzp")
SELFTEST_FULL_EXAMPLES = ("caffeine_dzp",)
#: Every example also computes and checks the long-range ERIs, at wB97M-V's omega.
SELFTEST_OMEGA = 0.3


def _prefix() -> Path:
    """Install prefix: the directory above the one holding ft_eri."""
    return Path(_binary("FT_ERI_BINARY", "ft_eri")).resolve().parent.parent


def _find(env: str, *candidates: Path) -> Path | None:
    if os.environ.get(env):
        return Path(os.environ[env])
    return next((c for c in candidates if c.exists()), None)


def _gpu_info() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []


def _self(*args: str, timeout: float) -> tuple[int, dict[str, Any], float]:
    """Run this program as a child; return (exit code, its JSON summary, seconds)."""
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, "-m", "qe_sto_integrals.driver", *args],
                          capture_output=True, text=True, timeout=timeout)
    try:
        summary = json.loads(proc.stdout)
    except json.JSONDecodeError:
        summary = {"stderr": proc.stderr.strip().splitlines()[-5:]}
    if proc.returncode != 0 and "stderr" not in summary:
        summary["stderr"] = proc.stderr.strip().splitlines()[-5:]
    return proc.returncode, summary, time.monotonic() - t0


def cmd_selftest(args) -> int:
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool | None, seconds: float, **detail: Any) -> None:
        checks.append({"name": name, "ok": ok, "seconds": round(seconds, 2), **detail})
        _log(f"progress: stage=selftest {name} {'ok' if ok else 'skipped' if ok is None else 'FAILED'}")

    gpus = _gpu_info()
    if not gpus:
        print(json.dumps({"ok": False, "error": "no CUDA GPU visible (nvidia-smi failed)",
                          "exit_code": EXIT_NO_GPU}, indent=2))
        return EXIT_NO_GPU
    prefix = _prefix()
    source = Path(__file__).resolve().parents[3]

    # 1. The GPU unit tests installed with the programs.
    manifest_path = _find("QE_STO_SELFTEST_MANIFEST", prefix / "share/qe-sto-integrals/selftest/manifest.json")
    if manifest_path is None:
        record("unit_tests", None, 0, note="no selftest manifest installed (a build without them)")
    else:
        manifest = json.loads(manifest_path.read_text())
        libexec, data = prefix / manifest["libexec"], manifest_path.parent
        for test in manifest["tests"]:
            cmd = [str(libexec / test["program"]), *(a.replace("@SELFTEST@", str(data)) for a in test["args"])]
            t0 = time.monotonic()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                lines = (proc.stdout + proc.stderr).strip().splitlines()
                # every line reporting a failure (up to 50), then the last lines for context
                fails = [x for x in lines if "FAIL" in x.upper() or "ERROR" in x.upper()][:50]
                rc, tail = proc.returncode, fails + [x for x in lines[-5:] if x not in fails]
            except subprocess.TimeoutExpired:
                rc, tail = -1, ["timed out"]
            if rc == 77:
                record(test["name"], None, time.monotonic() - t0, note="skipped by the test (no device)")
            else:
                record(test["name"], rc == 0, time.monotonic() - t0, **({} if rc == 0 else {"exit": rc, "output": tail}))

    # 2. The bundled examples: run, then compare sampled blocks with gto-eri-gpu.
    examples_dir = _find("QE_STO_EXAMPLES_DIR", prefix / "share/qe-sto-integrals/examples", source / "examples")
    names = SELFTEST_EXAMPLES + (SELFTEST_FULL_EXAMPLES if args.full else ())
    if args.work_dir:
        Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="qe-sto-selftest-", dir=args.work_dir))
    try:
        for name in names:
            src = examples_dir / f"{name}.json" if examples_dir else None
            if src is None or not src.is_file():
                record(f"example.{name}", None, 0, note="example not installed")
                continue
            out = work / f"{name}.h5"
            rc, summary, seconds = _self("run", str(src), "-o", str(out), "--long-range", str(SELFTEST_OMEGA),
                                         timeout=args.timeout)
            if rc != 0:
                record(f"run.{name}", False, seconds, exit=rc, detail=summary)
                continue
            record(f"run.{name}", True, seconds, n_basis_functions=summary.get("n_basis_functions"),
                   timing=summary.get("timing"))
            # 3-/4-centre blocks, except where the example has fewer atoms (a single atom: one-centre)
            centres = str(min(3, int(summary.get("n_atoms", 3))))
            rc, summary, seconds = _self("validate", str(out), "--blocks", str(args.blocks), "--min-centres", centres,
                                         timeout=args.timeout)
            record(f"validate.{name}", rc == 0, seconds, entries=summary.get("entries"),
                   max_abs_diff=summary.get("max_abs_diff"),
                   long_range_max_abs_diff=summary.get("long_range", {}).get("max_abs_diff"), **({} if rc == 0 else {"exit": rc, "detail": summary}))

        # 3. Determinism: the first example again, bit for bit.
        first = work / f"{names[0]}.h5"
        if first.is_file():
            import h5py
            import numpy as np

            again = work / "again.h5"
            rc, summary, seconds = _self("run", str(examples_dir / f"{names[0]}.json"), "-o", str(again),
                                         "--long-range", str(SELFTEST_OMEGA), timeout=args.timeout)
            same = False
            if rc == 0:
                with h5py.File(first, "r") as a, h5py.File(again, "r") as b:
                    same = all(np.array_equal(a[k][...], b[k][...]) for k in ("eri", "eri_lr", "S", "T", "V", "dipole"))
            record("determinism", same, seconds, compared=f"{names[0]}: eri, eri_lr, S, T, V, dipole")
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            _log(f"selftest files kept in {work}")

    failed = [c["name"] for c in checks if c["ok"] is False]
    print(json.dumps({"ok": not failed, "engine_version": __version__, "gpus": gpus, "failed": failed,
                      "checks": checks}, indent=2))
    return EXIT_OK if not failed else EXIT_ENGINE


def _content_arguments(parser: argparse.ArgumentParser, action: str) -> None:
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--long-range", type=_omega, metavar="OMEGA",
                       help=f"also {action} the ERIs of erf(OMEGA r12)/r12 (0.1 to 0.5 bohr^-1), into /eri_lr")
    which.add_argument("--no-eri", action="store_true",
                       help="leave out the ERIs: sto-dft-matrices then takes the Coulomb part of pbe and r2scan from the density")
    parser.add_argument("--x2c", action="store_true",
                        help=f"also {action} the scalar relativistic (X2C) Hamiltonian, into /H_x2c; elements up to Rn")


def _accuracy_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--accuracy", choices=("full", "geometry-step"), default="full",
                        help="geometry-step: faster ERIs, with larger errors, for the steps of a geometry "
                             "optimization; compute the final geometry with full (the default)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qe-sto-integrals", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="validate an input and print what it would compute")
    p.add_argument("input")
    _content_arguments(p, "include")
    _accuracy_argument(p)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("plan", help="print the plan document (with the automatic ERI options)")
    p.add_argument("input")
    p.add_argument("-o", "--output")
    p.add_argument("--long-range", type=_omega, metavar="OMEGA",
                   help="print the plan of the erf(OMEGA r12)/r12 ERIs instead")
    _accuracy_argument(p)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("run", help="compute S, T, V, H, dipoles and all ERIs into one HDF5 file")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--work-dir", help="scratch directory (default: next to the output)")
    p.add_argument("--keep-work", action="store_true", help="keep the intermediate files")
    _content_arguments(p, "compute")
    _accuracy_argument(p)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("validate", help="recompute random 3-/4-centre blocks with gto-eri-gpu and compare")
    p.add_argument("result")
    p.add_argument("--blocks", type=int, default=20)
    p.add_argument("--min-centres", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--abs-tol", type=float, default=1e-10)
    p.add_argument("--rel-tol", type=float, default=1e-8)
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("selftest", help="check this machine: GPU unit tests, bundled examples, determinism")
    p.add_argument("--full", action="store_true", help="also run the large example (about 10 GB of RAM and disk)")
    p.add_argument("--blocks", type=int, default=40, help="blocks to validate per example")
    p.add_argument("--work-dir", help="scratch directory (default: the system temporary directory)")
    p.add_argument("--keep", action="store_true", help="keep the result files")
    p.add_argument("--timeout", type=float, default=3600, help="seconds allowed per step")
    p.set_defaults(func=cmd_selftest)
    args = parser.parse_args(argv)

    signal.signal(signal.SIGTERM, _on_signal)
    try:
        return args.func(args)
    except InputError as exc:
        problems = [p.to_json() for p in exc.problems] or [
            {"code": "INPUT_INVALID", "message": "The input is not valid JSON.", "fix": "Check the file."}]
        print(json.dumps({"ok": False, "problems": problems}, indent=2))
        return EXIT_INPUT
    except EngineError as exc:
        _log(f"qe-sto-integrals: {exc}")
        print(json.dumps({"ok": False, "error": str(exc).splitlines()[0], "exit_code": exc.code}))
        return exc.code
    except KeyboardInterrupt as exc:
        signum = exc.args[0] if exc.args and isinstance(exc.args[0], int) else signal.SIGINT
        _log("qe-sto-integrals: interrupted")
        return 128 + int(signum)


if __name__ == "__main__":
    sys.exit(main())
