#!/usr/bin/env python3
"""Time and memory per matrix of `sto-dft-matrices --serve` on a GPU.

    python measure_serve.py PROGRAM RESULT.h5 [RESULT.h5 ...] [--large N] [--grid medium]

The result files come from `qe-sto-integrals run --long-range 0.3`. One process builds matrices for

1. every molecule and functional: the first matrix (with loading) and the mean of the following ones;
2. a molecule taken off the GPU and loaded again, from main memory and from disk;
3. all molecules in turn, with room for all but one of them;
4. with --large, a molecule of about N functions whose integrals exceed the GPU's memory. Its integrals are made
   up (only time, memory and agreement between two memory limits are looked at).

Prints one JSON object per measurement. Needs numpy, h5py and nvidia-smi.
"""

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import h5py
import numpy as np

FUNCTIONALS = ("pbe", "pbe0", "b3lyp", "r2scan", "wb97m-v")
SECONDS = ("load_seconds", "exchange_seconds", "grid_seconds", "request_seconds")


class Server:
    def __init__(self, program, *options):
        self.process = subprocess.Popen([program, "--serve", *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True)

    def __call__(self, command, **fields):
        start = time.monotonic()
        self.process.stdin.write(json.dumps({"command": command, **fields}) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if not reply["ok"]:
            raise SystemExit(f"{command} {fields}: {reply['error']}")
        return reply | {"request_seconds": time.monotonic() - start}

    def close(self):
        self.process.stdin.close()
        assert self.process.wait() == 0


class PeakMemory:
    """Largest GPU memory in use (MiB) while the block runs, sampled."""

    def __enter__(self):
        self.mib, self.stop = 0, threading.Event()
        self.thread = threading.Thread(target=self.sample)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.is_set():
            query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]
            self.mib = max(self.mib, int(subprocess.run(query, capture_output=True, text=True, check=True).stdout))
            self.stop.wait(0.05)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def report(what, **values):
    print(json.dumps({"what": what} | {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()}), flush=True)


def forget(path):
    """Take a file out of the operating system's cache."""
    with open(path, "rb") as f:
        os.fdatasync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def make_large(template, target, path):
    """Copies of the template's molecule side by side, cut at `target` functions, with made-up integrals."""
    with h5py.File(template) as f:
        z, r = f["geometry/Z"][...], f["geometry/coordinates"][...]
        basis = {k: f[f"basis/{k}"][...] for k in ("atom", "n", "l", "m", "zeta")}
    copies = -(-target // len(basis["n"]))
    shift = np.array([0.0, 0.0, np.ptp(r[:, 2]) + 6.0])
    atom = np.concatenate([basis["atom"] + c * len(z) for c in range(copies)])
    keep = atom < next(a for a in range(copies * len(z) + 1) if np.count_nonzero(atom < a) >= target)
    n = int(np.count_nonzero(keep))
    atoms = int(atom[keep].max()) + 1
    pairs = n * (n + 1) // 2
    size = pairs * (pairs + 1) // 2
    with h5py.File(path, "w") as f:
        f["geometry/Z"] = np.tile(z, copies)[:atoms]
        f["geometry/coordinates"] = np.concatenate([r + c * shift for c in range(copies)])[:atoms]
        f["basis/atom"] = atom[keep]
        for k in ("n", "l", "m", "zeta"):
            f[f"basis/{k}"] = np.tile(basis[k], copies)[keep]
        block = np.random.default_rng(1).normal(scale=1e-3, size=(1 << 20) + 7)
        for name in ("eri", "eri_lr"):
            d = f.create_dataset(name, shape=(size,), dtype="f8", chunks=(min(size, 1 << 20),))
            for i in range(0, size, 1 << 20):
                count = min(1 << 20, size - i)
                d[i:i + count] = np.roll(block, i >> 20)[:count]
            d.attrs["omega"] = 0.3
    return n, 2 * 8 * size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--large", type=int)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--grid", default="medium")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=args.results[0].parent) as tmp:
        tmp = Path(tmp)
        out = str(tmp / "out.h5")
        names = {p.stem: p for p in args.results}

        server = Server(args.program)
        bytes_needed = {}
        for name, path in names.items():
            server("open", molecule=name, result=str(path))
            server("starting_density", molecule=name, output=str(tmp / f"{name}.h5"))
        for name in names:
            job = {"molecule": name, "density": str(tmp / f"{name}.h5"), "output": out}
            for functional in FUNCTIONALS:
                with PeakMemory() as peak:
                    first = server("build", grid=args.grid, functional=functional, **job)
                    rest = [server("build", grid=args.grid, functional=functional, **job) for _ in range(args.steps)]
                report("steps", molecule=name, functional=functional, first_load=first["load_seconds"],
                       **{k: float(np.mean([r[k] for r in rest])) for k in SECONDS},
                       device_gb=rest[-1]["device_bytes"] / 1e9, peak_gb=peak.mib * 2**20 / 1e9,
                       integrals_on_device=rest[-1]["integrals_on_device"], energy_xc=rest[-1]["energy_xc"])
            bytes_needed[name] = rest[-1]["device_bytes"]
            for source in ("main memory", "main memory", "disk"):
                if source == "disk":
                    forget(names[name])
                server("release")
                again = server("build", grid=args.grid, functional="wb97m-v", **job)
                report("reload", molecule=name, source=source, load_seconds=again["load_seconds"],
                       device_gb=again["device_bytes"] / 1e9)
        report("released", **{k: v for k, v in server("release").items() if k.startswith("device")})
        server.close()

        if len(names) > 1:
            limit = (sum(bytes_needed.values()) - 0.5 * min(bytes_needed.values())) / 1e9
            server = Server(args.program, "--gpu-memory-gb", str(limit))
            for name, path in names.items():
                server("open", molecule=name, result=str(path))
            for turn in range(3):
                for name in names:
                    r = server("build", grid=args.grid, molecule=name, functional="wb97m-v",
                               density=str(tmp / f"{name}.h5"), output=out)
                    report("turns", limit_gb=limit, turn=turn, molecule=name, load_seconds=r["load_seconds"],
                           build_seconds=r["exchange_seconds"] + r["grid_seconds"],
                           total_device_gb=server("status")["device_bytes"] / 1e9)
            server.close()

        if args.large:
            path = tmp / "large.h5"
            start = time.monotonic()
            n, size = make_large(args.results[0], args.large, path)
            report("large file", functions=n, integrals_gb=size / 1e9, seconds=time.monotonic() - start)
            density = np.eye(n) + 0.01 / (1.0 + np.abs(np.subtract.outer(np.arange(n), np.arange(n))))
            with h5py.File(tmp / "large_density.h5", "w") as f:
                f["density"] = density
            matrices = []
            for options in ((), ("--gpu-memory-gb", "20")):
                server = Server(args.program, *options)
                server("open", molecule="large", result=str(path))
                for functional in ("pbe0", "wb97m-v"):
                    with PeakMemory() as peak:
                        r = [server("build", grid=args.grid, molecule="large", functional=functional,
                                    density=str(tmp / "large_density.h5"), output=out)
                             for _ in range(3)]
                    report("large", options=" ".join(options), functional=functional, first_load=r[0]["load_seconds"],
                           integrals_on_device=r[-1]["integrals_on_device"], **{k: r[-1][k] for k in SECONDS},
                           device_gb=r[-1]["device_bytes"] / 1e9, peak_gb=peak.mib * 2**20 / 1e9)
                    with h5py.File(out) as f:
                        matrices.append(f["veff"][...])
                server.close()
            for i, functional in enumerate(("pbe0", "wb97m-v")):
                report("large, two limits", functional=functional, largest_element=float(np.abs(matrices[i]).max()),
                       difference=float(f"{np.abs(matrices[i] - matrices[i + 2]).max():.3g}") * 1e12, unit="1e-12")


if __name__ == "__main__":
    main()
