#!/usr/bin/env python3
"""gto-eri(-gpu) against exact one-centre values for n - l up to 4 (mpmath, 40 digits).

    check_high_n.py <gto-eri or gto-eri-gpu binary> [--gpu]

Dataset v2 had only n - l <= 2; this checks the Gaussian expansion of r^(n-1-l) e^(-zeta r) for
n - l = 3 and 4 before v3 relies on it. Exits 1 if any value is off by more than 1e-12.

One centre, real harmonics with m = 0 (z-type), so the angular factor is a Gaunt product:
  (a b | c d) = sum_k  <la 0|k 0|lb 0>-type coefficients * R^k.
We use cases whose angular factor is simple and exact:
  (s s | s s)                    = R^0
  (pz pz | s s)                  = R^0
  (pz s | pz s)                  = R^1 / 3
  (dz2 dz2 | s s)                = R^0
  (dz2 s | dz2 s)                = R^2 / 5
  (fz3 s | fz3 s)                = R^3 / 7
  (fz3 fz3 | s s)                = R^0
"""
import json, subprocess, sys, random, tempfile
import mpmath as mp
mp.mp.dps = 40

def N(n, z):
    return (2*z)**(n+mp.mpf(1)/2) / mp.sqrt(mp.factorial(2*n))

def Rk(k, fa, fb, fc, fd):
    (na, za), (nb, zb), (nc, zc), (nd, zd) = fa, fb, fc, fd
    n1, z1 = na + nb, za + zb   # rho1(r) = r^(n1-2) e^(-z1 r), times r^2 dr -> r^n1
    n2, z2 = nc + nd, zc + zd
    c = N(na, za)*N(nb, zb)*N(nc, zc)*N(nd, zd)
    # inner(r1) = int_0^r1 r2^(n2+k) e^(-z2 r2) dr2 / r1^(k+1) + r1^k int_r1^inf r2^(n2-k-1) e^(-z2 r2) dr2
    def inner(r1):
        a = mp.gammainc(n2 + k + 1, 0, z2*r1) / z2**(n2 + k + 1) / r1**(k + 1)
        b = r1**k * mp.gammainc(n2 - k, z2*r1, mp.inf) / z2**(n2 - k)
        return a + b
    f = lambda r: r**n1 * mp.exp(-z1*r) * inner(r)
    scale = 1 / z1
    pts = [0] + [scale * t for t in (0.5, 1, 2, 4, 8, 16, 32, 64)] + [mp.inf]
    return c * mp.quad(f, pts)

CASES = [  # (label, l and n per function, k, angular factor)
    ("ss|ss", [(0,), (0,), (0,), (0,)], 0, 1),
    ("pz pz|s s", [(1,), (1,), (0,), (0,)], 0, 1),
    ("pz s|pz s", [(1,), (0,), (1,), (0,)], 1, mp.mpf(1)/3),
    ("dz2 dz2|s s", [(2,), (2,), (0,), (0,)], 0, 1),
    ("dz2 s|dz2 s", [(2,), (0,), (2,), (0,)], 2, mp.mpf(1)/5),
    ("fz3 fz3|s s", [(3,), (3,), (0,), (0,)], 0, 1),
    ("fz3 s|fz3 s", [(3,), (0,), (3,), (0,)], 3, mp.mpf(1)/7),
]

def main():
    rng = random.Random(7)
    binary = sys.argv[1]
    rows, ints = [], []
    zetas = [0.45, 0.8, 1.5, 3.0, 8.0, 20.0, 50.0]
    for label, ls, k, ang in CASES:
        for trial in range(10):
            fns, rad = [], []
            for (l,) in ls:
                nl = rng.choice([1, 2, 3, 4])           # n - l
                n = l + nl
                z = rng.choice(zetas)
                fns.append({"n": n, "l": l, "m": 0, "zeta": z, "center": [0.0, 0.0, 0.0]})
                rad.append((n, mp.mpf(z)))
            # pairing: (a b | c d) -> R^k(a,b;c,d) for the cases above (exchange cases put the
            # partners in the same bra/ket, which is what R^k's pairing means here)
            exact = ang * Rk(k, rad[0], rad[1], rad[2], rad[3])
            rows.append((label, fns, exact))
            ints.append({"label": f"{label}#{trial}", "functions": fns})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"integrals": ints}, f)
    cmd = [binary, "request", f.name] if "--gpu" in sys.argv else [binary, f.name]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    res = json.loads(out.stdout)["results"]
    worst, worst_rel = 0.0, 0.0
    for (label, fns, exact), r in zip(rows, res):
        v = r["value"]
        err = abs(v - float(exact))
        rel = err / abs(float(exact))
        worst = max(worst, err); worst_rel = max(worst_rel, rel)
        nl = [f["n"] - f["l"] for f in fns]
        if err > 1e-12 or r.get("status") not in (None, "ok", "converged"):
            print(f"{label:14s} n-l={nl} zeta={[f['zeta'] for f in fns]} exact={float(exact):.15e} gto={v:.15e} err={err:.1e} {r.get('status')}")
    print(f"{len(rows)} integrals; worst abs {worst:.2e}, worst rel {worst_rel:.2e}")
    print("max n-l used:", max(f["n"] - f["l"] for _, fns, _ in rows for f in fns))
    return 1 if worst > 1e-12 else 0


raise SystemExit(main())
