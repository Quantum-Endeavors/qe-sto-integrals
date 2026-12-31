import json
import os
import stat
import time
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from qe_sto_integrals import driver
from qe_sto_integrals.envelope import BOHR_PER_ANGSTROM, parse, validate
from qe_sto_integrals.options import auto_options, ft_eri_flags, geometry_step_options, long_range_options
from qe_sto_integrals.planner import n_slots, pair_index, plan, slot_index
from qe_sto_integrals.result import eri_positions, read_eri, unpair

HERE = Path(__file__).parent
REPO = HERE.parents[1]

WATER = {
    "geometry": {"units": "bohr", "atoms": [
        {"element": "O", "x": 0, "y": 0, "z": 0.22},
        {"element": "H", "x": 0, "y": 1.43, "z": -0.89},
        {"element": 1, "x": 0, "y": -1.43, "z": -0.89}]},
    "basis": {"shells": {"O": [{"n": 2, "l": 1, "zeta": 1.3}, {"n": 1, "l": 0, "zeta": 7.66}, {"n": 2, "l": 0, "zeta": 2.2}],
                         "H": [{"n": 1, "l": 0, "zeta": 1.24}]}},
}


def codes(doc):
    return [p.code for p in validate(doc)]


# ---- planner -----------------------------------------------------------------------------------

def test_orbital_order_and_counts():
    doc = plan(parse(WATER)).document()
    assert doc["n_basis_functions"] == 7
    assert [(o["center_id"], o["n"], o["l"], o["m"]) for o in doc["orbitals"]] == [
        (0, 1, 0, 0), (0, 2, 0, 0), (0, 2, 1, -1), (0, 2, 1, 0), (0, 2, 1, 1), (1, 1, 0, 0), (2, 1, 0, 0)]
    assert doc["n_slots"] == n_slots(7) == 406


def test_slot_index_symmetry():
    for q in [(3, 1, 2, 0), (6, 6, 0, 0), (4, 2, 5, 1)]:
        i, j, k, l = q
        s = slot_index(i, j, k, l)
        for p in [(j, i, k, l), (i, j, l, k), (k, l, i, j), (l, k, j, i)]:
            assert slot_index(*p) == s
    assert slot_index(1, 0, 0, 0) == pair_index(1, 0)
    assert eri_positions(np.array([[3, 1, 2, 0]]))[0] == slot_index(3, 1, 2, 0)
    a, b = unpair(np.arange(10**6, 10**6 + 1000))
    assert np.all(a * (a + 1) // 2 + b == np.arange(10**6, 10**6 + 1000)) and np.all(b <= a)


# ---- envelope ----------------------------------------------------------------------------------

def test_valid_input_and_units():
    assert validate(WATER) == []
    ang = json.loads(json.dumps(WATER))
    ang["geometry"]["units"] = "angstrom"
    assert parse(ang)["geometry"][1]["y"] == pytest.approx(1.43 * BOHR_PER_ANGSTROM)


def test_xyz_string():
    doc = json.loads(json.dumps(WATER))
    doc["geometry"] = {"units": "angstrom", "xyz": "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"}
    assert validate(doc) == []
    assert [a["element"] for a in parse(doc)["geometry"]] == [8, 1, 1]


@pytest.mark.parametrize("mutate, code", [
    (lambda d: d["geometry"].pop("units"), "UNITS_MISSING"),
    (lambda d: d["geometry"].update(units="nm"), "UNITS_INVALID"),
    (lambda d: d["geometry"]["atoms"][0].update(element="Sc"), "ELEMENT_OUT_OF_RANGE"),
    (lambda d: d["geometry"]["atoms"][0].update(element="Xx"), "ELEMENT_UNKNOWN"),
    (lambda d: d["geometry"]["atoms"][1].update(y=0.1, z=0.3), "ATOMS_TOO_CLOSE"),
    (lambda d: d["basis"]["shells"]["O"].append({"n": 5, "l": 4, "zeta": 2.0}), "L_OUT_OF_RANGE"),
    (lambda d: d["basis"]["shells"]["O"].append({"n": 2, "l": 2, "zeta": 2.0}), "N_OUT_OF_RANGE"),
    (lambda d: d["basis"]["shells"]["O"].append({"n": 6, "l": 0, "zeta": 2.0}), "N_OUT_OF_RANGE"),
    (lambda d: d["basis"]["shells"]["H"].append({"n": 2, "l": 1, "zeta": 0.44}), "ZETA_OUT_OF_RANGE"),
    (lambda d: d["basis"]["shells"]["O"].append({"n": 1, "l": 0, "zeta": 50.01}), "ZETA_OUT_OF_RANGE"),
    (lambda d: d["basis"]["shells"]["O"].append({"n": 1, "l": 0, "zeta": 7.66}), "DUPLICATE_SHELL"),
    (lambda d: d["basis"]["shells"].pop("H"), "BASIS_MISSING_ELEMENT"),
    (lambda d: d.update(basis={"name": "MY-DZP-V2"}), "BASIS_NAME_UNSUPPORTED"),
])
def test_rejections(mutate, code):
    doc = json.loads(json.dumps(WATER))
    mutate(doc)
    found = validate(doc)
    assert code in [p.code for p in found]
    assert all(p.message and p.fix for p in found)


def test_zeta_message_names_element_and_shell():
    doc = json.loads(json.dumps(WATER))
    doc["basis"]["shells"]["H"] = [{"n": 1, "l": 0, "zeta": 0.38}]
    (problem,) = validate(doc)
    assert problem.message == "element H (1), shell 1s, zeta 0.38 < 0.45."


def test_envelope_edges_accepted():
    doc = json.loads(json.dumps(WATER))
    doc["basis"]["shells"]["O"] += [{"n": 1, "l": 0, "zeta": 50.0}, {"n": 4, "l": 3, "zeta": 0.45},
                                    {"n": 5, "l": 1, "zeta": 0.9}]
    assert validate(doc) == []


# ---- automatic options -------------------------------------------------------------------------

CASES = json.loads((HERE / "auto_options_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_auto_options_match_production_rules(case):
    got = auto_options(plan(parse(case["input"])).document())
    want = case["expected"]
    assert got["eri"] == want["eri"]
    assert (got["tail"], got["tail_nodes"], got["three_centre"]) == (want["tail"], want["tail_nodes"], want["three_centre"])
    assert got["one_centre"] == got["two_centre"] == "exact"


def test_ft_eri_flags():
    opts = auto_options(plan(parse(WATER)).document())
    assert ft_eri_flags(opts, "t.bin")[-2:] == ["--tail-model", "t.bin"]
    opts = {**opts, "tail": "rational_filon", "tail_nodes": 12}
    assert ft_eri_flags(opts, None)[-2:] == ["--tail-nodes", "12"]


@pytest.mark.parametrize("zeta", [5.7, 40.0])  # below and above the Taylor-model limit
def test_single_atom_runs_without_a_tail(zeta):
    """Regression: the Taylor-model tail needs two atoms, so every light single atom failed in ft_eri."""
    doc = {"geometry": {"units": "bohr", "atoms": [{"element": "C", "x": 0, "y": 0, "z": 0}]},
           "basis": {"shells": {"C": [{"n": 1, "l": 0, "zeta": zeta}, {"n": 2, "l": 1, "zeta": 1.6}]}}}
    opts = auto_options(plan(parse(doc)).document())
    assert (opts["tail"], opts["tail_nodes"], opts["one_centre"]) == ("none", 0, "exact")
    assert not any(flag.startswith("--tail") for flag in ft_eri_flags(opts, None))
    # two atoms keep the tail
    doc["geometry"]["atoms"].append({"element": "C", "x": 0, "y": 0, "z": 2.3})
    assert auto_options(plan(parse(doc)).document())["tail"] == ("taylor_model" if zeta < 24.8 else "rational_filon")


def test_single_atom_skips_the_three_centre_pass():
    """1.0.1 runs the (AA|BC) pass for f shells and zeta > 25; a single atom has no such entries."""
    doc = {"geometry": {"units": "bohr", "atoms": [{"element": "S", "x": 0, "y": 0, "z": 0}]},
           "basis": {"shells": {"S": [{"n": 1, "l": 0, "zeta": 30.0}, {"n": 4, "l": 3, "zeta": 2.0}]}}}
    opts = auto_options(plan(parse(doc)).document())
    assert (opts["tail"], opts["three_centre"]) == ("none", "off")
    doc["geometry"]["atoms"].append({"element": "S", "x": 0, "y": 0, "z": 3.5})
    assert auto_options(plan(parse(doc)).document())["three_centre"] == "exact"


def test_legendre_files_ship_for_every_auto_lmax():
    for lmax in (26, 34, 38):
        assert (REPO / "data" / "legendre" / f"legendre_coefficients_L{lmax}.h5").is_file()


# ---- driver end to end (fake engine) -----------------------------------------------------------

@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    for name, mode in (("core", "core"), ("eri", "eri"), ("gto", "gto")):
        script = tmp_path / name
        script.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_engine.py'} {mode} \"$@\"\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("STO_CORE_MATRICES_BINARY", str(tmp_path / "core"))
    monkeypatch.setenv("FT_ERI_BINARY", str(tmp_path / "eri"))
    monkeypatch.setenv("GTO_ERI_GPU_BINARY", str(tmp_path / "gto"))
    monkeypatch.setenv("QE_STO_DATA_DIR", str(REPO / "data"))
    return tmp_path


def test_run_writes_the_documented_layout(fake_engine, capsys):
    sys.path.insert(0, str(HERE))
    from fake_engine import value

    inp = fake_engine / "in.json"
    inp.write_text(json.dumps(WATER))
    out = fake_engine / "result.h5"
    assert driver.main(["run", str(inp), "-o", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] and summary["n_basis_functions"] == 7
    assert not list(fake_engine.glob(".qe-sto-*"))
    with h5py.File(out) as f:
        assert f["meta"].attrs["format"] == "qe-sto-integrals-result"
        assert f["meta"].attrs["eri_index"] == "slot_index"
        assert json.loads(f["meta"].attrs["options_json"])["tail"] == "taylor_model"
        assert json.loads(f["meta"].attrs["exact_reports_json"])["one_centre"]["count"] == "3"
        assert json.loads(f["meta"].attrs["timing_json"])["exact_passes"] == summary["timing"]["exact_passes"]
    passes = summary["timing"]["exact_passes"]
    assert passes["one_centre"] == {"mode": "exact", "entries": 3, "seconds": 0.0, "added_seconds": 0.0}
    assert passes["two_centre"] == {"mode": "exact", "entries": 40, "seconds": 0.3, "added_seconds": 0.025}
    assert passes["three_centre"] == {"mode": "exact", "entries": 120, "seconds": 1.5, "added_seconds": 0.25}
    t = summary["timing"]
    assert t["eri_contraction_seconds"] == pytest.approx(max(0.0, t["eri_seconds"] - 0.275), abs=1e-6)
    with h5py.File(out) as f:
        assert f["geometry/Z"][...].tolist() == [8, 1, 1]
        assert f["basis/l"][...].tolist() == [0, 0, 1, 1, 1, 0, 0]
        assert f["S"].shape == f["H"].shape == (7, 7) and f["dipole"].shape == (3, 7, 7)
        np.testing.assert_allclose(f["H"][...], f["T"][...] + f["V"][...])
        eri = f["eri"][...]
    assert eri.shape == (406,)
    for s in range(406):
        p, q = unpair(np.array([s]))
        i, j = unpair(p)
        k, l = unpair(q)
        assert eri[s] == value(int(i[0]), int(j[0]), int(k[0]), int(l[0]))
    assert read_eri(out, [(2, 3, 6, 0), (3, 2, 0, 6), (6, 0, 3, 2)]).tolist() == [value(2, 3, 6, 0)] * 3


def test_run_with_long_range_eris(fake_engine, capsys):
    sys.path.insert(0, str(HERE))
    from fake_engine import long_range_value, value

    inp = fake_engine / "in.json"
    inp.write_text(json.dumps(WATER))
    out = fake_engine / "result.h5"
    assert driver.main(["run", str(inp), "-o", str(out), "--long-range", "0.3"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["eri_bytes"] == 2 * 8 * 406 and "eri_lr_seconds" in summary["timing"]
    assert summary["options"]["long_range"]["eri"]["omega"] == 0.3
    with h5py.File(out) as f:
        assert f["eri_lr"].attrs["omega"] == 0.3 and f["eri_lr"].shape == f["eri"].shape
        s = slot_index(2, 3, 6, 0)
        assert f["eri"][s] == value(2, 3, 6, 0)
        assert f["eri_lr"][s] == pytest.approx(long_range_value(2, 3, 6, 0, 0.3), rel=1e-15)
    assert driver.main(["validate", str(out), "--blocks", "5"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["long_range"]["ok"] and report["long_range"]["omega"] == 0.3 and report["long_range"]["blocks"] > 0
    # A wrong long-range value fails the validation although /eri is right.
    with h5py.File(out, "r+") as f:
        f["eri_lr"][...] = f["eri_lr"][...] + 1e-6
    assert driver.main(["validate", str(out), "--blocks", "5"]) == 6
    # Without the option nothing changes.
    assert driver.main(["run", str(inp), "-o", str(out)]) == 0
    with h5py.File(out) as f:
        assert "eri_lr" not in f


def test_run_without_eris(fake_engine, capsys):
    inp, out = fake_engine / "in.json", fake_engine / "result.h5"
    inp.write_text(json.dumps(WATER))
    assert driver.main(["run", str(inp), "-o", str(out), "--no-eri"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["eri_bytes"] == 0 and "eri_seconds" not in summary["timing"] and set(summary["options"]) == {"core"}
    with h5py.File(out) as f:
        assert "eri" not in f and f["S"].shape == (7, 7)
    assert driver.main(["validate", str(out)]) == 2


WATER_PLAN = plan(parse(WATER)).document()


def test_long_range_options():
    options = long_range_options(0.3, WATER_PLAN)
    assert options["eri"]["k_max"] == pytest.approx(3.6) and options["eri"]["lmax"] == 26
    assert "--tail-model" not in ft_eri_flags(options, "t.bin") and "exact" not in ft_eri_flags(options, "t.bin")
    for omega in (0.0, -0.3, 0.05, 0.6, float("nan")):
        with pytest.raises(ValueError, match="omega"):
            long_range_options(omega, WATER_PLAN)
    tight = {**options["eri"], "radial_panels": 1500}
    for n, zeta, expected in ((1, 50.0, options["eri"]), (1, 50.1, tight), (6, 2.0, tight)):
        assert long_range_options(0.3, {"orbitals": [{"center_id": 0, "l": 0, "n": n, "zeta": zeta}]})["eri"] == expected


def test_geometry_step_options():
    full = auto_options(plan(parse(WATER)).document())
    full["long_range"] = long_range_options(0.3, WATER_PLAN)
    before = json.dumps(full)
    step = geometry_step_options(full)
    assert json.dumps(full) == before
    def tolerance(options):
        flags = ft_eri_flags(options, "t.bin")
        return float(flags[flags.index("--contraction-tolerance") + 1])

    for loose, exact in ((step, full), (step["long_range"], full["long_range"])):
        assert tolerance(exact) == 1e-14 and tolerance(loose) == 1e-8
        # Nothing else gets looser: the operator, the tail, the exact passes, the core matrices.
        assert all(loose[key] == exact[key] for key in exact if key not in ("long_range", "contraction_tolerance"))


def test_run_uses_the_geometry_step_accuracy_only_on_request(fake_engine, capsys):
    inp, out = fake_engine / "in.json", fake_engine / "r.h5"
    inp.write_text(json.dumps(WATER))
    used = {}
    for accuracy in ([], ["--accuracy", "geometry-step"]):
        assert driver.main(["run", str(inp), "-o", str(out), "--long-range", "0.3", *accuracy]) == 0
        used[bool(accuracy)] = json.loads(capsys.readouterr().out)["options"]
        with h5py.File(out) as f:
            assert json.loads(f["meta"].attrs["options_json"]) == used[bool(accuracy)]
    full = {**auto_options(plan(parse(WATER)).document()), "long_range": long_range_options(0.3, WATER_PLAN)}
    assert used[False] == full and used[True] == geometry_step_options(full)


def test_run_and_validate_a_single_atom(fake_engine, capsys):
    out = fake_engine / "atom.h5"
    assert driver.main(["run", str(REPO / "examples" / "carbon_atom_dzp.json"), "-o", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_atoms"] == 1 and summary["options"]["tail"] == "none"
    assert driver.main(["validate", str(out), "--min-centres", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["blocks"] > 0


def test_run_rejects_bad_input_with_exit_2(fake_engine, capsys):
    bad = json.loads(json.dumps(WATER))
    bad["geometry"].pop("units")
    inp = fake_engine / "bad.json"
    inp.write_text(json.dumps(bad))
    assert driver.main(["run", str(inp), "-o", str(fake_engine / "r.h5")]) == 2
    assert json.loads(capsys.readouterr().out)["problems"][0]["code"] == "UNITS_MISSING"


def test_engine_failure_exit_codes(fake_engine, monkeypatch, capsys):
    broken = fake_engine / "broken"
    broken.write_text("#!/bin/sh\necho 'CUDA error: out of memory' >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setenv("FT_ERI_BINARY", str(broken))
    inp = fake_engine / "in.json"
    inp.write_text(json.dumps(WATER))
    assert driver.main(["run", str(inp), "-o", str(fake_engine / "r.h5")]) == 4
    assert not (fake_engine / "r.h5").exists() and not list(fake_engine.glob(".qe-sto-*"))
    assert not list(fake_engine.glob("*.partial"))
    nogpu = fake_engine / "nogpu"
    nogpu.write_text("#!/bin/sh\necho 'no CUDA device' >&2\nexit 3\n")
    nogpu.chmod(0o755)
    monkeypatch.setenv("STO_CORE_MATRICES_BINARY", str(nogpu))
    assert driver.main(["run", str(inp), "-o", str(fake_engine / "r.h5")]) == 3


def test_check_command(tmp_path, capsys):
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps(WATER))
    assert driver.main(["check", str(inp)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_basis_functions"] == 7 and out["eri_bytes"] == 8 * 406


def _script(path, body):
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_validate_agrees_with_reference(fake_engine, capsys):
    inp = fake_engine / "in.json"
    inp.write_text(json.dumps(WATER))
    out = fake_engine / "result.h5"
    assert driver.main(["run", str(inp), "-o", str(out)]) == 0
    capsys.readouterr()
    assert driver.main(["validate", str(out), "--blocks", "5"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["blocks"] > 0 and report["max_abs_diff"] == 0.0


def test_selftest(fake_engine, monkeypatch, capsys):
    bin_dir = fake_engine / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "nvidia-smi", "echo 'Fake GPU, 16384 MiB, 1.0'")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    libexec = fake_engine / "prefix" / "libexec"
    libexec.mkdir(parents=True)
    _script(libexec / "passes", 'test -f "$1"')
    _script(libexec / "no_device", "exit 77")
    share = fake_engine / "share"
    (share / "t").mkdir(parents=True)
    (share / "t" / "data.json").write_text("{}")
    manifest = share / "manifest.json"
    manifest.write_text(json.dumps({"libexec": str(libexec), "tests": [
        {"name": "unit.passes", "program": "passes", "args": ["@SELFTEST@/t/data.json"]},
        {"name": "unit.no_device", "program": "no_device", "args": []}]}))
    monkeypatch.setenv("QE_STO_SELFTEST_MANIFEST", str(manifest))
    examples = fake_engine / "examples"
    examples.mkdir()
    for name in ("water_dzp", "carbon_atom_dzp"):
        (examples / f"{name}.json").write_text((REPO / "examples" / f"{name}.json").read_text())
    monkeypatch.setenv("QE_STO_EXAMPLES_DIR", str(examples))

    assert driver.main(["selftest", "--blocks", "4", "--work-dir", str(fake_engine)]) == 0
    report = json.loads(capsys.readouterr().out)
    status = {c["name"]: c["ok"] for c in report["checks"]}
    assert report["ok"] and report["gpus"] == ["Fake GPU, 16384 MiB, 1.0"]
    assert status["unit.passes"] is True and status["unit.no_device"] is None
    assert status["run.water_dzp"] and status["validate.water_dzp"] and status["determinism"]
    atom = next(c for c in report["checks"] if c["name"] == "validate.carbon_atom_dzp")
    assert atom["ok"] and atom["entries"] > 0  # one-centre blocks really compared, not skipped
    assert atom["long_range_max_abs_diff"] == 0.0
    assert status["example.cacl2"] is None  # not in the examples directory

    _script(libexec / "passes", "exit 1")
    assert driver.main(["selftest", "--blocks", "4", "--work-dir", str(fake_engine)]) == 5
    assert json.loads(capsys.readouterr().out)["failed"] == ["unit.passes"]


def test_selftest_without_gpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert driver.main(["selftest"]) == 3


def test_core_grid_options():
    """The options the one-electron program reads (docs/options.md), under the names it knows."""
    from qe_sto_integrals.options import auto_options

    doc = plan(parse(WATER)).document()
    core = auto_options(doc)["core"]
    assert core["angular_points"] == 3470
    assert set(core) == {"radial_order", "panel_width", "angular_points", "tail_exponent", "point_tolerance"}


# ---- bounded validation (security review R01) ---------------------------------------------------
def _atoms(n, spread=2.0):
    return [{"element": "H", "x": spread * i, "y": 0, "z": 0} for i in range(n)]


def _h_doc(atoms=None, xyz=None, shells=None):
    geometry = {"units": "bohr"}
    if xyz is not None:
        geometry["xyz"] = xyz
    else:
        geometry["atoms"] = atoms
    return {"geometry": geometry, "basis": {"shells": shells or {"H": [{"n": 1, "l": 0, "zeta": 1.24}]}}}


def test_too_many_atoms_is_rejected_before_any_per_atom_work(monkeypatch):
    import qe_sto_integrals.envelope as env

    calls = []
    monkeypatch.setattr(env.math, "dist", lambda a, b: calls.append(1) or 10.0)
    problems = validate(_h_doc(atoms=_atoms(env.MAX_ATOMS + 1)))
    assert [p.code for p in problems] == ["GEOMETRY_TOO_LARGE"] and calls == []
    # a huge list is refused at once, not walked
    t = time.perf_counter()
    assert codes(_h_doc(atoms=[{"element": "H", "x": 0, "y": 0, "z": 0}] * 500_000)) == ["GEOMETRY_TOO_LARGE"]
    assert time.perf_counter() - t < 0.5
    xyz = "\n".join("H 0 0 %d" % (2 * i) for i in range(env.MAX_ATOMS + 1))
    assert codes(_h_doc(xyz=xyz)) == ["GEOMETRY_TOO_LARGE"]
    assert codes(_h_doc(xyz="H 0 0 0\n" * 100_000)) == ["GEOMETRY_TOO_LARGE"]  # over MAX_XYZ_CHARS


def test_the_atom_limit_itself_still_plans():
    import qe_sto_integrals.envelope as env

    doc = _h_doc(atoms=_atoms(env.MAX_ATOMS))
    assert validate(doc) == []
    assert len(parse(doc)["geometry"]) == env.MAX_ATOMS


def test_problems_are_capped_and_quoted_values_cut():
    import qe_sto_integrals.envelope as env

    # 300 atoms on one point: 44,850 close pairs, but at most MAX_PROBLEMS problems
    problems = validate(_h_doc(atoms=_atoms(300, spread=0.0)))
    assert len(problems) == env.MAX_PROBLEMS and problems[-1].code == "TOO_MANY_PROBLEMS"
    assert problems[0].code == "ATOMS_TOO_CLOSE"
    long_name = "X" * 100_000
    (p,) = validate({"geometry": {"units": "bohr", "atoms": [{"element": long_name, "x": 0, "y": 0, "z": 0}]},
                     "basis": {"shells": {"H": [{"n": 1, "l": 0, "zeta": 1.0}]}}})
    assert p.code == "ELEMENT_UNKNOWN" and len(p.message) < 200


def test_basis_size_limits():
    import qe_sto_integrals.envelope as env

    many_keys = {str(i): [{"n": 1, "l": 0, "zeta": 1.0}] for i in range(env.MAX_BASIS_ELEMENTS + 1)}
    assert codes(_h_doc(atoms=_atoms(1), shells=many_keys)) == ["BASIS_TOO_LARGE"]
    many_shells = {"H": [{"n": 1, "l": 0, "zeta": 1.0 + 0.01 * k} for k in range(env.MAX_SHELLS_PER_ELEMENT + 1)]}
    assert "BASIS_TOO_LARGE" in codes(_h_doc(atoms=_atoms(1), shells=many_shells))
    # an unused element with too many shells is caught too
    unused = {"H": [{"n": 1, "l": 0, "zeta": 1.0}], "He": many_shells["H"]}
    assert codes(_h_doc(atoms=_atoms(1), shells=unused)) == ["BASIS_TOO_LARGE"]


def test_odd_integers_are_validation_errors_not_crashes():
    assert codes(_h_doc(atoms=[{"element": "²", "x": 0, "y": 0, "z": 0}])) == ["ELEMENT_UNKNOWN"]
    assert codes(_h_doc(atoms=[{"element": "9" * 5000, "x": 0, "y": 0, "z": 0}])) == ["ELEMENT_UNKNOWN"]
    assert "GEOMETRY_INVALID" in codes(_h_doc(xyz="9" * 5000 + "\ncomment\nH 0 0 0"))


# ---- XYZ counts and coordinate overflow (security review R07) ----------------------------------
_W = "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467"
_WB = {"O": [{"n": 1, "l": 0, "zeta": 7.66}], "H": [{"n": 1, "l": 0, "zeta": 1.24}]}


def _xyz(text):
    return codes({"geometry": {"units": "angstrom", "xyz": text}, "basis": {"shells": _WB}})


def test_xyz_count_must_match_the_atom_lines():
    assert _xyz("3\nwater\n" + _W) == []
    assert _xyz("3\n\n" + _W) == []  # a blank comment line is fine
    assert _xyz(_W) == []  # headerless
    assert _xyz("2\nwater\n" + _W) == ["XYZ_COUNT_MISMATCH"]  # an extra row is not dropped
    assert _xyz("4\nwater\n" + _W) == ["XYZ_COUNT_MISMATCH"]  # a missing row is not ignored
    assert _xyz("3\nwater\nO 0 0 0.117\n\nH 0 0.757 -0.467\nH 0 -0.757 -0.467") == ["XYZ_COUNT_MISMATCH"]
    assert _xyz("3") == ["XYZ_COUNT_MISMATCH"]
    assert _xyz("3\nwater\n" + _W + "\n3\nwater again\n" + _W) == ["XYZ_MULTIPLE_FRAMES"]
    assert len(parse({"geometry": {"units": "angstrom", "xyz": "3\nwater\n" + _W + "\n\n"},
                      "basis": {"shells": _WB}})["geometry"]) == 3  # trailing blank lines are fine


def test_coordinates_that_overflow_are_validation_errors():
    big = {"element": "H", "x": 10 ** 400, "y": 0, "z": 0}
    assert codes(_h_doc(atoms=[big])) == ["GEOMETRY_INVALID"]
    # finite in angstrom, infinite once converted to bohr
    doc = {"geometry": {"units": "angstrom", "atoms": [{"element": "H", "x": 1.7e308, "y": 0, "z": 0}]},
           "basis": {"shells": {"H": [{"n": 1, "l": 0, "zeta": 1.24}]}}}
    assert codes(doc) == ["GEOMETRY_INVALID"]
    assert _xyz("H 1e999 0 0") == ["GEOMETRY_INVALID"]
