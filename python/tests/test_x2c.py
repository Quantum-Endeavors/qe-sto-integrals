import json
import stat
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from qe_sto_integrals import driver
from qe_sto_integrals.envelope import HEAVY_ATOM_ENVELOPE, validate
from qe_sto_integrals.options import ERI_DEFAULTS, auto_options, x2c_options
from qe_sto_integrals.x2c import SPEED_OF_LIGHT, x2c_hamiltonian

HERE = Path(__file__).parent
GOLD = {
    "geometry": {"units": "bohr", "atoms": [{"element": "Au", "x": 0, "y": 0, "z": 0}, {"element": "H", "x": 0, "y": 0, "z": 2.88}]},
    "basis": {"shells": {"Au": [{"n": 1, "l": 0, "zeta": 750.0}, {"n": 4, "l": 3, "zeta": 9.0}, {"n": 6, "l": 0, "zeta": 2.4}],
                         "H": [{"n": 1, "l": 0, "zeta": 1.24}]}},
}


def eigenvalues(H, S):
    inverse = np.linalg.inv(np.linalg.cholesky(S))
    return np.linalg.eigvalsh(inverse @ H @ inverse.T)


def one_s_functions(Z, zeta):
    """S, T, V, W of normalized 1s Slater functions on one nucleus."""
    p, q = np.add.outer(zeta, zeta), np.outer(zeta, zeta)
    S = 8.0 * q**1.5 / p**3
    V = -4.0 * Z * q**1.5 / p**2
    return S, 0.5 * q * S, V, q * V


def test_agrees_with_pyscf():
    case = {k: np.array(v) for k, v in json.loads((HERE / "x2c_pyscf_case.json").read_text()).items()}
    H = x2c_hamiltonian(*(case[k] for k in "STVW"))
    assert np.max(np.abs(case["H_x2c"])) > 1e5  # so 2e-9 is the rounding of a double, or nearly
    assert np.max(np.abs(H - case["H_x2c"])) < 2e-9
    assert np.max(np.abs(case["T"] + case["V"] - case["H_x2c"])) > 1e5  # relativity matters here


@pytest.mark.parametrize("Z, error", [(1, 1e-8), (20, 5e-4), (54, 0.05), (86, 0.6)])
def test_one_electron_atom_approaches_the_dirac_energy(Z, error):
    """The 1s state feels no spin-orbit coupling, so the exact answer is Dirac's. Convergence with the
    basis is slow for heavy atoms: the exact function is singular at a point nucleus."""
    c = SPEED_OF_LIGHT
    exact = c * c * (np.sqrt(1.0 - (Z / c) ** 2) - 1.0)
    errors = []
    for size, ratio in ((8, 2.6), (14, 2.2)):
        S, T, V, W = one_s_functions(Z, Z * ratio ** (np.arange(size) - 1.0))
        errors.append(eigenvalues(x2c_hamiltonian(S, T, V, W), S)[0] - exact)
    assert abs(errors[1]) < error
    if Z > 1:
        assert 0 < errors[1] < errors[0]


def test_nonrelativistic_limit():
    S, T, V, W = one_s_functions(10, np.array([4.0, 10.0, 25.0]))
    np.testing.assert_allclose(x2c_hamiltonian(S, T, V, W, c=1e5), T + V, rtol=1e-6)


def test_linear_dependence_is_an_error():
    S, T, V, W = one_s_functions(10, np.array([4.0, 4.0]))
    with pytest.raises(ValueError, match="linearly dependent"):
        x2c_hamiltonian(S, T, V, W)


def test_options_change_only_the_core_matrices():
    document = {"orbitals": [{"center_id": 0, "l": 0, "zeta": 1.0}]}
    options = auto_options(document)
    x2c = x2c_options(options)
    assert x2c["core"] == {**options["core"], "radial_order": 18, "x2c": True}
    assert "x2c" not in options["core"] and {k: v for k, v in x2c.items() if k != "core"} == {k: v for k, v in options.items() if k != "core"}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    for mode in ("core", "eri"):
        script = tmp_path / mode
        script.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_engine.py'} {mode} \"$@\"\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("STO_CORE_MATRICES_BINARY", str(tmp_path / "core"))
    monkeypatch.setenv("FT_ERI_BINARY", str(tmp_path / "eri"))
    monkeypatch.setenv("QE_STO_DATA_DIR", str(HERE.parents[1] / "data"))
    (tmp_path / "gold.json").write_text(json.dumps(GOLD))
    return tmp_path


def test_run_adds_the_matrices_on_request(engine, capsys):
    water, out = HERE.parents[1] / "examples" / "water_dzp.json", engine / "r.h5"
    assert driver.main(["run", str(water), "-o", str(out), "--x2c"]) == 0
    assert json.loads(capsys.readouterr().out)["options"]["core"]["x2c"] is True
    with h5py.File(out) as f:
        S, T, V, W = (f[k][...] for k in "STVW")
        assert "eri" in f and f["H_x2c"].attrs["speed_of_light"] == SPEED_OF_LIGHT
        np.testing.assert_array_equal(f["H"][...], T + V)
        np.testing.assert_array_equal(f["H_x2c"][...], x2c_hamiltonian(S, T, V, W))
    assert driver.main(["run", str(water), "-o", str(out)]) == 0
    with h5py.File(out) as f:
        assert "W" not in f and "H_x2c" not in f


def test_heavy_atoms_need_x2c(engine, capsys):
    atoms = [*GOLD["geometry"]["atoms"], {"element": "H", "x": 0, "y": 0, "z": -2.88}]
    for n_atoms, n in ((1, 9), (2, 10), (3, 11)):
        document = {**GOLD, "geometry": {**GOLD["geometry"], "atoms": atoms[:n_atoms]}}
        path, out = engine / "heavy.json", engine / "r.h5"
        path.write_text(json.dumps(document))
        assert driver.main(["run", str(path), "-o", str(out), "--x2c"]) == 0
        n_pairs = n * (n + 1) // 2
        with h5py.File(out) as f:
            assert f["eri"].shape == (n_pairs * (n_pairs + 1) // 2,) and "H_x2c" in f
        capsys.readouterr()
        for command in (["check", str(path)], ["run", str(path), "-o", str(out)]):
            for flags in ([], ["--no-eri"], ["--long-range", "0.3"]):
                assert driver.main([*command, *flags]) == 2
                assert "ELEMENT_OUT_OF_RANGE" in capsys.readouterr().out
            for flags in (["--no-eri"], ["--long-range", "0.3"]):
                assert driver.main([*command, "--x2c", *flags]) == 0
                assert json.loads(capsys.readouterr().out)["n_basis_functions"] == n


def test_tight_cores_get_a_finer_radial_grid_and_a_wider_band():
    """Only from three atoms on (the ERIs of two are exact), and nothing changes up to zeta = 50 and n = 5."""
    def eri(n_atoms, n, zeta):
        shell = {"l": 0, "n": n, "zeta": zeta}
        return auto_options({"orbitals": [{"center_id": i, **shell} for i in range(n_atoms)]})["eri"]

    tight = {**ERI_DEFAULTS, "k_max": 192.0, "k_nodes": 461, "radial_panels": 1500}
    assert eri(3, 1, 50.0) == eri(3, 5, 2.0) == eri(2, 1, 900.0) == eri(1, 7, 900.0) == ERI_DEFAULTS
    assert eri(3, 1, 50.1) == eri(3, 6, 2.0) == tight
    orbitals = [{"center_id": i, "l": 0, "n": 6, "zeta": 2.0} for i in range(3)]
    assert auto_options({"orbitals": orbitals})["tail"] == "rational_filon"


@pytest.mark.parametrize("element, shell, message", [
    ("Fr", (1, 0, 9.0), "outside the supported elements H-Rn (Z = 1-86)"),
    ("Au", (1, 0, 60000.0), "zeta 60000 > 50000"),
    ("Au", (8, 0, 2.0), "supported is l + 1 <= n <= min(7, l + 7)"),
])
def test_the_wider_envelope_has_limits_too(element, shell, message):
    n, l, zeta = shell
    document = {"geometry": {"units": "bohr", "atoms": [{"element": element, "x": 0, "y": 0, "z": 0}]},
                "basis": {"shells": {element: [{"n": n, "l": l, "zeta": zeta}]}}}
    assert message in "; ".join(str(p) for p in validate(document, HEAVY_ATOM_ENVELOPE))
