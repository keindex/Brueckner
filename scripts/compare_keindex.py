"""Compare two full-Dirac Bonn A implementations without changing either solver."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from rbhf.dirac import _states
from rbhf.full_dirac.kernel import FOURIER, BareKernel, Entry, entries, exchange, matrix
from rbhf.full_dirac.kinematics import Spectrum
from rbhf.full_dirac.ladder import Mesh, direct_ladder, measure, pair_grid, propagator
from rbhf.full_dirac.solver import HoleGrid, Sampling, save
from rbhf.full_dirac.traces import TraceTable, _channels, _interp, _stencil
from rbhf.model import HBARC
from rbhf.quadrature import gauss

ROOT = Path(__file__).resolve().parents[1]
REFINED = ROOT / "results/wang-2021-v1/refined"
OUT = ROOT / "results/keindex-comparison"
REV = "0139fd8d6cb0213e3d2c4059927bd9bb8e44588d"
KF = 1.35
KFS = (1.10, 1.20, 1.30, KF, 1.40, 1.50, 1.60)
JS = (1, 2, 3, 4, 6, 8, 10)
CUTS = (2000, 3000, 5000, 30000)
EXTENSIONS = (2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000)


def read(path: Path) -> dict:
    """Load a saved record, preserving explicit convergence status."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def local_path(kf: float, j: int, cut: int) -> Path:
    """Keep original 30 GeV data separate from comparison outputs."""
    if j == 10 and cut == 30000:
        return REFINED / f"A-{kf:.9f}.json"
    prefix = "" if kf == KF else f"kf{kf:.2f}-"
    return OUT / "local" / f"{prefix}J{j}-cut{cut}.json"


def local(kf: float, j: int, cut: int) -> dict:
    """Check the identity of each independently computed Bonn A point."""
    row = read(local_path(kf, j, cut))
    if (row["potential"], row["kf_fm_inv"], row["mesh"]["j_max"], row["mesh"]["cutoff"]) != (
        "A",
        kf,
        j,
        cut,
    ):
        raise ValueError("Unexpected local inputs")
    if row["status"] != "converged" and (kf, j, cut) != (1.6, 10, 30000):
        raise ValueError(f"Unconverged point {kf}, {j}, {cut}")
    return row


def attach(repo: Path) -> None:
    """Use only the specified local checkout of the comparison code."""
    rev = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != REV or subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "src", "configs"]
    ):
        raise ValueError(f"Expected unmodified keindex/DBHF at {REV}")
    sys.path.insert(0, str(repo / "src"))


@threadpool_limits.wrap(limits=1, user_api="blas")
def frozen(cut: int) -> dict:
    """Split the potential term of Eq. (20) in MeV at the same 2 GeV fields."""
    row = local(KF, 10, 2000)
    mesh = replace(Mesh(**row["mesh"]), cutoff=float(cut))
    grid = HoleGrid(KF * HBARC, mesh)
    sp = Spectrum(grid.p, np.array(row["fields_mev"]))
    sampling = Sampling(**row["sampling"])
    kernel = TraceTable(grid.kf, "A", mesh, sampling).kernel
    p, q, _, w1, _ = grid.geometry(sp, grid.p)
    ef = sp(np.array(grid.kf))[3]
    delta = np.sqrt(2 * ef - w1)
    wn = np.linspace(delta.min(), delta.max(), sampling.positive)
    stencils = (_stencil(kernel.p, p), _stencil(kernel.q, q), _stencil(wn, delta))
    starts = 2 * ef - wn**2
    rk, rq = sp.radial(kernel.k), sp.radial(kernel.q)
    kk = kernel.kk.contract(rk[:, :, :, None], rk[:, :, None, :])
    qk = kernel.qk.contract(rq[:, None, :, None], rk[:, :, None, :])
    qq = kernel.qq.contract(rq, rq)
    m, _, e, ep, _ = sp(np.hypot(kernel.k, kernel.p[:, None]))
    root = np.sqrt(measure(kernel.k, kernel.w, kernel.p, grid.kf, m, e))
    waves = []
    for j, t, inc, _ in _channels(mesh.j_max):
        # Each block retains all couplings between its physical LSJ channels.
        def block(v, j=j, t=t, inc=inc):
            return np.array([[v["++++", j, t, a, b] for b in inc] for a in inc])

        n = len(inc)
        size = n * mesh.momentum
        weight = np.tile(root, (1, n))
        v = block(kk).transpose(2, 0, 3, 1, 4).reshape(len(root), size, size)
        h = v * weight[:, :, None] * weight[:, None, :]
        ix = np.arange(size)
        h[:, ix, ix] += np.tile(2 * ep, (1, n))
        eig, u = np.linalg.eigh(h)
        src = block(qk).transpose(2, 0, 3, 1, 4).reshape(len(root), -1, size)
        amps = ((src * weight[:, None, :]) @ u).reshape(len(root), n, len(kernel.q), size)
        born = sum(qq["++++", j, t, a, a] for a in inc)
        correction = (1 / (starts[None, :, None] - eig[:, None, :])) @ np.einsum(
            "paqi,paqi->piq", amps, amps
        )
        trace = (2 * j + 1) * (2 * t + 1) / 4 * (born + correction)
        pp = _interp(trace[None], *stencils)[0, 1:-1]
        pot = grid.energies(sp, pp)["potential_mev"]
        ls = [_states(j)[i] for i in inc]
        label = "-".join(f"{2 * s + 1}{'SPDFGHIKLMNO'[ell]}{j}" for ell, s in ls)
        waves.append(dict(J=j, T=t, channel=label, potential_mev=pot))
    total = sum(w["potential_mev"] for w in waves)
    if cut == 2000:
        np.testing.assert_allclose(total, row["potential_mev"], atol=1e-8, rtol=0)
    return dict(
        cutoff_mev=cut,
        fields_cutoff_mev=2000,
        kinetic_mev=row["kinetic_mev"],
        potential_mev=total,
        waves=waves,
    )


@threadpool_limits.wrap(limits=1, user_api="blas")
def matched_probe() -> dict:
    """Check Eqs. (6) and (8) on identical nodes, with no external interpolation."""
    from dbhf.physics.bonn import bonn_parameters
    from dbhf.physics.dirac import MeanFields
    from dbhf.physics.fast_backend import build_tables_fast
    from dbhf.physics.partial_waves import helicity_to_lsj, lsj_channels
    from dbhf.physics.pauli import propagator as db_propagator
    from dbhf.physics.quadrature import Quadrature
    from dbhf.physics.thompson import on_shell_g

    row = local(KF, 10, 2000)
    mesh = Mesh(j_max=10, angle=24, momentum=24, cutoff=2000.0)
    grid = HoleGrid(KF * HBARC, mesh)
    sp = Spectrum(grid.p, np.array(row["fields_mev"]), linear=True)
    db = MeanFields(grid.p, *sp.fields)
    p, q, _, w1, w2 = grid.geometry(sp, grid.p)
    probes = []
    for i, b, c in [(7, 12, 1), (25, 20, 4)]:
        half = p[i, b, c]
        ext = q[i, b, c]
        k, w = pair_grid(np.array([half]), grid.kf, mesh)
        nodes = np.r_[k[0], ext]
        order = nodes.argsort()
        shared = Quadrature(nodes[order], np.r_[w[0], 0.0][order])
        tables = build_tables_fast(shared, db, bonn_parameters(), mesh.j_max, mesh.angle)
        r = sp.radial(nodes)
        v = BareKernel(nodes[:, None], nodes, "A", entries(mesh.j_max), mesh.angle).contract(
            r[:, :, None], r[:, None, :]
        )
        m, _, e, ep, _ = sp(np.hypot(half, k))
        weight = measure(k, w, np.array([half]), grid.kf, m, e)[0]
        errors = {"V": [], "D": [], "G_antisym_W1": [], "G_antisym_W2": []}

        def compare(key, left, right, errors=errors):
            errors[key].append(
                [float(np.sum(abs(left - right) ** 2)), float(np.sum(abs(right) ** 2))]
            )

        for a, start in enumerate((w1[i, b], w2[i, b])):
            d = propagator(weight, ep[0], start)
            db_d = db_propagator(shared, half, start, grid.kf, db)
            compare("D", d, FOURIER * db_d[np.argsort(order)[:-1]])
            for (j, t), table in tables.items():
                x = helicity_to_lsj(j)[:, [lsj_channels(j).index(ls) for ls in _states(j)]]
                n = table.nh
                if not a:
                    for label, ia, ib in [
                        ("++++", 0, 0),
                        ("-+++", 1, 0),
                        ("-+-+", 1, 1),
                        ("-++-", 1, 2),
                    ]:
                        remote = table.values[ia, ib].reshape(len(nodes), n, len(nodes), n)
                        ref = np.einsum("ha,ihjk,kb->abij", x, remote, x) / FOURIER
                        compare(
                            "V", matrix(v, label, j, t)[:, :, order, :][:, :, :, order], ref
                        )
                g, _ = direct_ladder(v, d, j, t)
                gdb = on_shell_g(table, ext, half, start, grid.kf, db).values / FOURIER
                eta = exchange(j, t)
                for label, ia, ib in [("++++", 0, 0), ("-+++", 1, 0), ("-+-+", 1, 1)]:
                    ls = g[label][:, :, 0, 0]
                    if ib == 1:
                        ls = ls - g["-++-"][:, :, 0, 0] * eta
                    else:
                        ls = ls * (1 - eta)
                    ref = x.T @ gdb[ia * n : (ia + 1) * n, ib * n : (ib + 1) * n] @ x
                    compare(f"G_antisym_W{a + 1}", ls, ref)
        norms = {}
        for key, terms in errors.items():
            err, scale = np.sum(terms, axis=0)
            norms[key] = float(np.sqrt(err / scale))
            if not norms[key] < 1e-10:
                raise ArithmeticError(f"Mismatched {key}: {norms[key]}")
        probes.append(
            dict(
                indices=[i, b, c],
                P_mev=half,
                q_mev=ext,
                W_mev=[w1[i, b], w2[i, b]],
                relative_frobenius=norms,
            )
        )
    return {
        "commit": REV,
        "kf_fm_inv": KF,
        "jmax": mesh.j_max,
        "n_momentum": mesh.momentum,
        "n_angle": mesh.angle,
        "probes": probes,
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def nested_p_wave(order: int) -> list[dict]:
    """Extend the 2 GeV rule without moving old nodes. Keep only the 1P1 block."""
    row = local(KF, 10, 2000)
    mesh = Mesh(**row["mesh"])
    grid = HoleGrid(KF * HBARC, mesh)
    sp = Spectrum(grid.p, np.array(row["fields_mev"]))
    sampling = Sampling(**row["sampling"])
    kernel = TraceTable(grid.kf, "A", replace(mesh, j_max=1), sampling).kernel
    p, q, _, w1, _ = grid.geometry(sp, grid.p)
    ef = sp(np.array(grid.kf))[3]
    delta = np.sqrt(2 * ef - w1)
    wn = np.linspace(delta.min(), delta.max(), sampling.positive)
    stencils = (_stencil(kernel.p, p), _stencil(kernel.q, q), _stencil(wn, delta))
    starts = 2 * ef - wn**2
    k, w = kernel.k, kernel.w
    key = Entry("++++", 1, 0, 0, 0)
    rq = sp.radial(kernel.q)
    born = kernel.qq.contract(rq, rq)[key]
    records = []
    lo = 2000
    for hi in EXTENSIONS:
        if hi > lo:
            z, dz = gauss(order, np.full(len(k), np.log(lo)), np.log(hi))
            k = np.hstack((k, np.exp(z)))
            w = np.hstack((w, np.exp(z) * dz))
        lo = hi
        rk = sp.radial(k)
        m, _, e, ep, _ = sp(np.hypot(k, kernel.p[:, None]))
        weight = np.sqrt(measure(k, w, kernel.p, grid.kf, m, e))
        kk = BareKernel(k[:, :, None], k[:, None, :], "A", (key,), mesh.angle, forward=True)
        qk = BareKernel(
            kernel.q[None, :, None], k[:, None, :], "A", (key,), mesh.angle, forward=True
        )
        v = kk.contract(rk[:, :, :, None], rk[:, :, None, :])[key]
        src = qk.contract(rq[:, None, :, None], rk[:, :, None, :])[key]
        h = v * weight[:, :, None] * weight[:, None, :]
        ii = np.arange(k.shape[1])
        h[:, ii, ii] += 2 * ep
        eig, u = np.linalg.eigh(h)
        amps = (src * weight[:, None, :]) @ u
        correction = (1 / (starts[None, :, None] - eig[:, None, :])) @ (amps**2).transpose(
            0, 2, 1
        )
        pp = _interp((0.75 * (born + correction))[None], *stencils)[0, 1:-1]
        pot = grid.energies(sp, pp)["potential_mev"]
        records.append(
            dict(
                cutoff_mev=hi,
                nk=len(ii),
                potential_1P1_mev=pot,
                min_eigenvalue_minus_2EF_mev=float(eig.min() - 2 * ef),
                max_eigenvalue_below_2EF_mev=float(eig[eig < 2 * ef].max())
                if (eig < 2 * ef).any()
                else None,
                sampled_P_with_subthreshold_states=int((eig[:, 0] < 2 * ef).sum()),
                W1_range_mev=[float(w1.min()), float(w1.max())],
            )
        )
    return records


def compare_potential(repo: Path) -> dict:
    """Compare six physical Bonn A meson inputs, independent of momentum grids."""
    attach(repo)
    from dbhf.physics.bonn import bonn_parameters
    from dbhf.physics.units import HBARC as DB_HBARC
    from dbhf.physics.units import NUCLEON_MASS

    from rbhf.model import HBARC, MASS, bonn

    remote = bonn_parameters()
    local_table = {entry.name: entry for entry in bonn("A")}
    rows = []
    for left in remote:
        right = local_table[left.name]
        row = {
            "meson": left.name,
            "remote_mass_MeV": float(left.mass),
            "local_mass_MeV": float(right.mass),
            "remote_g2_over_4pi": float(left.g2_over_4pi),
            "local_g2_over_4pi": float(right.coupling),
            "remote_cutoff_MeV": float(left.cutoff),
            "local_cutoff_MeV": float(right.cutoff),
            "remote_isovector": bool(left.isovector),
            "local_isovector": bool(right.isovector),
            "remote_tensor_ratio": float(left.tensor_ratio),
            "local_tensor_ratio": float(right.tensor_ratio),
        }
        if any(
            row[key] != row[other]
            for key, other in [
                ("remote_mass_MeV", "local_mass_MeV"),
                ("remote_g2_over_4pi", "local_g2_over_4pi"),
                ("remote_cutoff_MeV", "local_cutoff_MeV"),
                ("remote_isovector", "local_isovector"),
                ("remote_tensor_ratio", "local_tensor_ratio"),
            ]
        ):
            raise ArithmeticError(f"Bonn parameters differ for {left.name}")
        rows.append(row)
    if remote[0].mass == 0:
        raise ArithmeticError("invalid Bonn mass")
    return {
        "commit": REV,
        "remote_MeV": float(NUCLEON_MASS),
        "local_MeV": float(MASS),
        "remote_hbarc_MeV_fm": float(DB_HBARC),
        "local_hbarc_MeV_fm": float(HBARC),
        "mesons": rows,
    }


def main() -> None:
    """Run an independent cutoff, identical-mesh, or nested-grid diagnostic."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("frozen", "matched", "nested", "potential"))
    parser.add_argument("--repo", type=Path, default=ROOT / "tmp/keindex-dbhf")
    args = parser.parse_args()
    if args.task == "frozen":
        result = {"kf_fm_inv": KF, "sets": [frozen(cut) for cut in CUTS]}
        save(OUT / "frozen.json", result)
    elif args.task == "matched":
        attach(args.repo)
        result = matched_probe()
        save(OUT / "matched-probe.json", result)
    elif args.task == "potential":
        result = compare_potential(args.repo)
        save(OUT / "potential-match.json", result)
    else:
        result = {str(order): nested_p_wave(order) for order in (8, 16)}
        save(OUT / "nested.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
