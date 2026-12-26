"""Self-consistent full-space point solver, Wang et al. (9)-(23)."""

import json
from dataclasses import asdict, dataclass
from math import pi
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ..model import HBARC, MASS, bonn
from ..quadrature import Array, gauss
from .kinematics import Spectrum, boost, invert
from .ladder import Mesh
from .traces import Sampling, TraceTable


@dataclass(frozen=True)
class Settings:
    """Iteration tolerances in MeV, external energy prescription and interpolation."""

    tolerance: float = 1e-3
    energy_tolerance: float = 1e-4
    max_iter: int = 100
    mixing: float = 0.3
    linear: bool = False
    occupied: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.mixing <= 1 or type(self.max_iter) is not int or self.max_iter < 1:
            raise ValueError("invalid mixing or iteration limit")
        if not (0 < self.tolerance < 1 and 0 < self.energy_tolerance < 1):
            raise ValueError("invalid convergence tolerance")
        if type(self.linear) is not bool or type(self.occupied) is not bool:
            raise ValueError("linear and occupied must be booleans")


class HoleGrid:
    """Hole momenta and weights for the two independent energies (20) and (21)."""

    def __init__(self, kf: float, mesh: Mesh):
        self.kf = kf
        self.h, w = gauss(mesh.holes, 0, kf)
        self.mu, self.a = gauss(mesh.polar, -1, 1)
        self.w = w * self.h**2
        self.avg = 3 * self.w / kf**3
        self.p = np.r_[0.0, self.h, kf]

    def geometry(self, spectrum: Spectrum, external: Array) -> tuple:
        """Return P,q,cos(theta_q),W1,W2 in MeV or dimensionless, (B3), Sec. III."""
        ep, en = spectrum(external)[3:]
        eh = spectrum(self.h)[3]
        p, q, z = boost(
            external[:, None, None], self.h[:, None], self.mu, ep[:, None, None], eh[:, None]
        )
        return p, q, z, ep[:, None] + eh, en[:, None] + eh

    def integrate(self, spectrum: Spectrum, trace: Array) -> Array:
        """Single-hole sum of three antisymmetrized G traces in MeV, Eq. (19)."""
        m, _, e, *_ = spectrum(self.h)
        return np.einsum("cijk,j,k->ci", trace, self.w * m / e, self.a)

    def energies(self, spectrum: Spectrum, trace_pp: Array) -> dict:
        """Double-hole sum (20) and independent spectrum (21), MeV per nucleon."""
        m, ps, e, ep, _ = spectrum(self.h)
        kinetic = (MASS * m + self.h * ps) / e
        t = self.avg @ kinetic - MASS
        v = 0.5 * np.einsum("ijk,i,j,k->", trace_pp, self.avg * m / e, self.w * m / e, self.a)
        e21 = 0.5 * (self.avg @ (kinetic + ep)) - MASS
        return {
            "kinetic_mev": float(t),
            "potential_mev": float(v),
            "energy_mev": float(t + v),
            "spectrum_energy_mev": float(e21),
            "energy_difference_mev": float(t + v - e21),
        }


def _next(history: list, fields: Array, residual: Array, mixing: float) -> Array:
    # Damped Anderson step, with a restart if the true fixed point residual grows.
    if history and np.linalg.norm(residual) > 1.5 * np.linalg.norm(history[-1][1]):
        history.clear()
    history.append((fields, residual))
    del history[:-6]
    candidate = fields + mixing * residual
    if len(history) > 1:
        dx, dr = (np.diff(np.stack([v[i].ravel() for v in history]), axis=0) for i in (0, 1))
        c = np.linalg.lstsq(dr.T, residual.ravel(), rcond=1e-9)[0]
        trial = candidate - ((dx + mixing * dr).T @ c).reshape(fields.shape)
        if np.min(trial[0]) > -0.90 * MASS and np.max(abs(trial - fields)) < max(
            3 * np.max(abs(residual)), 1.0
        ):
            candidate = trial
    candidate[2, 0] = 0.0
    return candidate


def save(path: Path, record: dict) -> None:
    """Write a strict JSON checkpoint atomically alongside the requested output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def identity(
    kf: float, potential: str, mesh: Mesh, sampling: Sampling, settings: Settings
) -> dict:
    """Return the physical and numerical inputs used to validate a saved point."""
    return {
        "paper": "2103.12960v1",
        "schema": 1,
        "potential": potential,
        "kf_fm_inv": kf,
        "density_fm3": 2 * kf**3 / (3 * pi**2),
        "mesh": asdict(mesh),
        "sampling": asdict(sampling),
        "settings": asdict(settings),
        "M_mev": MASS,
        "hbar_c_mev_fm": HBARC,
        "mesons": [asdict(m) for m in bonn(potential)],
    }


DEFAULT_MESH = Mesh()
DEFAULT_SAMPLING = Sampling()
DEFAULT_SETTINGS = Settings()


@threadpool_limits.wrap(limits=1, user_api="blas")
def solve(
    kf: float = 1.35,
    potential: str = "A",
    mesh: Mesh = DEFAULT_MESH,
    sampling: Sampling = DEFAULT_SAMPLING,
    settings: Settings = DEFAULT_SETTINGS,
    *,
    path: Path | None = None,
    resume: bool = False,
) -> dict:
    """Solve Wang (6), (9), (18), (19) at kF in fm^-1; return three fields and E/A in MeV."""
    if not np.isfinite(kf) or kf <= 0:
        raise ValueError("kF must be positive and finite")
    inputs = identity(kf, potential, mesh, sampling, settings)
    started = perf_counter()
    grid = HoleGrid(kf * HBARC, mesh)
    fields = np.zeros((3, len(grid.p)))
    history = []
    if resume and path is not None and path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if any(old.get(k) != v for k, v in inputs.items()):
            raise ValueError(f"incompatible point checkpoint: {path}")
        if old["status"] == "converged":
            return old
        if old["status"] == "iterating":
            fields = np.array(old["fields_mev"])
            history = old["history"]
        # Failed runs restart from the vacuum, never from an invalid field profile.
    table = TraceTable(grid.kf, potential, mesh, sampling)
    record = {
        **inputs,
        "history": history,
        "p_fm_inv": (grid.p / HBARC).tolist(),
        "p_over_kf": (grid.p / grid.kf).tolist(),
        "field_order": ["U_S", "U_0", "U_V"],
        "self_energy_order": ["Sigma++", "Sigma-+", "Sigma--"],
    }
    past = []
    try:
        for _ in range(len(history), settings.max_iter):
            spectrum = Spectrum(grid.p, fields, settings.linear)
            m, ps, _, ep, en = spectrum(grid.p)
            geometry = grid.geometry(spectrum, grid.p)
            trace, gap = table.evaluate(spectrum, *geometry, settings.occupied)
            sigma = grid.integrate(spectrum, trace)
            raw = invert(sigma, m, ps)
            residual = raw - fields
            norm = float(np.max(abs(residual)))
            energy = grid.energies(spectrum, trace[0, 1:-1])
            e21 = energy["spectrum_energy_mev"]
            step = abs(e21 - history[-1]["spectrum_energy_mev"]) if history else None
            history.append(
                {
                    "iteration": len(history) + 1,
                    "residual_mev": norm,
                    "change_mev": step,
                    "nearest_table_pole_mev": gap,
                    "fermi_fields_mev": fields[:, -1].tolist(),
                    **energy,
                }
            )
            if (
                norm < settings.tolerance
                and step is not None
                and step < settings.energy_tolerance
            ):
                if abs(energy["energy_difference_mev"]) > 0.01:
                    raise ArithmeticError(
                        "energies (20) and (21) disagree by more than 0.01 MeV"
                    )
                # Repeat the two-hole trace at the accepted fields, without using Sigma++.
                check, _ = table.evaluate(
                    spectrum, *grid.geometry(spectrum, grid.p), settings.occupied
                )
                energy = grid.energies(spectrum, check[0, 1:-1])
                break
            fields = _next(past, fields, residual, settings.mixing)
            if path is not None and len(history) % 5 == 0:
                save(path, {**record, "status": "iterating", "fields_mev": fields.tolist()})
        else:
            raise ArithmeticError("field iteration limit reached")
        record.update(
            status="converged",
            iterations=len(history),
            residual_mev=norm,
            self_energies_mev=sigma.tolist(),
            pstar_mev=ps.tolist(),
            mass_ratio_profile=(m / MASS).tolist(),
            plus_mev=ep.tolist(),
            minus_mev=en.tolist(),
            mass_ratio=float(m[-1] / MASS),
            fermi_fields_mev=fields[:, -1].tolist(),
            **energy,
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        record.update(
            status="failed",
            error=str(exc),
            iterations=len(history),
            residual_mev=history[-1]["residual_mev"] if history else None,
        )
    record.update(fields_mev=fields.tolist(), seconds=perf_counter() - started)
    if path is not None:
        save(path, record)
    return record


def print_point(row: dict, detail: bool = True) -> None:
    """Print point diagnostics, field profiles and units in the output convention."""
    label = f"Bonn {row['potential']} kF={row['kf_fm_inv']:.6f} fm^-1 rho={row['density_fm3']:.6f} fm^-3"
    if row["status"] != "converged":
        print(
            label,
            "FAILED:",
            row.get("error", "incomplete"),
            "iterations:",
            len(row.get("history", [])),
            "last residual (MeV):",
            row.get("residual_mev"),
            flush=True,
        )
        return
    print(
        label,
        f"E20={row['energy_mev']:.7f} E21={row['spectrum_energy_mev']:.7f} T={row['kinetic_mev']:.7f} V={row['potential_mev']:.7f} MeV",
        f"M*/M={row['mass_ratio']:.6f} U_S,U_0,U_V(kF)={np.round(row['fermi_fields_mev'], 4)} MeV",
        f"residual={row['residual_mev']:.2g} MeV iterations={row['iterations']} time={row['seconds']:.2f}s",
        flush=True,
    )
    print(
        "Sigma++, Sigma-+, Sigma--(kF) [MeV]:",
        np.round(np.array(row["self_energies_mev"])[:, -1], 5),
        flush=True,
    )
    if detail:
        print(
            "p/kF M*/M p* E+ E- U_S U_0 U_V Sigma++ Sigma-+ Sigma-- (momenta and energies in MeV)"
        )
        for point in zip(
            row["p_over_kf"],
            row["mass_ratio_profile"],
            row["pstar_mev"],
            row["plus_mev"],
            row["minus_mev"],
            *row["fields_mev"],
            *row["self_energies_mev"],
            strict=True,
        ):
            print(" ".join(f"{v:.7f}" for v in point))
