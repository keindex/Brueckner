"""Fixed-density even-asymmetry coefficients and explicit numerical diagnostics.

Finite-window parameters are kept separate from confirmed Taylor derivatives.
In particular, neither a small fitting residual nor a small field residual is
treated as a sufficient error estimate for a sixth-order coefficient.
"""

from math import pi

import numpy as np

from .model import HBARC, MASS
from .quadrature import Array

ORDERS = (2, 4, 6)
TARGETS_MEV = {2: 0.1, 4: 0.02, 6: 0.02}


def free_gas_coefficients(density: float, mass: float = MASS) -> dict[int, float]:
    """Return analytic relativistic free-gas S2, S4, S6 in MeV at rho (fm^-3)."""
    if not np.isfinite([density, mass]).all() or min(density, mass) <= 0:
        raise ValueError("density and mass must be finite and positive")
    k = HBARC * (3 * pi * pi * density / 2) ** (1 / 3)
    e = np.hypot(mass, k)
    return {
        2: float(k * k / (6 * e)),
        4: float(k * k * (10 * k**4 + 11 * k * k * mass * mass + 4 * mass**4) / (648 * e**5)),
        6: float(
            k
            * k
            * (
                176 * k**8
                + 428 * k**6 * mass**2
                + 477 * k**4 * mass**4
                + 260 * k * k * mass**6
                + 56 * mass**8
            )
            / (34992 * e**9)
        ),
    }


def paired_energies(delta: Array, energy: Array) -> tuple[Array, Array, Array]:
    """Return nonnegative delta, even energy (MeV), and odd error (MeV)."""
    delta, energy = np.asarray(delta, dtype=float), np.asarray(energy, dtype=float)
    if delta.ndim != 1 or energy.shape != delta.shape or not np.isfinite([delta, energy]).all():
        raise ValueError("delta and energy must be equally sized finite one-dimensional arrays")
    if np.any(abs(delta) >= 1):
        raise ValueError("asymmetry samples require |delta| < 1")
    keys = np.round(delta, 12)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("duplicate asymmetry samples")
    rows = dict(zip(keys, energy, strict=True))
    if 0.0 not in rows:
        raise ValueError("a symmetric-matter sample at delta=0 is required")
    positive = sorted(set(abs(keys)))
    even, odd = [], []
    for x in positive:
        if x not in rows or -x not in rows:
            raise ValueError(
                f"missing independently calculated mirror composition at delta={x:g}"
            )
        even.append((rows[x] + rows[-x]) / 2)
        odd.append((rows[x] - rows[-x]) / 2)
    return np.array(positive), np.array(even), np.array(odd)


def fit_even(
    delta: Array, energy: Array, degree: int = 10, window: float = 0.6, logarithms: bool = False
) -> dict:
    """Fit fixed-density MeV energies and return finite-window parameters.

    The constant is the measured symmetric energy. Log terms use ln(abs(delta)),
    not ln(delta/window), so changing the fit scale cannot silently redefine the
    regular fourth- or sixth-order parameter.
    """
    if degree not in (6, 8, 10) or not np.isfinite(window) or not 0 < window < 1:
        raise ValueError("degree must be 6, 8 or 10 and 0 < window < 1")
    x, energies, odd = paired_energies(delta, energy)
    if x[-1] < window - 1e-12:
        raise ValueError("requested fit window is not covered by composition samples")
    zero = energies[0]
    take = (x > 0) & (x <= window + 1e-12)
    x, target = x[take], energies[take] - zero
    powers = list(range(2, degree + 1, 2))
    names = [("A" if logarithms else "S") + str(power) + "_mev" for power in powers]
    columns = [(x / window) ** power for power in powers]
    scaling = [window**power for power in powers]
    if logarithms:
        for power in (4, 6):
            columns.append((x / window) ** power * np.log(x))
            names.append(f"B{power}_mev")
            scaling.append(window**power)
    if len(x) < len(columns) + 1:
        raise ValueError("not enough distinct positive compositions for an overdetermined fit")
    matrix = np.column_stack(columns)
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    if rank != len(columns):
        raise ValueError("rank-deficient coefficient fit")
    residual = matrix @ coefficients - target
    mapping = np.linalg.pinv(matrix) / np.array(scaling)[:, None]
    return {
        "definition": "finite-window log expansion"
        if logarithms
        else "finite-window even-polynomial fit",
        "degree": degree,
        "window": window,
        "positive_samples": len(x),
        "parameters": dict(
            zip(names, (coefficients / np.array(scaling)).tolist(), strict=True)
        ),
        "rank": int(rank),
        "condition_number": float(singular[0] / singular[-1]),
        "rmse_mev": float(np.sqrt(np.mean(residual**2))),
        "max_residual_mev": float(max(abs(residual))),
        "max_odd_energy_mev": float(max(abs(odd))),
        "coefficient_error_amplification": dict(
            zip(
                names,
                (np.sum(abs(mapping), axis=1) + abs(np.sum(mapping, axis=1))).tolist(),
                strict=True,
            )
        ),
    }


def finite_difference_estimates(delta: Array, energy: Array) -> list[dict]:
    """Return basic central Taylor-coefficient stencils, including factorials."""
    x, values, _ = paired_energies(delta, energy)
    table = dict(zip(np.round(x, 12), values, strict=True))
    zero = table[0.0]
    result = []
    for h in x[1:]:
        if any(round(k * h, 12) not in table for k in (1, 2, 3)):
            continue
        first, second, third = (table[round(k * h, 12)] - zero for k in (1, 2, 3))
        result.append(
            dict(
                step=float(h),
                S2_mev=float(first / h**2),
                S4_mev=float((second - 4 * first) / (12 * h**4)),
                S6_mev=float((third - 6 * second + 15 * first) / (360 * h**6)),
            )
        )
    return result


def _check_rows(samples: list[dict]) -> tuple[Array, Array]:
    if not samples or any(row.get("status") != "converged" for row in samples):
        raise ValueError("coefficient extraction requires all requested samples to converge")
    keys = ("density_fm3", "potential", "grid", "settings")
    if any(any(row[key] != samples[0][key] for key in keys) for row in samples):
        raise ValueError("mixed density, potential, numerical grid or solver settings")
    return np.array([row["delta"] for row in samples]), np.array(
        [row["energy_mev"] for row in samples]
    )


def _common_fit(
    first_delta: Array, first_energy: Array, second_delta: Array, second_energy: Array
) -> tuple[dict, dict]:
    """Fit the same covered window and polynomial degree to two scan records."""
    coverage = min(max(abs(first_delta)), max(abs(second_delta)))
    windows = [value for value in (0.60, 0.45, 0.30) if value <= coverage + 1e-12]
    window = windows[0] if windows else float(coverage)
    for degree in (10, 8, 6):
        try:
            return (
                fit_even(first_delta, first_energy, degree, window),
                fit_even(second_delta, second_energy, degree, window),
            )
        except ValueError as error:
            if "not enough" not in str(error):
                raise
    raise ValueError("comparison scans have too few common compositions for a coefficient fit")


def analyze_samples(
    samples: list[dict],
    comparison: list[dict] | None = None,
    tolerance_study: list[dict] | None = None,
) -> dict:
    """Analyze one density and label each coefficient by achieved numerical stability."""
    delta, energy = _check_rows(samples)
    paired_delta, paired_energy, _ = paired_energies(delta, energy)
    fits = []
    for window in (0.30, 0.45, 0.60):
        for degree in (6, 8, 10):
            try:
                fits.append(fit_even(delta, energy, degree, window))
            except ValueError as error:
                if "not enough" not in str(error) and "not covered" not in str(error):
                    raise
    if not fits:
        raise ValueError("insufficient samples for symmetry-energy extraction")
    central = min(fits, key=lambda row: (abs(row["window"] - 0.6), -row["degree"]))
    logfit = None
    try:
        logfit = fit_even(delta, energy, central["degree"], central["window"], logarithms=True)
    except ValueError as error:
        if "not enough" not in str(error):
            raise
    other = None
    grid_reference = None
    if comparison is not None:
        other_delta, other_energy = _check_rows(comparison)
        if any(
            row["density_fm3"] != samples[0]["density_fm3"]
            or row["potential"] != samples[0]["potential"]
            for row in comparison
        ):
            raise ValueError("comparison must use the same total density and interaction")
        if comparison[0]["grid"] == samples[0]["grid"]:
            raise ValueError("grid comparison requires a genuinely different grid")
        grid_reference, other = _common_fit(delta, energy, other_delta, other_energy)
    tighter = None
    tolerance_reference = None
    if tolerance_study is not None:
        tight_delta, tight_energy = _check_rows(tolerance_study)
        if any(
            row["density_fm3"] != samples[0]["density_fm3"]
            or row["potential"] != samples[0]["potential"]
            for row in tolerance_study
        ):
            raise ValueError("tolerance comparison must use the same density and interaction")
        if tolerance_study[0]["grid"] != samples[0]["grid"]:
            raise ValueError("tolerance comparison must keep the numerical grid fixed")
        base_settings = samples[0]["settings"]
        tight_settings = tolerance_study[0]["settings"]
        if (
            set(base_settings) != set(tight_settings)
            or any(
                base_settings[key] != tight_settings[key]
                for key in base_settings
                if key != "tolerance"
            )
            or "tolerance" not in base_settings
            or not 0 < tight_settings["tolerance"] < base_settings["tolerance"]
        ):
            raise ValueError("tolerance comparison must change only to a tighter tolerance")
        tolerance_reference, tighter = _common_fit(delta, energy, tight_delta, tight_energy)
    logarithmic_candidate = bool(
        logfit is not None
        and logfit["rmse_mev"] < central["rmse_mev"] / 10
        and central["rmse_mev"] > 1e-10
        and max(abs(logfit["parameters"][f"B{order}_mev"]) for order in (4, 6)) > 1e-4
    )
    coefficients = {}
    for order in ORDERS:
        key = f"S{order}_mev"
        value = central["parameters"][key]
        stability = [row for row in fits if row["degree"] >= 8]
        spread = max(abs(row["parameters"][key] - value) for row in (stability or fits))
        shift = (
            abs(other["parameters"][key] - grid_reference["parameters"][key]) if other else None
        )
        tolerance_shift = (
            abs(tighter["parameters"][key] - tolerance_reference["parameters"][key])
            if tighter
            else None
        )
        reasons = []
        if len({row["window"] for row in fits if row["degree"] == 10}) < 3:
            reasons.append("incomplete fit-window coverage for degree-ten stability checks")
        if shift is None:
            reasons.append("no independent grid-convergence comparison")
        elif shift > TARGETS_MEV[order]:
            reasons.append("grid shift exceeds numerical target")
        if tolerance_shift is None:
            reasons.append("no independent solver-tolerance comparison")
        elif tolerance_shift > TARGETS_MEV[order]:
            reasons.append("solver-tolerance shift exceeds numerical target")
        if spread > TARGETS_MEV[order]:
            reasons.append("fit-window/order variation exceeds numerical target")
        parity_bound = (
            central["max_odd_energy_mev"] * central["coefficient_error_amplification"][key]
        )
        if parity_bound > TARGETS_MEV[order]:
            reasons.append("species-exchange discrepancy is amplified beyond numerical target")
        if logarithmic_candidate and order >= 4:
            reasons.append("candidate logarithmic behavior; Taylor derivative not established")
        coefficients[key] = dict(
            value_mev=value if not reasons else None,
            finite_window_estimate_mev=value,
            status="numerically_stable" if not reasons else "unresolved",
            reasons=reasons,
            window_spread_mev=spread,
            grid_shift_mev=shift,
            tolerance_shift_mev=tolerance_shift,
            target_mev=TARGETS_MEV[order],
            parity_error_indicator_mev=parity_bound,
        )
    return dict(
        density_fm3=samples[0]["density_fm3"],
        potential=samples[0]["potential"],
        definition="e(rho,delta)=e0+S2*delta^2+S4*delta^4+S6*delta^6+... at fixed total density",
        derivative_factorials={"S2": 2, "S4": 24, "S6": 720},
        central_fit={key: central[key] for key in ("degree", "window", "positive_samples")},
        coefficients=coefficients,
        fits=fits,
        logarithmic_fit=logfit,
        covered_fit_windows=sorted({row["window"] for row in fits}),
        near_origin_s2_quotients=[
            dict(delta=float(x), value_mev=float((e - paired_energy[0]) / x**2))
            for x, e in zip(paired_delta[1:], paired_energy[1:], strict=True)
            if x <= 0.30 + 1e-12
        ],
        grid_comparison_fit=(
            dict(
                window=grid_reference["window"],
                degree=grid_reference["degree"],
                primary=grid_reference["parameters"],
                comparison=other["parameters"],
            )
            if other
            else None
        ),
        tolerance_fit=(
            dict(
                window=tolerance_reference["window"],
                degree=tolerance_reference["degree"],
                primary=tolerance_reference["parameters"],
                tighter=tighter["parameters"],
            )
            if tighter
            else None
        ),
        logarithmic_candidate=logarithmic_candidate,
        central_difference=finite_difference_estimates(delta, energy),
        max_odd_energy_mev=central["max_odd_energy_mev"],
        free_gas_benchmark_mev={
            f"S{key}_mev": value
            for key, value in free_gas_coefficients(samples[0]["density_fm3"]).items()
        },
        caution="Numerical variations are diagnostics, not statistical uncertainties or a proof of analyticity.",
    )
