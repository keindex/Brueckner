"""Two-point reference-spectrum self-consistency for the DBHF approximation."""

from dataclasses import dataclass, field
from math import fsum, hypot, isfinite, pi

from threadpoolctl import threadpool_limits

from .matter import HoleIntegral, energy_pairs, kinetic_energy, single_particle_pairs
from .model import HBARC, MASS, Grid, bonn


@dataclass(frozen=True)
class Settings:
    """Dimensionless fitting momenta in units of kF and field tolerance in MeV."""

    fit_low: float = 0.0
    fit_high: float = 1.0
    tolerance: float = 0.001
    max_iterations: int = 20
    initial_mass_ratio: float = 0.65
    angle_average_start: bool = False  # Eq. (96) if True, otherwise Eq. (100)

    def __post_init__(self) -> None:
        if type(self.angle_average_start) is not bool:
            raise ValueError("angle_average_start must be a boolean")
        if not 0 <= self.fit_low < self.fit_high <= 1:
            raise ValueError("require 0 <= fit_low < fit_high <= 1")
        if not 0 < self.initial_mass_ratio <= 1 or not 0 < self.tolerance < 1:
            raise ValueError("invalid initial mass ratio or field tolerance")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")


@dataclass(frozen=True)
class Iteration:
    """Trial mass, potentials and field mismatch for Eqs. (97)–(98), all in MeV."""

    mass_mev: float
    u_low_mev: float
    u_high_mev: float
    residual_mev: float
    linear_residual: float
    min_reciprocal_gain: float


@dataclass(frozen=True)
class Result:
    """One converged density point in Eqs. (93)–(104), without fitting to paper data."""

    potential: str
    kf_fm_inv: float
    density_fm3: float
    mass_ratio: float
    scalar_mev: float
    vector_mev: float
    kinetic_mev: float
    potential_mev: float
    energy_mev: float
    effective_mass_mev: float
    field_residual_mev: float
    linear_residual: float
    min_reciprocal_gain: float
    waves_mev: dict[str, float]
    history: list[Iteration] = field(repr=False)
    grid: Grid
    settings: Settings

    def spectrum(self, p_fm_inv: float) -> tuple[float, float]:
        """Return fitted U(p) and epsilon_p (MeV), Eqs. (97), (103), including rest energy."""
        if not isfinite(p_fm_inv) or p_fm_inv < 0:
            raise ValueError("p must be finite and nonnegative")
        mass = self.effective_mass_mev
        e = hypot(mass, p_fm_inv * HBARC)
        return mass / e * self.scalar_mev + self.vector_mev, e + self.vector_mev


class ConvergenceError(RuntimeError):
    """Self-consistency failed. The history contains all trial masses and residuals."""

    def __init__(self, history: list[Iteration]) -> None:
        self.history = history
        super().__init__(
            f"field iteration failed after {len(history)} evaluations, "
            f"last residual {history[-1].residual_mev:.6g} MeV"
        )


def _next_mass(history: list[Iteration]) -> float:
    """Safeguarded secant step for the scalar residual, using a bracket when available."""
    m, r = history[-1].mass_mev, history[-1].residual_mev
    trial = m + r / 2
    if len(history) > 1:
        prev = history[-2]
        if r != prev.residual_mev:
            trial = m - r * (m - prev.mass_mev) / (r - prev.residual_mev)
    opposite = [h.mass_mev for h in history if h.residual_mev * r < 0]
    if opposite:
        other = min(opposite, key=lambda x: abs(x - m))
        if not min(other, m) < trial < max(other, m):
            trial = (m + other) / 2
    # Keep failed secant extrapolations away from zero and unphysically large masses.
    if not 0 < trial <= MASS or any(abs(trial - h.mass_mev) < 1e-9 for h in history):
        trial = (m + (MASS if r > 0 else 0)) / 2
    return trial


def _fields(
    kf: float, potential: str, grid: Grid, settings: Settings
) -> tuple[float, float, list[Iteration]]:
    p1, p2 = settings.fit_low * kf, settings.fit_high * kf
    integrals = [
        HoleIntegral(single_particle_pairs(p, kf, grid), kf, potential, grid) for p in (p1, p2)
    ]
    mass = MASS * settings.initial_mass_ratio
    history: list[Iteration] = []
    for _ in range(settings.max_iterations):
        (first, err1, gain1), (second, err2, gain2) = (
            integral.evaluate(mass, angle_average_start=settings.angle_average_start)
            for integral in integrals
        )
        low, high = fsum(first.values()), fsum(second.values())
        e1, e2 = hypot(mass, p1), hypot(mass, p2)
        # Rationalize \(\tilde M/\tilde E_{p_1}-\tilde M/\tilde E_{p_2}\) to extract the slope.
        difference = mass * (p2 * p2 - p1 * p1) / (e1 * e2 * (e1 + e2))
        residual = (low - high) / difference - (mass - MASS)
        history.append(Iteration(mass, low, high, residual, max(err1, err2), min(gain1, gain2)))
        if not isfinite(residual):
            break
        if abs(residual) < settings.tolerance:
            return mass, low - mass / e1 * (mass - MASS), history
        mass = _next_mass(history)
    raise ConvergenceError(history)


_DEFAULT_GRID = Grid()
_DEFAULT_SETTINGS = Settings()


@threadpool_limits.wrap(limits=1, user_api="blas")
def solve(
    kf: float,
    potential: str = "B",
    grid: Grid = _DEFAULT_GRID,
    settings: Settings = _DEFAULT_SETTINGS,
) -> Result:
    """Solve Eqs. (95)–(104) at kF (fm^-1) for symmetric matter and return energies in MeV."""
    if not isfinite(kf) or kf <= 0:
        raise ValueError("kF must be finite and positive, in fm^-1")
    bonn(potential)
    momentum = kf * HBARC
    mass, vector, history = _fields(momentum, potential, grid, settings)
    integral = HoleIntegral(energy_pairs(momentum, grid), momentum, potential, grid)
    waves, err, gain = integral.evaluate(mass, angle_average_start=settings.angle_average_start)
    interaction = fsum(waves.values())
    kinetic = kinetic_energy(momentum, mass)
    return Result(
        potential=potential,
        kf_fm_inv=kf,
        density_fm3=2 * kf**3 / (3 * pi * pi),
        mass_ratio=mass / MASS,
        scalar_mev=mass - MASS,
        vector_mev=vector,
        kinetic_mev=kinetic,
        potential_mev=interaction,
        energy_mev=kinetic + interaction,
        effective_mass_mev=mass,
        field_residual_mev=abs(history[-1].residual_mev),
        linear_residual=max(err, *(step.linear_residual for step in history)),
        min_reciprocal_gain=min(gain, history[-1].min_reciprocal_gain),
        waves_mev=waves,
        history=history,
        grid=grid,
        settings=settings,
    )
