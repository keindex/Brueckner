"""Physical inputs, channel labels and quadrature settings for the Bonn potentials."""

from dataclasses import dataclass
from math import isfinite

HBARC = 197.327  # MeV fm, following Eq. (88)
MASS = 938.926  # MeV, isospin-averaged free mass


@dataclass(frozen=True)
class Meson:
    """One entry of Table 2, with the meson mass and form-factor cutoff in MeV."""

    name: str
    mass: float
    coupling: float  # \(g_\alpha^2/(4\pi)\) from Table 2
    cutoff: float
    isovector: bool
    tensor_ratio: float = 0.0


# Each pair gives coupling and cutoff, in the order A, B, C of Table 2.
_TABLE = (
    ("pi", 138.03, True, (14.9, 1050), (14.6, 1200), (14.6, 1300)),
    ("eta", 548.8, False, (7, 1500), (5, 1500), (3, 1500)),
    ("rho", 769.0, True, (0.99, 1300), (0.95, 1300), (0.95, 1300)),
    ("omega", 782.6, False, (20, 1500), (20, 1500), (20, 1500)),
    ("delta", 983.0, True, (0.7709, 2000), (3.1155, 1500), (5.0742, 1500)),
    ("sigma", 550.0, False, (8.3141, 2000), (8.0769, 2000), (8.0279, 1800)),
)


def bonn(name: str) -> tuple[Meson, ...]:
    """Return the six mesons in Eqs. (61)–(64) for a Table 2 interaction."""
    if name not in ("A", "B", "C"):
        raise ValueError("potential must be A, B or C")
    index = "ABC".index(name)
    return tuple(
        Meson(label, mass, *params[index], iso, 6.1 if label == "rho" else 0.0)
        for label, mass, iso, *params in _TABLE
    )


@dataclass(frozen=True)
class Grid:
    """Gauss orders, partial wave cutoff and numerical UV limit (MeV)."""

    j_max: int = 8
    n_k: int = 8  # per intermediate interval
    n_tail: int = 44  # high-momentum interval, logarithmic integration
    n_theta: int = 72  # meson angles, Eq. (75)
    n_s: int = 8  # half total momentum per interval
    n_q: int = 7  # relative momentum or hole angle per interval
    n_t: int = 2  # polar angle of the two holes for Eq. (100)
    k_max: float = 30000.0
    exponent: int = 1  # Eq. (73), per vertex
    tail_split: float | None = None  # Optional boundary inside the logarithmic tail (MeV).
    n_tail_upper: int = 0  # Nodes above that boundary, included in n_tail.

    def __post_init__(self) -> None:
        for key in ("n_k", "n_tail", "n_theta", "n_s", "n_q", "n_t", "exponent"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if (
            type(self.j_max) is not int
            or not 0 <= self.j_max <= 12
            or self.n_theta < self.j_max + 3
        ):
            raise ValueError("require integer 0 <= j_max <= 12 and n_theta >= j_max + 3")
        if not isfinite(self.k_max) or self.k_max <= 1000:
            raise ValueError("k_max must exceed 1000 MeV")
        if type(self.n_tail_upper) is not int or not 0 <= self.n_tail_upper < self.n_tail:
            raise ValueError("n_tail_upper must be an integer in [0, n_tail)")
        if self.tail_split is None:
            if self.n_tail_upper:
                raise ValueError("n_tail_upper requires tail_split")
        elif not 1000 < self.tail_split < self.k_max or not self.n_tail_upper:
            raise ValueError("require 1000 < tail_split < k_max and n_tail_upper > 0")


@dataclass(frozen=True)
class Channel:
    """One LSJ block, with one or two orbital angular momenta, Eqs. (43)–(47)."""

    j: int
    spin: int
    orbitals: tuple[int, ...]

    @property
    def isospin(self) -> int:
        """Return isospin T fixed by antisymmetry in Eq. (47)."""
        return (1 + self.orbitals[0] + self.spin) % 2

    @property
    def degeneracy(self) -> int:
        """Return magnetic and isospin multiplicity in the trace in Eq. (98)."""
        return (2 * self.j + 1) * (2 * self.isospin + 1)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return spectroscopic partial-wave labels as used in Table 4."""
        letters = "SPDFGHIKLMNOQR"
        return tuple(f"{2 * self.spin + 1}{letters[ell]}{self.j}" for ell in self.orbitals)
