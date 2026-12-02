"""Passage-based orbits and tidal stripping. G=1; all masses, radii and times
use the same host units. Root solves invert algebraic relations or phase.
"""
from dataclasses import dataclass
from math import acos, atan2, ceil, cos, floor, hypot, inf, isfinite, log1p, pi, sin, sqrt, tau

import numpy as np
from scipy.optimize import brentq


def nfw_f(x):
    if x < 1e-4:
        return x*x*(0.5 + x*(-2/3 + x*(0.75 - 0.8*x)))
    return log1p(x) - x/(1+x)


def root(fun, left, right):
    return brentq(fun, left, right, xtol=1e-30, rtol=2e-14)


@dataclass(frozen=True)
class NFW:
    mass: float = 1.
    radius: float = 1.
    concentration: float = 10.

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.mass, self.radius, self.concentration)):
            raise ValueError("NFW mass, radius and concentration must be positive and finite")
        object.__setattr__(self, "rs", self.radius/self.concentration)
        object.__setattr__(self, "norm", self.mass/nfw_f(self.concentration))

    def enclosed(self, r):
        return self.norm*nfw_f(r/self.rs)

    def mass_slope(self, r):
        x = r/self.rs
        return (x/(1+x))**2/nfw_f(x) if x else 2.

    def potential(self, r):
        return -self.norm*(log1p(r/self.rs)/r if r else 1/self.rs)

    def tide(self, r, angular_momentum):
        if r == 0:
            return inf  # Continuous limit of eccentric, nonzero-L pericenters.
        return (angular_momentum/r**2)**2 + (2-self.mass_slope(r))*self.enclosed(r)/r**3


@dataclass(frozen=True)
class Remnant:
    """Fixed inner mass profile with an outside-in truncation in host units."""
    profile: object
    edge: float

    def __post_init__(self):
        if not isfinite(self.edge) or not 0 <= self.edge <= self.profile.radius:
            raise ValueError("edge must lie inside the initial satellite")

    @classmethod
    def intact(cls, profile):
        return cls(profile, profile.radius)

    @property
    def mass(self):
        return self.profile.enclosed(self.edge)

    def strip(self, tide, efficiency=1., passages=1):
        if not 0 <= efficiency <= 1 or passages < 0 or int(passages) != passages or np.isnan(tide):
            raise ValueError("invalid tide, escape efficiency or passage count")
        if not passages or not efficiency or not self.edge or self.mass >= tide*self.edge**3:
            return self
        mass_at = self.profile.enclosed
        # Divide by r^2 to remove the spurious zero of m(<r)-D*r^3 at the origin.
        tidal_edge = 0. if tide == inf else root(
            lambda r: mass_at(r)/r**2 - tide*r if r else 1., 0., self.edge)
        if efficiency == 1.:
            return Remnant(self.profile, tidal_edge)
        target = mass_at(tidal_edge) + (self.mass-mass_at(tidal_edge))*(1-efficiency)**passages
        edge = root(lambda r: mass_at(r)-target, tidal_edge, self.edge)
        return Remnant(self.profile, edge)


class Orbit:
    """A bound NFW orbit launched from Cartesian position and velocity."""
    def __init__(self, host, position, velocity):
        self.host = host
        x, v = np.asarray(position, float), np.asarray(velocity, float)
        if x.shape != (3,) or v.shape != (3,) or not np.all(np.isfinite([x, v])):
            raise ValueError("supply two finite Cartesian three-vectors")
        r = float(np.linalg.norm(x))
        if r == 0:
            raise ValueError("launch at positive radius")
        self.ex = x/r
        vr = float(v @ self.ex)
        tangential = v-vr*self.ex
        vt = float(np.linalg.norm(tangential))
        self.L = r*vt
        self.ey = tangential/vt if vt else np.zeros(3)
        self.energy = float(v @ v)/2 + host.potential(r)
        if self.energy >= 0:
            raise ValueError("orbital clock requires a bound orbit (E < 0)")
        vc = sqrt(host.enclosed(r)/r)
        self.circular = hypot(vr, vt-vc) < 1e-7*vc
        if self.circular:
            self.rp = self.ra = r
            self.omega = vc/r
            self.period = tau/(self.omega*sqrt(1+host.mass_slope(r)))
            self.first_peri = self.epoch = 0.
            return

        def momentum2(y):
            return 2*y*y*(self.energy-host.potential(y))-self.L**2

        turning = abs(vr) < 2e-12*vc
        # Bracket from the effective-potential minimum even for an apsidal launch.
        rc_hi = r
        while rc_hi*host.enclosed(rc_hi) < self.L**2:
            rc_hi *= 2
        rc = root(lambda y: y*host.enclosed(y)-self.L**2, 0., rc_hi) if self.L else 0.
        upper = max(r, 2*rc)
        while momentum2(upper) > 0:
            upper *= 2
        self.rp = r if turning and vt > vc else (root(momentum2, 0., rc) if self.L else 0.)
        if turning and vt < vc:
            self.ra = r
        elif self.L:
            self.ra = root(momentum2, rc, upper)
        else:
            self.ra = root(lambda y: self.energy-host.potential(y), 0., upper)
        rp, ra = self.rp, self.ra
        mid = (rp+ra)/2
        h = sqrt(1+host.mass_slope(mid))-1
        self.b = mid*h/sqrt(1-h*h)
        sp, sa = hypot(rp, self.b), hypot(ra, self.b)
        self.a, self.d = (sa+sp)/2, (sa-sp)/2
        sm = self.a
        rm = sqrt((sm-self.b)*(sm+self.b))

        def derivative(y, s):
            vc2 = host.enclosed(y)/y if y else 0.
            return 2*s*(2*(self.energy-host.potential(y))-vc2)

        hp = sqrt((sa-sp)/derivative(rp, sp))
        ha = sqrt((sp-sa)/derivative(ra, sa))
        hm = self.d/sqrt(momentum2(rm)) if self.d > 1e-4*sm else (hp+ha)/2
        self.h0, self.h1, self.h2 = hm, (hp-ha)/2, (hp+ha)/2-hm
        if self.d <= 1e-4*sm:
            self.h0, self.h1, self.h2 = (hp+ha)/2, 0., 0.
        if self.h2 > 0 and abs(self.h1) < 2*self.h2 and hm-self.h1**2/(4*self.h2) <= 0:
            self.h0, self.h2 = (hp+ha)/2, 0.   # positive linear clock
        self.period = self.clock(tau)
        eta = (0. if vt > vc else pi) if turning else self.anomaly_at_radius(r)
        if vr < 0 and not turning:
            eta = tau-eta
        self.epoch = self.clock(eta)
        self.first_peri = 0. if turning and vt > vc else self.period-self.epoch
        self.angle0 = self._angle(eta)

    @classmethod
    def infall(cls, host, u):
        """Inward crossing at circular speed; u is uniform for isotropic flux."""
        if not 0 <= u <= 1:
            raise ValueError("infall u must lie in [0,1]")
        speed = sqrt(host.mass/host.radius)
        return cls(host, [host.radius, 0, 0], [-speed*sqrt(1-u), speed*sqrt(u), 0])

    def anomaly_at_radius(self, r):
        s = hypot(r, self.b)
        return acos(np.clip((self.a-s)/self.d, -1., 1.))

    def clock(self, eta):
        a, d, h0, h1, h2 = self.a, self.d, self.h0, self.h1, self.h2
        sn = sin(eta)
        return (a*h0*eta + (a*h1-d*h0)*sn + (a*h2-d*h1)*(eta/2+sin(2*eta)/4)
                - d*h2*(sn-sn**3/3))

    def _angle(self, eta):
        """Primitive of L dt/r^2, starting at pericenter, 0 <= eta <= 2pi."""
        if not self.L:
            return 0.
        a, b, d = self.a, self.b, self.d
        sp, sa = hypot(self.rp, b), hypot(self.ra, b)
        # Polynomial division of s*h(s)/(s^2-b^2), followed by partial fractions.
        result = -self.h1*eta/d + self.h2*(-a*eta-d*sin(eta))/d**2
        for pole, low, high in [(b, self.rp**2/(sp+b), self.ra**2/(sa+b)),
                                (-b, sp+b, sa+b)]:
            cos_at_pole = (a-pole)/d
            residue = self.h0+cos_at_pole*(self.h1+self.h2*cos_at_pole)
            arc = atan2(sqrt(high)*sin(eta/2), sqrt(low)*cos(eta/2))
            result += residue*arc/sqrt(low*high)
        return self.L*result

    def phase(self, age):
        cycles, time = divmod(self.epoch + age, self.period)
        eta = root(lambda an: self.clock(an)-time, 0., tau)
        return int(cycles), eta

    def azimuth(self, age):
        if self.circular:
            return self.omega*age
        cycles, eta = self.phase(age)
        if not self.L:
            return pi*(cycles-floor(self.epoch/self.period))
        return cycles*self._angle(tau)+self._angle(eta)-self.angle0

    def state(self, age):
        """Cartesian position and osculating velocity at age in host time units."""
        if not isfinite(age) or age < 0:
            raise ValueError("age must be finite and nonnegative")
        if self.circular:
            r, vr, angle = self.rp, 0., self.omega*age
        else:
            cycles, eta = self.phase(age)
            s = self.a-self.d*cos(eta)
            r = hypot(self.rp, sqrt(max(0., 2*self.d*sin(eta/2)**2*(s+hypot(self.rp,self.b)))))
            vr2 = 2*(self.energy-self.host.potential(r))-(self.L/r)**2 if r else 2*(self.energy-self.host.potential(0))
            vr = np.sign(sin(eta))*sqrt(max(0., vr2))
            angle = (cycles*self._angle(tau)+self._angle(eta)-self.angle0 if self.L
                     else pi*(cycles-floor(self.epoch/self.period)))
        er = cos(angle)*self.ex+sin(angle)*self.ey
        et = -sin(angle)*self.ex+cos(angle)*self.ey
        return r*er, vr*er+(self.L/r if r else 0.)*et

    def passages(self, age):
        return 0 if age < self.first_peri else 1+floor((age-self.first_peri)/self.period)

    def radius_cdf(self, r):
        """Fraction of a radial period at or inside r, for phase-mixed populations."""
        if r >= self.ra:
            return 1.
        if r <= self.rp:
            return 0.
        return 2*self.clock(self.anomaly_at_radius(r))/self.period

    def snapshot(self, age, satellite, efficiency=1.):
        x, v = self.state(age)
        remnant = satellite.strip(self.host.tide(self.rp, self.L), efficiency, self.passages(age))
        return x, v, remnant


def phase_mixed_cdf(orbits, radii, weights=None):
    """Number-weighted CDF of a finite orbit catalogue with uniform time phases."""
    if not len(orbits):
        raise ValueError("supply at least one orbit")
    weights = np.ones(len(orbits)) if weights is None else np.asarray(weights, float)
    radii = np.asarray(radii, float)
    if (weights.shape != (len(orbits),) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or weights.sum() <= 0 or radii.ndim != 1
            or not np.all(np.isfinite(radii))):
        raise ValueError("invalid orbit weights or shell radii")
    probabilities = [[orbit.radius_cdf(r) for r in radii] for orbit in orbits]
    return np.average(probabilities, axis=0, weights=weights)

