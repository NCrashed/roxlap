//! Finite-volume shallow water over a level or stepped bed with a free outfall at
//! negative X. Units are any consistent length and time (including voxels).
//! Vertical reservoirs and conduits can inject parcels through [Floodplain::pour].
use serde::{Deserialize, Serialize};

#[derive(Default, Debug, Clone, Copy, Serialize, Deserialize)]
struct Cell {
    h: f64,
    q: [f64; 2],
    wall: bool,
}

impl Cell {
    fn velocity(self) -> [f64; 2] {
        if self.h < 1e-8 {
            return [0.; 2];
        }
        self.q.map(|q| q / self.h)
    }

    fn speed(self, g: f64) -> f64 {
        let [u, v] = self.velocity();
        (g * self.h).sqrt() + u.abs().max(v.abs())
    }

    fn add(&mut self, f: Self, dt: f64) {
        self.h += f.h * dt;
        self.q[0] += f.q[0] * dt;
        self.q[1] += f.q[1] * dt;
    }

    // Only the water above the common sill can cross this face.
    // Preserve its horizontal velocity when truncating the column.
    fn above(mut self, rise: f64) -> Self {
        let v = self.velocity();
        self.h = (self.h - rise).max(0.);
        self.q = v.map(|speed| speed * self.h);
        self
    }

    fn mirrored(mut self, axis: usize) -> Self {
        self.q[axis] *= -1.;
        self
    }

    fn valid(self) -> bool {
        self.h.is_finite()
            && self.h >= 0.
            && self.q.iter().all(|q| q.is_finite())
            && (!self.wall || self.h == 0.)
    }
}

// Local Lax-Friedrichs flux. A common face has one signed transfer, including
// the pressure term in the normal momentum equation.
fn flux(a: Cell, b: Cell, axis: usize, g: f64) -> Cell {
    let u = a.velocity()[axis];
    let v = b.velocity()[axis];
    let speed = (u.abs() + (g * a.h).sqrt()).max(v.abs() + (g * b.h).sqrt());
    let transport = |l: f64, r: f64| f64::midpoint(l * (u + speed), r * (v - speed));
    let mut f = Cell {
        h: transport(a.h, b.h),
        q: std::array::from_fn(|k| transport(a.q[k], b.q[k])),
        ..Cell::default()
    };
    f.q[axis] += 0.25 * g * (a.h * a.h + b.h * b.h);
    f
}

/// Boundary condition at negative X. All other outer faces reflect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum West {
    /// Drain into a dry exterior, without backflow.
    Open,
    /// Retain the water and reflect normal momentum.
    Closed,
}

/// One nonzero transfer across a face, in row-major cell indices.
#[derive(Clone, Copy, Debug)]
pub struct FaceFlux {
    /// Zero-based Courant substep within this call. Arrivals are available
    /// to a transported tracer on the next substep.
    pub step: usize,
    /// Cell at smaller X or Y, or the exterior at the west outfall.
    pub lower: Option<usize>,
    /// Cell at larger X or Y.
    pub upper: usize,
    /// Signed volume, positive from lower to upper. Includes face width and time.
    pub volume: f64,
}

/// A rectangular flood with a free surface. The three closed edges and dry walls
/// reflect momentum. By default the west edge drains to a dry exterior without backflow.
#[derive(Serialize, Deserialize)]
pub struct Floodplain {
    size: [usize; 2],
    dx: f64,
    gravity: f64,
    cells: Vec<Cell>,
    #[serde(skip)]
    next: Vec<Cell>,
}

impl Floodplain {
    /// Build a dry domain. Lengths use the same units as gravity.
    /// # Panics
    /// The dimensions, spacing and gravity must be positive and finite.
    #[must_use]
    pub fn new(size: [usize; 2], spacing: f64, gravity: f64) -> Self {
        assert!(!size.contains(&0));
        assert!(spacing.is_finite() && spacing > 0.);
        assert!(gravity.is_finite() && gravity > 0.);
        Self {
            size,
            dx: spacing,
            gravity,
            cells: vec![Cell::default(); size[0].checked_mul(size[1]).expect("domain too large")],
            next: Vec::new(),
        }
    }

    /// Check a decoded checkpoint against the authored domain before use.
    #[must_use]
    pub fn matches(&self, size: [usize; 2], spacing: f64, gravity: f64) -> bool {
        self.size == size
            && self.dx == spacing
            && self.gravity == gravity
            && size[0].checked_mul(size[1]) == Some(self.cells.len())
            && self.cells.iter().all(|c| c.valid())
    }

    fn index(&self, [x, y]: [usize; 2]) -> usize {
        assert!(x < self.size[0] && y < self.size[1]);
        x + y * self.size[0]
    }

    /// Read depth and horizontal velocity at an in-bounds column.
    #[must_use]
    pub fn sample(&self, at: [usize; 2]) -> (f64, [f64; 2]) {
        let c = self.cells[self.index(at)];
        (c.h, c.velocity())
    }

    /// Change an in-bounds obstacle. A wet cell cannot be sealed over water.
    pub fn wall(&mut self, at: [usize; 2], solid: bool) -> bool {
        let i = self.index(at);
        if solid && self.cells[i].h > 0. {
            return false;
        }
        self.cells[i].wall = solid;
        true
    }

    /// Add a volume and its momentum at an in-bounds site. A blocked site
    /// or invalid parcel rejects the entire transfer.
    pub fn pour(&mut self, at: [usize; 2], volume: f64, velocity: [f64; 2]) -> bool {
        let i = self.index(at);
        let mut next = self.cells[i];
        if volume <= 0. || next.wall {
            return false;
        }
        next.add(
            Cell {
                h: 1.,
                q: velocity,
                ..Cell::default()
            },
            volume / self.dx.powi(2),
        );
        if !next.valid() {
            return false;
        }
        self.cells[i] = next;
        true
    }

    /// Take at most `limit` units of volume, removing the same fraction
    /// of momentum. Invalid limits and dry sites return zero.
    pub fn withdraw(&mut self, at: [usize; 2], limit: f64) -> f64 {
        if !limit.is_finite() || limit <= 0. {
            return 0.;
        }
        let i = self.index(at);
        let c = &mut self.cells[i];
        let available = c.h * self.dx.powi(2);
        if limit >= available {
            c.h = 0.;
            c.q = [0.; 2];
            return available;
        }
        let remaining = 1. - limit / available;
        c.h *= remaining;
        c.q = c.q.map(|q| q * remaining);
        limit
    }

    /// Wet volume excluding everything already discharged.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.cells.iter().map(|c| c.h).sum::<f64>() * self.dx.powi(2)
    }

    /// Integrate the requested interval with adaptive Courant-limited steps.
    /// Return the volume that left the west edge during this call.
    /// # Panics
    /// A negative or nonfinite interval, or a time step too small to advance the clock.
    pub fn advance(&mut self, seconds: f64) -> f64 {
        self.integrate(seconds, &[], West::Open, |_| {})
    }

    /// Advance over a supplied bed and return the volume lost at the outfall.
    /// Each row-major entry is a floor elevation (positive upwards), in the
    /// same units as depth. The caller owns the bed, including on restore.
    /// Changing the elevation moves the water with the floor at constant volume.
    ///
    /// # Panics
    /// As for [Self::advance], or if there is not one finite elevation per cell.
    pub fn advance_over(&mut self, seconds: f64, bed: &[f64]) -> f64 {
        self.advance_over_with_flux(seconds, bed, West::Open, |_| {})
    }

    /// Like [Self::advance_over], with a selectable west edge and a stream
    /// of signed volume transfers in substep order. Returns total outflow.
    /// No transfers are emitted for walls or stationary water.
    ///
    /// # Panics
    /// Same as [Self::advance_over].
    pub fn advance_over_with_flux(
        &mut self,
        seconds: f64,
        bed: &[f64],
        west: West,
        visit: impl FnMut(FaceFlux),
    ) -> f64 {
        assert!(
            bed.len() == self.cells.len() && bed.iter().all(|v| v.is_finite()),
            "invalid flood bed"
        );
        self.integrate(seconds, bed, west, visit)
    }

    fn integrate(
        &mut self,
        mut seconds: f64,
        bed: &[f64],
        west: West,
        mut visit: impl FnMut(FaceFlux),
    ) -> f64 {
        let mut step = 0;
        assert!(seconds.is_finite() && seconds >= 0.);
        let mut drained = 0.;
        while seconds > 0. {
            let max = self
                .cells
                .iter()
                .map(|c| c.speed(self.gravity))
                .fold(0., f64::max);
            if max == 0. {
                break;
            }
            let dt = seconds.min(0.42 * self.dx / max);
            assert!(seconds - dt < seconds, "unrepresentable flood time step");
            let dx = self.dx;
            drained += self.step(dt, bed, west, |lower, upper, rate| {
                if rate != 0. {
                    visit(FaceFlux {
                        step,
                        lower,
                        upper,
                        volume: rate * dt * dx,
                    });
                }
            });
            step += 1;
            seconds -= dt;
        }
        drained
    }

    fn step(
        &mut self,
        dt: f64,
        bed: &[f64],
        west: West,
        mut report: impl FnMut(Option<usize>, usize, f64),
    ) -> f64 {
        let [nx, ny] = self.size;
        self.next.clone_from(&self.cells);
        let t = dt / self.dx;
        let mut drained = 0.;
        for y in 0..ny {
            let start = y * nx;
            if west == West::Open {
                let f = flux(Cell::default(), self.cells[start], 0, self.gravity);
                self.next[start].add(f, t);
                report(None, start, f.h);
                drained -= f.h * dt * self.dx;
            } else {
                self.reflect(start, 0, -t);
            }
            for x in 0..nx {
                let i = x + start;
                if y == 0 {
                    self.reflect(i, 1, -t);
                }
                for (axis, inside, j) in [(0, x + 1 < nx, i + 1), (1, y + 1 < ny, i + nx)] {
                    if inside {
                        report(Some(i), j, self.edge(i, j, axis, t, bed));
                    } else {
                        self.reflect(i, axis, t);
                    }
                }
            }
        }
        std::mem::swap(&mut self.cells, &mut self.next);
        for c in &mut self.cells {
            // Quadratic bed drag hinders shallow films most.
            let [u, v] = c.velocity();
            let slow = 1. / (1. + dt * (0.12 + 0.014 * (u * u + v * v).sqrt() / (c.h + 0.4)));
            c.q = c.q.map(|q| q * slow);
        }
        drained
    }

    fn reflect(&mut self, i: usize, axis: usize, t: f64) {
        let a = self.cells[i];
        let b = a.mirrored(axis);
        let f = if t < 0. {
            flux(b, a, axis, self.gravity)
        } else {
            flux(a, b, axis, self.gravity)
        };
        self.next[i].add(f, -t);
    }

    fn edge(&mut self, i: usize, j: usize, axis: usize, t: f64, bed: &[f64]) -> f64 {
        let (a, b) = (self.cells[i], self.cells[j]);
        if a.h == 0. && b.h == 0. {
            return 0.;
        }
        if a.wall {
            self.reflect(j, axis, -t);
            return 0.;
        }
        if b.wall {
            self.reflect(i, axis, t);
            return 0.;
        }
        let rise = if bed.is_empty() { 0. } else { bed[j] - bed[i] };
        let [left, right] = face(a, b, rise, axis, self.gravity);
        self.next[i].add(left, -t);
        self.next[j].add(right, t);
        left.h
    }
}

// Hydrostatic reconstruction. A step bears the missing pressure on
// its lower side. Both sides share one mass flux, even at a dry shore.
// Combine the pressure terms before scaling by dt to keep still pools still.
fn face(a: Cell, b: Cell, rise: f64, axis: usize, g: f64) -> [Cell; 2] {
    if rise == 0. {
        return [flux(a, b, axis, g); 2];
    }
    let left = a.above(rise.max(0.));
    let right = b.above((-rise).max(0.));
    let mut l = flux(left, right, axis, g);
    let mut r = l;
    l.q[axis] += 0.5 * g * (a.h * a.h - left.h * left.h);
    r.q[axis] += 0.5 * g * (b.h * b.h - right.h * right.h);
    [l, r]
}

#[cfg(test)]
mod tests;
