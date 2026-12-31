//! Free discharge through an open horizontal bore. The grid holds the
//! reservoirs. The host owns the parcels while they cross the air gap.
use super::{FULL, FluidWorld, Pos, Species, edge, pipe::rise, thermal};
use serde::{Deserialize, Serialize};

/// One tick's discharge. Include its water and heat in inventories until
/// it lands. Save active jets alongside the fluid checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Parcel")]
pub struct WaterJet(Parcel);

type Point = [f64; 3];

/// First contact of a parcel with a moving solid. The parcel retains
/// ownership of its water until it can deposit it into the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetImpact {
    /// Occupied cell at the contact.
    pub solid: Pos,
    /// Contact point in grid coordinates.
    pub point: [f64; 3],
    /// Incident velocity in cells per second, projected onto the blocked
    /// face normal. An obstacle overtaking a parcel receives all components.
    pub velocity: [f64; 3],
    /// Water quanta in the parcel immediately before contact.
    pub water: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Parcel {
    previous: Point,
    position: Point,
    velocity: Point,
    gravity: f64,
    water: u32,
    energy: u64,
}

impl TryFrom<Parcel> for WaterJet {
    type Error = &'static str;
    fn try_from(p: Parcel) -> Result<Self, Self::Error> {
        let bounded = p.velocity.iter().all(|v| v.abs() <= 1.)
            && (0.0..=1.).contains(&p.gravity)
            && p.previous.into_iter().chain(p.position).all(f64::is_finite);
        if !bounded || p.water > FULL || p.energy > u64::from(p.water * thermal::MAX_RISE) {
            return Err("invalid jet parcel");
        }
        Ok(Self(p))
    }
}

fn direction(w: &FluidWorld, bore: &[Pos]) -> Option<(usize, f64)> {
    let [a, b, ..] = *bore else { return None };
    let (_, axis) = edge(a, b)?;
    let delta = b[axis] - a[axis];
    let clear = bore
        .windows(2)
        .all(|p| w.connected(p[0], p[1]) && p[1][axis] - p[0][axis] == delta);
    (axis < 2 && clear).then_some((axis, f64::from(delta)))
}

fn outlet(mouth: Pos, axis: usize, sign: f64, area: f64) -> Point {
    let mut position = mouth.map(|n| f64::from(n) + 0.5);
    // Keep the initial point just inside the mouth for negative travel.
    let face = position[axis] - sign * 0.5;
    position[axis] = if sign < 0. { face.next_down() } else { face };
    position[2] += 0.5 * (1. - area);
    position
}

impl FluidWorld {
    /// Launch one tick's water through a straight, face-connected horizontal
    /// path from a reservoir cell to an exposed outlet. Supply gravity in
    /// cells/s². Returns none for a dry inlet, closed bore or submerged mouth.
    ///
    /// The speed is sqrt(2gh) at the wetted centre of the opening. The
    /// contraction coefficient is 0.62. Limit travel to one cell per axis
    /// per tick. Call once per outlet before the ordinary grid tick.
    /// Reserve the inlet face with [Self::set_gate] for the following
    /// sweep if the jet owns all outward flow through this opening.
    pub fn launch_jet(&mut self, bore: &[Pos], gravity: f64) -> Option<WaterJet> {
        let (axis, sign) = direction(self, bore)?;
        let mouth = *bore.last()?;
        if !gravity.is_finite() || gravity <= 0. || self.sample(mouth)?.water >= FULL / 2 {
            return None;
        }
        let depth = self.depth(bore[0])?;
        let area = depth.min(1.);
        let position = outlet(mouth, axis, sign, area);
        self.discharge(bore[0], position, (axis, sign), gravity, area)
    }

    // Both coarse bores and refined faces measure head at the centroid
    // of the wetted section. Debit only the free surface of the source.
    pub(super) fn discharge(
        &mut self,
        inlet: Pos,
        position: Point,
        (axis, sign): (usize, f64),
        gravity: f64,
        area: f64,
    ) -> Option<WaterJet> {
        let depth = self.depth(inlet)?;
        let head = depth + (position[2] - f64::from(inlet[2]) - 1.);
        let g = (gravity * Self::STEP * Self::STEP).min(1.);
        let speed = (2. * g * head.max(0.)).sqrt().min(1.);
        let amount = (0.62 * speed * area * f64::from(FULL)).round() as u32;
        if amount == 0 {
            return None;
        }
        let (water, energy) = self.draw_jet(inlet, depth, amount);
        let mut velocity = [0.; 3];
        velocity[axis] = sign * speed;
        Some(WaterJet(Parcel {
            previous: position,
            position,
            velocity,
            gravity: g,
            water,
            energy,
        }))
    }

    // Debit the free surface so the pressurised column stays connected.
    pub(super) fn draw_jet(&mut self, inlet: Pos, depth: f64, amount: u32) -> (u32, u64) {
        let top = rise(inlet, depth.ceil() as u64 - 1);
        let (n, heat) = self.withdraw(top, Species::Water, amount);
        if n == amount {
            return (n, heat);
        }
        let (m, more) = self.withdraw([top[0], top[1], top[2] + 1], Species::Water, amount - n);
        (n + m, heat + more)
    }
}

fn cell(position: Point) -> Pos {
    position.map(|x| x.floor() as i32)
}

impl WaterJet {
    /// Water quanta still outside the grid.
    #[must_use]
    pub fn water(&self) -> u32 {
        self.0.water
    }
    /// Sensible heat carried with the water.
    #[must_use]
    pub fn energy(&self) -> u64 {
        self.0.energy
    }
    /// Previous and current positions in cell units. Integer planes are cell faces.
    #[must_use]
    pub fn segment(&self) -> [Point; 2] {
        [self.0.previous, self.0.position]
    }

    /// Stop a parcel intercepted between ticks by a moving obstacle.
    /// Call before closing its current cell. Like [Self::advance], this
    /// deposits water and heat and retains any excess at rest for retry.
    /// Returns the incident motion only on the first interception.
    pub fn land(&mut self, w: &mut FluidWorld) -> Option<JetImpact> {
        let p = &mut self.0;
        let hit = (p.gravity > 0.).then(|| JetImpact {
            solid: cell(p.position),
            point: p.position,
            velocity: p.velocity.map(|v| v / FluidWorld::STEP),
            water: p.water,
        });
        p.previous = p.position;
        p.deposit(w);
        hit
    }

    /// Fly one fixed tick. Check each crossed face, including gates and
    /// page edges. On impact return as much as fits. Retain the remainder
    /// at rest and retry each tick. Remove the parcel once water reaches zero.
    pub fn advance(&mut self, w: &mut FluidWorld) {
        self.advance_with_impact(w);
    }

    /// Like [Self::advance], reporting the first collision with a moving
    /// solid. A parked parcel never delivers a second impulse.
    pub fn advance_with_impact(&mut self, w: &mut FluidWorld) -> Option<JetImpact> {
        let p = &mut self.0;
        p.previous = p.position;
        let mut hit = None;
        if p.gravity == 0. || !p.fly(w, &mut hit) {
            p.deposit(w);
        }
        hit
    }
}

impl Parcel {
    fn deposit(&mut self, w: &mut FluidWorld) {
        self.gravity = 0.;
        let at = self.landing(w);
        let moved = w.add(at, Species::Water, self.water);
        if moved > 0 {
            let heat = thermal::share(self.energy, u64::from(self.water), moved);
            w.set_heat(at, w.sensible(at) + heat);
            self.water -= moved;
            self.energy -= u64::from(heat);
        }
    }

    // A rising pool can swallow the last segment before it is deposited.
    // Retry one layer higher per tick, never through a valve or the roof.
    fn landing(&mut self, w: &FluidWorld) -> Pos {
        let at = cell(self.position);
        let up = [at[0], at[1], at[2].saturating_sub(1)];
        if w.sample(at).is_some_and(|f| f.water == FULL) && w.connected(at, up) {
            self.position[2] -= 1.;
            self.previous = self.position;
            up
        } else {
            at
        }
    }

    fn fly(&mut self, w: &FluidWorld, hit: &mut Option<JetImpact>) -> bool {
        let mut step = self.velocity;
        step[2] = (step[2] + 0.5 * self.gravity).min(1.);
        self.velocity[2] = (self.velocity[2] + self.gravity).min(1.);
        // Split the short chord at the first face. A diagonal must pass
        // through a real neighbour, never through a corner between solids.
        let side = usize::from(step[1] != 0.);
        let mut axes = [side, 2];
        if crossing(self.position[side], step[side]) > crossing(self.position[2], step[2]) {
            axes.swap(0, 1);
        }
        for axis in axes {
            let from = cell(self.position);
            let mut next = self.position;
            next[axis] += step[axis];
            let to = cell(next);
            if from != to && !w.connected(from, to) {
                if w.is_solid(to) {
                    let t = crossing(self.previous[axis], step[axis]);
                    let mut velocity = [0.; 3];
                    velocity[axis] = step[axis] / FluidWorld::STEP;
                    *hit = Some(JetImpact {
                        solid: to,
                        point: std::array::from_fn(|i| self.previous[i] + step[i] * t),
                        velocity,
                        water: self.water,
                    });
                }
                return false;
            }
            self.position = next;
        }
        let at = cell(self.position);
        w.sample(at).is_some_and(|f| {
            self.position[2] < f64::from(at[2]) + 1. - f64::from(f.water) / f64::from(FULL)
        })
    }
}

fn crossing(at: f64, delta: f64) -> f64 {
    let face = at.floor() + f64::from(delta > 0.);
    (face - at) / delta
}
