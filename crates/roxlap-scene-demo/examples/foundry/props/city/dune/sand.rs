//! Finite mobile stock. Only the surface moves in wind, even on a roof.
//! Terrain tools remove stone, so a surviving witness keeps its mask valid.
#[cfg(test)]
mod tests;
use super::{BED, LO, PITCH, SIZE};
use glam::{DVec3, IVec3};
use roxlap_fluids::granular::{Drift, DriftFrame, FULL, Gust, Pos, Transfer};
use roxlap_scene::Grid;
use serde::{Deserialize, Serialize};
use std::io;

pub(super) const SEASON: u32 = 450;
const SCOOP: u32 = 4 * FULL;

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Storm {
    pub wind: i32,
    pub left: u32,
    pub clock: u64,
    pub pulse: u64,
    pub carried: u32,
    pub open: bool,
}
impl Default for Storm {
    fn default() -> Self {
        Self {
            wind: -1,
            left: 0,
            clock: 0,
            pulse: 0,
            carried: 0,
            open: false,
        }
    }
}
impl Storm {
    pub fn toggle(&mut self) {
        self.left = if self.left == 0 { SEASON } else { 0 };
    }
    fn gust(&mut self) -> Gust {
        let g = Gust {
            direction: [self.wind, 0],
            tick: self.pulse,
            reach: 6,
            lift: 3,
            budget: FULL * 3 / 4,
        };
        self.pulse = self.pulse.wrapping_add(1);
        self.left -= 1;
        g
    }
}

pub(super) fn cell(at: DVec3) -> Pos {
    let v = ((at - DVec3::Z * f64::from(BED)) / f64::from(PITCH)).floor();
    v.as_ivec3().to_array()
}

fn masonry(g: &Grid, [x, y, z]: Pos) -> Option<IVec3> {
    let origin = IVec3::new(x * PITCH, y * PITCH, BED + z * PITCH);
    for a in [4, 1, 7] {
        for b in [4, 1, 7] {
            for c in [4, 1, 7] {
                let p = origin + IVec3::new(a, b, c);
                if g.voxel_solid(p) {
                    return Some(p);
                }
            }
        }
    }
    None
}

struct Survey {
    version: u64,
    walls: Vec<(Pos, IVec3)>,
}
impl Survey {
    fn new(g: &Grid, d: &mut Drift) -> Self {
        let mut walls = Vec::new();
        for x in -35..32 {
            for y in -26..26 {
                for z in -15..0 {
                    let at = [x, y, z];
                    if let Some(p) = masonry(g, at) {
                        d.wall(at, true);
                        walls.push((at, p));
                    }
                }
            }
        }
        Self {
            version: g.mutation_counter(),
            walls,
        }
    }

    fn refresh(&mut self, g: &Grid, d: &mut Drift) -> bool {
        if self.version == g.mutation_counter() {
            return false;
        }
        self.version = g.mutation_counter();
        let before = self.walls.len();
        self.walls.retain_mut(|(at, p)| {
            if g.voxel_solid(*p) {
                return true;
            }
            if let Some(q) = masonry(g, *at) {
                *p = q;
                return true;
            }
            d.wall(*at, false);
            false
        });
        self.walls.len() != before
    }
}

// Only uninterrupted grains transmit the weight of the layer above.
pub(super) fn burden(d: &Drift, [x, y, z]: Pos) -> f64 {
    let mut total = 0;
    for h in -z..=32 {
        let q = d.sample([x, y, -h]).unwrap_or(0);
        total += q;
        if q < FULL {
            break;
        }
    }
    f64::from(total) / f64::from(FULL)
}

fn exposed([x, y, z]: Pos, g: Gust) -> bool {
    // Wind weakens where the pass widens on approach to the far bank.
    let remaining = if g.direction[0] < 0 {
        x - LO[0]
    } else {
        LO[0] + i32::from(SIZE[0]) - 1 - x
    };
    let draw = (x * 37 + y * 71 + (g.tick % 13) as i32).rem_euclid(13);
    draw < remaining.saturating_sub(4) && (z < -1 || draw < 2)
}

fn ridge(d: &mut Drift) {
    // The horns point downwind. The lee face is steeper than the long back.
    for y in -27..27 {
        let v = (y as f64 + 0.5) / 27.;
        let crest = 67. - 27. * v * v + 1.5 * (v * 7.).sin();
        let height = 24. * (1. - v * v) + 1.4 * (v * 8.).cos();
        for x in 32..112 {
            let dx = f64::from(x) - crest;
            let h = height - dx.max(0.) * 0.52 + dx.min(0.) * 0.72;
            let mut q = (h * f64::from(FULL)) as u32;
            for z in 1..=q.div_ceil(FULL) as i32 {
                q -= d.pour([x, y, -z], q);
            }
        }
    }
}

pub(super) struct Field {
    pub sand: Drift,
    pub storm: Storm,
    survey: Survey,
    pub moved: u64,
    pub transfers: Vec<Transfer>,
    dirty: bool,
}
impl Field {
    pub(super) fn walls(&self) -> &[(Pos, IVec3)] {
        &self.survey.walls
    }
    pub fn new(g: &Grid, saved: Option<(Storm, DriftFrame)>) -> io::Result<Self> {
        let mut sand = Drift::new(LO, SIZE);
        let survey = Survey::new(g, &mut sand);
        let storm = if let Some((s, frame)) = saved {
            if !matches!(s.wind, -1 | 1)
                || s.carried > SCOOP
                || s.left > SEASON
                || !sand.restore(frame)
            {
                return Err(io::Error::other("invalid Tanit sand state"));
            }
            s
        } else {
            ridge(&mut sand);
            Storm::default()
        };
        Ok(Self {
            sand,
            storm,
            survey,
            moved: 0,
            transfers: Vec::new(),
            dirty: false,
        })
    }

    pub fn depth(&self, x: i32, y: i32) -> f64 {
        // Count only the continuous bed. Sand on a roof cannot bury a pedestrian.
        burden(&self.sand, [x, y, -1]) * f64::from(PITCH)
    }

    pub fn transfer(&mut self, p: Pos, add: bool) -> bool {
        if add {
            let q = self.sand.pour(p, self.storm.carried);
            self.storm.carried -= q;
            q != 0
        } else {
            let q = self.sand.take(p, SCOOP - self.storm.carried);
            self.storm.carried += q;
            q != 0
        }
    }

    pub fn advance(&mut self, g: &Grid) -> bool {
        self.storm.clock = self.storm.clock.wrapping_add(1);
        if !self.storm.clock.is_multiple_of(2) {
            return false;
        }
        self.transfers.clear();
        self.dirty |= self.survey.refresh(g, &mut self.sand);
        let publish = self.storm.clock.is_multiple_of(6);
        if publish {
            self.moved = if self.storm.left > 0 {
                let gust = self.storm.gust();
                // Scattered grains catch on rough paving. An overlying mobile bed
                // shields the substrate and travels faster than this thin fringe.
                self.sand
                    .gust_traced(gust, |p| exposed(p, gust), |m| self.transfers.push(m))
            } else {
                0
            };
        }
        let settled = self
            .sand
            .tick_traced([0, 0], |_| false, |m| self.transfers.push(m));
        self.dirty |= self.moved > 0 || settled.slid + settled.fallen > 0;
        publish && std::mem::take(&mut self.dirty)
    }
}
