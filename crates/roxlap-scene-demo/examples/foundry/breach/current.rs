//! One water tick supplies two rigid-body steps. Measure signed face flux
//! before projection so a steady current survives an unchanged water level.
use super::{
    FULL, FluidWorld, Pos, WaterJet,
    layout::{END, SIZE, START, origin},
};
use glam::DVec3;
use roxlap_physics::WaterColumn;
use std::collections::BTreeMap;

const SPEED: f64 = SIZE as f64 / FluidWorld::STEP;
const WIDTH: usize = (END[0] - START[0]) as usize;
const ROWS: usize = (END[1] - START[1]) as usize;

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct Flux(BTreeMap<Pos, [i32; 2]>);

impl Flux {
    pub fn record(&mut self, a: Pos, b: Pos, n: u32) {
        if a[2] == b[2] {
            for p in [a, b] {
                let v = self.0.entry(p).or_default();
                v[0] += (b[0] - a[0]) * n as i32;
                v[1] += (b[1] - a[1]) * n as i32;
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn valid(&self) -> bool {
        self.0.iter().all(|(p, v)| {
            (0..3).all(|i| (START[i]..END[i]).contains(&p[i]))
                && v.iter().all(|n| n.unsigned_abs() <= 2 * FULL)
        })
    }

    fn velocity(&self, [x, y, z]: Pos, depth: f64) -> DVec3 {
        // Average the two faces on each axis. Sum only this contiguous
        // run, never the pool above a stone roof. Limit shallow-film speed.
        let mut net = DVec3::ZERO;
        for i in 0..depth.ceil() as i32 {
            if let Some(&[u, v]) = self.0.get(&[x, y, z - i]) {
                net += DVec3::new(f64::from(u), f64::from(v), 0.);
            }
        }
        let cells = net / (2. * f64::from(FULL) * depth.max(0.5));
        cells.clamp_length_max(1.) * SPEED
    }
}

fn index([x, y, _]: Pos) -> Option<usize> {
    if !(START[0]..END[0]).contains(&x) || !(START[1]..END[1]).contains(&y) {
        return None;
    }
    Some((y - START[1]) as usize * WIDTH + (x - START[0]) as usize)
}

#[derive(Default)]
pub(super) struct Field {
    columns: Vec<Vec<WaterColumn>>,
}

impl Field {
    pub fn refresh(&mut self, runs: &[(Pos, f32)], jets: &[WaterJet], flux: &Flux) {
        self.columns.resize_with(WIDTH * ROWS, Vec::new);
        self.columns.iter_mut().for_each(Vec::clear);
        for &(foot, height) in runs {
            let bed = f64::from(origin(foot)[2] + SIZE);
            let depth = f64::from(height);
            self.columns[index(foot).unwrap()].push(WaterColumn::new(
                bed - depth * f64::from(SIZE),
                bed,
                flux.velocity(foot, depth),
            ));
        }
        for jet in jets {
            self.add_jet(jet);
        }
    }

    fn add_jet(&mut self, jet: &WaterJet) {
        let [a, b] = jet.segment().map(DVec3::from_array);
        let mid = (a + b) * 0.5;
        let delta = b - a;
        if delta == DVec3::ZERO {
            return; // A parked parcel is waiting for room to land.
        }
        let z = f64::from(origin([0; 3])[2]) + mid.z * f64::from(SIZE);
        // Spread the segment over one cell in XY with the same volume.
        let r = 0.5 * f64::from(SIZE) * f64::from(jet.water()) / f64::from(FULL);
        let i = index(mid.floor().as_ivec3().to_array()).unwrap();
        let mut stream = WaterColumn::new(z - r, z + r, delta * SPEED);
        stream.density = 0.; // No hydrostatic support in free flight.
        self.columns[i].push(stream);
    }

    pub fn sample(&self, point: DVec3) -> Option<WaterColumn> {
        let rel = (point - DVec3::from_array(origin([0; 3]).map(f64::from))) / f64::from(SIZE);
        let i = index(rel.floor().as_ivec3().to_array())?;
        // A probe may straddle a surface while its centre is still dry.
        self.columns.get(i)?.iter().copied().min_by(|a, b| {
            let distance = |w: &WaterColumn| (w.surface_z - point.z).max(point.z - w.bed_z);
            distance(a).total_cmp(&distance(b))
        })
    }
}
