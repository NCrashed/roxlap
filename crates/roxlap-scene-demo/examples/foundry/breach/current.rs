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
            super::layout::inside(*p) && v.iter().all(|n| n.unsigned_abs() <= 2 * FULL)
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

// Extend the measured waterline into the volume occupied by an obstacle
// for buoyancy and surface reconstruction. Keep them out of the fluid grid.
impl Field {
    pub fn support(&mut self, mask: &super::Cells) -> Vec<(Pos, f32)> {
        let spans: Vec<_> = mask
            .iter()
            .filter_map(|&p| {
                let (span, edges) = self.perimeter(p, mask)?;
                Some((index(p)?, p, span, edges))
            })
            .collect();
        let mut skin = Vec::new();
        for (i, p, span, edges) in spans {
            // One wet edge can support a hull, but is insufficient evidence
            // to extend a visible surface across the dry side of a shore.
            if edges >= 2 {
                skin.push((p, ((span.bed_z - span.surface_z) / f64::from(SIZE)) as f32));
            }
            join(&mut self.columns[i], span);
        }
        skin
    }

    fn perimeter(&self, p: Pos, mask: &super::Cells) -> Option<(WaterColumn, usize)> {
        let top = f64::from(origin(p)[2]);
        let bed = top + f64::from(SIZE);
        let mut depth = 0.;
        let mut velocity = DVec3::ZERO;
        let mut total = 0.;
        let mut edges = 0;
        for (axis, sign) in [(0, 1), (0, -1), (1, 1), (1, -1)] {
            let mut q = p;
            while mask.contains(&q) {
                q[axis] += sign;
            }
            if let Some(w) = self.wet_edge(q, top, bed) {
                let weight = 1. / f64::from(q[axis].abs_diff(p[axis]));
                depth += (bed - w.surface_z.max(top)) * weight;
                velocity += w.velocity * weight;
                total += weight;
                edges += 1;
            }
        }
        (total > 0.).then(|| {
            (
                WaterColumn::new(bed - depth / total, bed, velocity / total),
                edges,
            )
        })
    }

    fn wet_edge(&self, p: Pos, top: f64, bed: f64) -> Option<WaterColumn> {
        self.columns[index(p)?]
            .iter()
            .copied()
            .find(|w| w.density > 0. && w.surface_z < bed && w.bed_z > top)
    }
}

// Match wet_runs: pack the depths of adjacent wet cells down to the
// bed. A partially filled cell directly under a hull can be a single
// quantum short of full. Splitting there hides the pool below the film.
// A whole dry cell or a solid floor still separates two pools.
fn join(column: &mut Vec<WaterColumn>, mut span: WaterColumn) {
    let cell = f64::from(SIZE);
    column.retain(|w| {
        if w.density == 0. || w.bed_z + cell <= span.surface_z || span.bed_z + cell <= w.surface_z {
            return true;
        }
        let a = w.bed_z - w.surface_z;
        let b = span.bed_z - span.surface_z;
        span.velocity = (w.velocity * a + span.velocity * b) / (a + b);
        span.bed_z = span.bed_z.max(w.bed_z);
        span.surface_z = span.bed_z - (a + b);
        false
    });
    column.push(span);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::breach::Cells;

    #[test]
    fn wet_edges_interpolate_depth_and_velocity_by_distance_on_both_axes() {
        let p = [4, 4, 9];
        let mask = Cells::from([p, [5, 4, 9], [4, 5, 9]]);
        let mut f = Field::default();
        f.refresh(&[], &[], &Flux::default());
        for (q, depth, speed) in [
            ([3, 4, 9], 1., DVec3::X),
            ([6, 4, 9], 2., DVec3::Y),
            ([4, 3, 9], 3., DVec3::NEG_Y),
            ([4, 6, 9], 4., DVec3::X * 4.),
        ] {
            f.columns[index(q).unwrap()].push(WaterColumn::new(160. - depth, 160., speed));
        }
        let (span, edges) = f.perimeter(p, &mask).unwrap();
        assert_eq!(edges, 4);
        assert_eq!(span.surface_z, 160. - 7. / 3.);
        assert_eq!(span.velocity, DVec3::new(1., -1. / 6., 0.));
        assert!(f.wet_edge([6, 4, 9], 154., 158.).is_none());
        assert!(f.wet_edge([6, 4, 9], 160., 164.).is_none());
        f.columns[index([6, 4, 9]).unwrap()][0].density = 0.;
        assert!(f.wet_edge([6, 4, 9], 156., 160.).is_none());
    }

    #[test]
    fn touching_layers_share_velocity_but_air_gaps_and_jets_stay_separate() {
        let mut jet = WaterColumn::new(154., 156., DVec3::X);
        jet.density = 0.;
        let mut column = vec![
            WaterColumn::new(140., 144., DVec3::X),
            WaterColumn::new(156., 160., DVec3::X * 3.),
            jet,
            WaterColumn::new(166., 168., DVec3::ZERO),
        ];
        join(&mut column, WaterColumn::new(154., 156., DVec3::Y * 6.));
        assert_eq!(column.len(), 4);
        let last = column.last().unwrap();
        assert_eq!((last.surface_z, last.bed_z), (154., 160.));
        assert_eq!(last.velocity, DVec3::new(2., 2., 0.));
        assert!(column.iter().any(|w| w.density == 0.));
    }

    #[test]
    fn a_partial_cell_under_a_hull_supports_the_combined_depth() {
        let quantum = f64::from(SIZE) / f64::from(FULL);
        for gap in [quantum, 0.5, 3.5] {
            let below = WaterColumn::new(120. + gap, 144., DVec3::X);
            let above = WaterColumn::new(119., 120., DVec3::Y);
            for (a, b) in [(below, above), (above, below)] {
                let mut column = vec![a];
                join(&mut column, b);
                assert_eq!(column.len(), 1);
                assert_eq!(column[0].bed_z, 144.);
                assert_eq!(column[0].surface_z, 119. + gap);
                assert_eq!(column[0].velocity.y, 1. / (25. - gap));
            }
        }
        let below = WaterColumn::new(124., 144., DVec3::ZERO);
        let above = WaterColumn::new(119., 120., DVec3::ZERO);
        for (a, b) in [(below, above), (above, below)] {
            let mut column = vec![a];
            join(&mut column, b);
            assert_eq!(column.len(), 2);
        }
    }
}
