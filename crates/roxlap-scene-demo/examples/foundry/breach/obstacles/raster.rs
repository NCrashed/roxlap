//! Count the union at terrain-voxel resolution, then round it to fluid
//! cells. A rigid body's bounding box alone would seal every opening.
use super::{BodyId, Cells, FluidWorld, Pos, Solid, layout};
use glam::{DMat3, DVec3, IVec3};
use layout::{END, SIZE, START};

const MIN: Pos = [START[0], START[1], -1];
const WIDTH: i32 = END[0] - MIN[0];
const ROWS: i32 = END[1] - MIN[1];
pub(super) const CAPACITY: usize = (WIDTH * ROWS * (END[2] - MIN[2])) as usize;
const EXTENT: IVec3 = IVec3::new(WIDTH * SIZE, ROWS * SIZE, (END[2] + 1) * SIZE);
const _: () = assert!(SIZE == 4);

#[derive(Default)]
pub(super) struct Raster {
    bits: Vec<u64>,
    touched: Vec<(usize, Pos, BodyId)>,
    pub owners: std::collections::BTreeMap<Pos, BodyId>,
}

impl Raster {
    pub fn capture(&mut self, w: &FluidWorld, bodies: &[Solid], old: &Cells) -> Cells {
        self.bits.resize(CAPACITY, 0);
        self.owners.clear();
        for b in bodies {
            let origin = b.position - DVec3::from_array(layout::origin(MIN).map(f64::from));
            let axes = DMat3::from_quat(b.rotation);
            for [lo, hi] in b.shape.local_boxes_in(DVec3::NEG_INFINITY, DVec3::INFINITY) {
                self.paint(b.id, origin, axes, lo, hi);
            }
        }
        let mut cells = Cells::new();
        for (i, p, id) in self.touched.drain(..) {
            let n = std::mem::take(&mut self.bits[i]).count_ones();
            let held = old.contains(&p);
            if covered(p, n, held) && (held || w.sample(p).is_some()) {
                cells.insert(p);
                // One recipient per rounded cell, even for overlapping hulls.
                self.owners.insert(p, id);
            }
        }
        cells
    }

    fn paint(&mut self, id: BodyId, origin: DVec3, axes: DMat3, lo: DVec3, hi: DVec3) {
        let center = origin + axes * ((lo + hi) * 0.5);
        let half = axes.abs() * ((hi - lo) * 0.5);
        let from = (center - half).floor().as_ivec3().max(IVec3::ZERO);
        let end = (center + half).ceil().as_ivec3().min(EXTENT);
        let inverse = axes.transpose();
        for z in from.z..end.z {
            for y in from.y..end.y {
                for x in from.x..end.x {
                    let p = IVec3::new(x, y, z);
                    let local = inverse * (p.as_dvec3() + 0.5 - origin);
                    if local.cmpge(lo).all() && local.cmplt(hi).all() {
                        self.include(p, id);
                    }
                }
            }
        }
    }

    fn include(&mut self, p: IVec3, id: BodyId) {
        let q = p / SIZE;
        let i = ((q.z * ROWS + q.y) * WIDTH + q.x) as usize;
        if self.bits[i] == 0 {
            self.touched
                .push((i, (q + IVec3::from(MIN)).to_array(), id));
        }
        let r = p % SIZE;
        self.bits[i] |= 1 << (r.x + SIZE * (r.y + SIZE * r.z));
    }
}

// Stagger four thresholds so a one-voxel draft across a 2×2 patch
// displaces one cell, not zero or four. Retain four samples of hysteresis.
fn covered([x, y, _]: Pos, n: u32, held: bool) -> bool {
    let threshold = [[8, 40], [56, 24]][(y & 1) as usize][(x & 1) as usize];
    n >= if held { threshold - 4 } else { threshold + 4 }
}
