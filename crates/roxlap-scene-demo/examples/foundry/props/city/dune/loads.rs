//! Gravity over a supported face and dry lateral earth pressure. Use the
//! workshop's mass scale for stone as well as sand. A full burial is a
//! load case for the district solver, never a scripted demolition.
use super::{Basin, PITCH, SITES, sand::burden};
use glam::{DVec3, IVec3};
use roxlap_fluids::granular::{Drift, Pos};
use roxlap_physics::{Destruction, StructureId};
use std::io;

pub(super) const WEIGHT: f64 =
    crate::edit::DEBRIS_KG_PER_CELL * (PITCH * PITCH * PITCH) as f64 * 9.81;
const LATERAL: f64 = 0.36;

pub(super) fn force(d: &Drift, [x, y, z]: Pos) -> DVec3 {
    let side = |u, v| burden(d, [u, v, z]);
    DVec3::new(
        LATERAL * (side(x - 1, y) - side(x + 1, y)),
        LATERAL * (side(x, y - 1) - side(x, y + 1)),
        burden(d, [x, y, z - 1]),
    ) * WEIGHT
}

#[derive(Default, Clone, Copy)]
struct Patch {
    net: DVec3,
    peak: f64,
    contact: IVec3,
}
impl Patch {
    fn add(&mut self, cell: IVec3, f: DVec3) {
        self.net += f;
        if f.length_squared() > self.peak {
            self.peak = f.length_squared();
            self.contact = cell;
        }
    }
}

impl Basin {
    // At most one site per tick. Resolve opposing loads, but keep the
    // four corners distinct so an asymmetric drift can turn a roof.
    pub(in crate::props::city) fn pressure(
        &self,
        district: &mut Destruction,
        ids: &[StructureId],
    ) -> io::Result<()> {
        let i = (self.field.storm.clock % 60) as usize;
        let Some(plot) = SITES.get(i) else {
            return Ok(());
        };
        let id = ids[i];
        if !district.pending_forces(id).is_empty() {
            return Ok(());
        }
        let mut patches = [Patch::default(); 4];
        let [lo, hi] = plot.bounds();
        for &(p, at) in self.field.walls() {
            if at.cmpge(lo).all() && at.cmple(hi).all() {
                let k = usize::from(at.x >= plot.centre.x) * 2 + usize::from(at.y >= plot.centre.y);
                patches[k].add(at, force(&self.field.sand, p));
            }
        }
        for patch in patches {
            if patch.net.length() > WEIGHT * 16. {
                district.apply_force(id, patch.contact, patch.net)?;
            }
        }
        Ok(())
    }
}
