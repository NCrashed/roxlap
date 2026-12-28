//! A charge at the sanctuary starts a travelling failure of the paving.
//! Only the eight courses of paving are prescribed. The masonry solver
//! releases the structures which lose their last contact with it.
use super::{Arcade, CutMask, DVec3, FractureAction, IVec3, PhysicsWorld, temple::PAVING};
use crate::{edit::PIVOT, play::SCALE, props::Prop};
use serde::{Deserialize, Serialize};
use std::io;

const STRIDE: i32 = 6;
const WIDTH: i32 = PAVING[1].x - PAVING[0].x + 1;
const TAIL: i32 = 12;
const END: i32 = WIDTH + TAIL;
const DELAY: u8 = 72;

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Wave {
    front: i32,
    delay: u8,
}

fn offset(y: i32) -> i32 {
    // The crack runs out along the centre aisle, then into both wings.
    let seam = y.div_euclid(5);
    y.abs() / 14 + ((seam * 17) ^ (seam * 13)).rem_euclid(5)
}

// The footing slides with the ground shock. Apply the impulse at its
// lower face so the solver, mass distribution and contacts decide the fall.
// A broken shaft still gets its own foot. Flat stairs and slabs just drop.
fn shear(lo: IVec3, hi: IVec3) -> Option<(DVec3, DVec3)> {
    let span = hi - lo + IVec3::ONE;
    if span.z < 15 || span.z <= span.x.max(span.y) {
        return None;
    }
    let foot = lo.as_dvec3() + span.as_dvec3() * DVec3::new(0.5, 0.5, 1.);
    let seam = f64::from((lo.x * 17 + lo.y * 11 + lo.z * 13).rem_euclid(19)) / 9. - 1.;
    Some((foot, DVec3::new(-1.25 + 0.23 * seam, 1.65 * seam, 0.)))
}

pub(super) fn shake(world: &mut PhysicsWorld, released: &[Prop]) -> io::Result<()> {
    for p in released {
        let v = &p.volume;
        let (lo, hi) = v
            .grid
            .cells()
            .fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (at, _)| {
                (lo.min(at), hi.max(at))
            });
        let pose = world.body(p.id).unwrap();
        let origin = pose.position.as_ivec3() - PIVOT;
        if let Some((point, speed)) = shear(origin + lo, origin + hi) {
            let mass = v.kg_per_cell * f64::from(v.shape.count());
            world.apply_impulse_at(p.id, speed * (mass * SCALE), point)?;
        }
    }
    Ok(())
}

impl Wave {
    pub(super) fn ready(&mut self) -> bool {
        if self.delay > 0 {
            self.delay -= 1;
            return false;
        }
        self.front < END
    }

    pub(super) fn mask(self) -> CutMask {
        let mut mask = Vec::new();
        // Keep sections of the tiled surface as real falling flagstones.
        // Vary their position along the fracture, including the sun mosaic.
        let slab = ((self.front / STRIDE) * 47).rem_euclid(157) - 78;
        for y in PAVING[0].y..=PAVING[1].y {
            let at = self.front - offset(y);
            for i in at.max(0)..(at + STRIDE).min(WIDTH) {
                let x = PAVING[1].x - i;
                for z in PAVING[0].z..=PAVING[1].z {
                    let action = if (y - slab).abs() <= 9 && z < PAVING[0].z + 4 {
                        FractureAction::Detach(1)
                    } else {
                        FractureAction::Crush
                    };
                    mask.push((IVec3::new(x, y, z), action));
                }
            }
        }
        mask
    }

    pub(super) fn advance(&mut self) {
        self.front = (self.front + STRIDE).min(END);
        self.delay = 3;
    }
}

impl Arcade {
    pub(super) fn start_wave(&mut self) {
        self.wave.get_or_insert(Wave {
            front: 0,
            delay: DELAY,
        });
    }

    /// Committed progress only. A stale background cut never skips ground.
    pub fn collapse_progress(&self) -> Option<i32> {
        self.wave.map(|w| w.front * 100 / END)
    }

    pub fn foundation(&self) -> Option<(super::GridId, i32)> {
        self.collapse_progress().map(|n| (self.grid, n))
    }

    /// Scan the source grid only. The reversible rubble layer, bodies and
    /// lower rock bed are intentionally outside the original construction.
    pub fn remaining_masonry(grid: &super::Grid) -> usize {
        let mut cells = 0;
        for (&key, chunk) in &grid.chunks {
            let base = roxlap_scene::voxel_global(key, glam::UVec3::ZERO);
            let end = PAVING[1].z + 1 - base.z;
            let view = roxlap_core::GridView::from_single_vxl(chunk);
            for x in 0..roxlap_scene::CHUNK_SIZE_XY {
                for y in 0..roxlap_scene::CHUNK_SIZE_XY {
                    view.for_each_run(x, y, |top, bot| {
                        cells += (bot.min(end) - top).max(0) as usize;
                    });
                }
            }
        }
        cells
    }

    pub(super) fn read_wave(
        &mut self,
        input: &mut roxlap_physics::checkpoint::Reader,
    ) -> io::Result<()> {
        self.wave = input.read()?;
        if let Some(w) = self.wave
            && (!self.is_temple() || !(0..=END).contains(&w.front) || w.delay > DELAY)
        {
            return Err(io::Error::other("invalid foundation collapse"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_court_loads_without_a_wave_and_gets_a_rock_bed() {
        use roxlap_physics::checkpoint::{Reader, Writer};

        let mut world =
            PhysicsWorld::with_paged_terrain(roxlap_physics::Config::default()).unwrap();
        let (mut scene, _, _, mut court) = Arcade::build_temple(&mut world).unwrap();
        let floor = IVec3::new(-90, 0, 160);
        let bed = floor.with_z(176);
        let grid = scene.grid_mut(court.grid).unwrap();
        grid.set_voxel(floor, None);
        grid.set_voxel(bed, None);

        // Version 1 placed patch damage directly after the request queue.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1");
        let mut out = Writer::create(&path).unwrap();
        out.write(&court.requests).unwrap();
        for patch in &court.patches {
            patch.model.save_damage(&mut out).unwrap();
        }
        out.commit().unwrap();

        court.repair_legacy_ground(&mut scene);
        court.rebind(&mut scene, None).unwrap();
        let mut input = Reader::open(&path).unwrap();
        court.load_damage(&mut input, 1).unwrap();
        input.finish().unwrap();
        assert_eq!(court.collapse_progress(), None);
        let grid = scene.grid(court.grid).unwrap();
        assert!(!grid.voxel_solid(floor));
        assert!(grid.voxel_solid(bed));
    }

    #[test]
    fn foundation_shear_tips_a_column_without_deleting_it_or_kicking_the_stairs() {
        let size = IVec3::new(9, 9, 30);
        let at = IVec3::new(-82, -73, 130);
        let (_, force) = shear(at, at + size - IVec3::ONE).unwrap();
        assert!(force.x < 0. && force.z == 0.);
        assert!(force.length() > 0.9 && force.length() < 2.5);
        assert!(shear(at, at + IVec3::new(30, 26, 6)).is_none());
        assert!(shear(at, at + IVec3::new(5, 5, 10)).is_none());
    }

    #[test]
    fn foundation_wave_covers_the_paving_once_and_stops_at_the_subsoil() {
        let mut w = Wave {
            front: 0,
            delay: DELAY,
        };
        let mut seen = std::collections::HashSet::new();
        let mut slabs = 0;
        for _ in 0..400 {
            if w.ready() {
                let mask = w.mask();
                assert!(!mask.is_empty());
                assert!(mask.len() <= STRIDE as usize * 239 * 8);
                for (p, action) in mask {
                    assert!(p.cmpge(PAVING[0]).all() && p.cmple(PAVING[1]).all());
                    if matches!(action, FractureAction::Detach(_)) {
                        slabs += 1;
                        assert!(p.z < PAVING[0].z + 5);
                    }
                    assert!(seen.insert(p));
                }
                w.advance();
            }
        }
        assert_eq!(
            seen.len(),
            (PAVING[1] - PAVING[0] + IVec3::ONE).element_product() as usize
        );
        assert_eq!(w.front, END);
        assert!(slabs > 12_000 && slabs < 32_000);
    }
}
