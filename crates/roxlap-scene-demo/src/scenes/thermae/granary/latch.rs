//! The pinned door bears against a timber stop. Removing the buttress
//! changes its footprint. Only a published fracture releases the door.
use super::{
    super::hall::{self, FLOOR},
    bin::{Bin, FRONT},
};
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Config, Destruction, DestructionBudget, MasonryMaterial, PhysicsWorld, StructureConfig,
    StructureId, TerrainMaterials,
};
use roxlap_scene::{GridId, Scene};

pub const CENTRES: [i32; 2] = [-36, 36];
const TIMBER: MasonryMaterial = MasonryMaterial {
    mass_kg: 0.19,
    compression_n: 90_000.,
    tension_n: 55_000.,
};
fn stop(x: i32) -> IVec3 {
    IVec3::new(x + 14, FRONT * 2 + 2, FLOOR - 46)
}

pub struct Locks {
    pub braced: [bool; 2],
    grid: GridId,
    ids: [StructureId; 2],
    district: Destruction,
    world: PhysicsWorld,
    paint: TerrainMaterials,
}

impl Locks {
    pub fn new(scene: &mut Scene) -> Self {
        let grid = scene.grids().next().unwrap().0;
        let mut district = Destruction::new(DestructionBudget::default()).unwrap();
        let ids = CENTRES.map(|x| {
            let p = stop(x);
            let hi = p + IVec3::new(1, 5, 6);
            let g = scene.grid_mut(grid).unwrap();
            g.set_rect(p, hi, Some(hall::paint(hall::BRASS)));
            g.set_rect(p, p + IVec3::new(1, 0, 6), Some(hall::paint(hall::IRON)));
            district
                .register_structure(scene, grid, [p, hi], StructureConfig::new(TIMBER, hi.z))
                .unwrap()
        });
        Self {
            braced: [true; 2],
            grid,
            ids,
            district,
            world: PhysicsWorld::new(Config::default()).unwrap(),
            paint: TerrainMaterials::default(),
        }
    }

    pub fn unbrace(&mut self, scene: &mut Scene, i: usize) {
        let p = stop(CENTRES[i]);
        scene
            .grid_mut(self.grid)
            .unwrap()
            .set_rect(p + IVec3::Y, p + IVec3::new(1, 5, 6), None);
        self.braced[i] = false;
        self.district.wake(self.ids[i]);
    }

    fn load(&mut self, i: usize, b: &Bin) {
        let id = self.ids[i];
        if b.broken || !self.district.pending_forces(id).is_empty() {
            return;
        }
        let f = b.read.loads;
        // The middle thirteen columns push the door. The front wall takes
        // its share of total wall friction in proportion to perimeter.
        let force = DVec3::new(0., f.front_n * 13. / 19., f.friction_n * 13. / 64.);
        self.district
            .apply_force(id, stop(CENTRES[i]), force)
            .unwrap();
    }

    pub fn step(&mut self, scene: &mut Scene, bins: &mut [Bin; 2]) {
        if !self.world.step(scene, &[]).unwrap().advanced {
            return;
        }
        for (i, b) in bins.iter().enumerate() {
            self.load(i, b);
        }
        let result = self
            .district
            .step(&mut self.world, scene, &self.paint, &[], &[])
            .unwrap();
        for release in result.releases {
            let i = self
                .ids
                .iter()
                .position(|&id| id == release.structure)
                .unwrap();
            if !bins[i].broken {
                bins[i].fail();
            }
            for sliver in release.bodies {
                self.world.remove(sliver.body);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_fluids::granular::Bulk;
    use std::{thread, time::Duration};

    #[test]
    fn only_a_loaded_unbraced_door_fails() {
        let mut scene = hall::courtyard();
        let mut locks = Locks::new(&mut scene);
        let mut bins = [Bin::new(Bulk::Wheat), Bin::new(Bulk::Sand)];
        for _ in 0..180 {
            locks.step(&mut scene, &mut bins);
            thread::sleep(Duration::from_millis(1));
        }
        for id in locks.ids {
            let model = locks.district.model(id).unwrap();
            assert!(model.bearings().iter().all(|b| b.utilization < 1.));
        }
        assert!(bins.iter().all(|b| !b.broken));
        // The two locks have identical geometry but only one has a full bin.
        bins[1].toggle_gate();
        for _ in 0..800 {
            bins[1].step();
        }
        eprintln!(
            "Drained bin has {} kg, {} N front",
            bins[1].kg(bins[1].read.bin),
            bins[1].read.loads.front_n
        );
        assert!(bins[1].read.bin < bins[1].initial / 3);
        for i in 0..2 {
            locks.unbrace(&mut scene, i);
        }
        for _ in 0..240 {
            locks.step(&mut scene, &mut bins);
            thread::sleep(Duration::from_millis(1));
        }
        assert!(bins[0].broken);
        assert!(!bins[1].broken);
        assert_eq!(bins[0].bed.sample([0, FRONT, -25]), Some(0));
        assert_eq!(bins[1].bed.sample([0, FRONT, -25]), None);
    }
}
