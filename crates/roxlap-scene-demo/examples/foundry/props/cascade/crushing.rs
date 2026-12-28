//! A broken footing can still support weight after it leaves the terrain.
//! Sample before impact fracture edits the bodies. Give impacts priority.
use super::{OVERLOAD_SECONDS, SANDSTONE, STONE, Works};
use crate::{
    edit::PIVOT,
    props::{Kind, Prop},
};
use glam::IVec3;
use roxlap_physics::{BodyId, DT, Impact, PhysicsWorld, TerrainVoxel, VoxelPressure};
use roxlap_scene::GridTransform;
use std::{collections::HashMap, io};

struct Wear {
    site: VoxelPressure,
    damage: f64,
}

impl Wear {
    fn advance(old: Option<&Self>, site: VoxelPressure) -> Self {
        let damage = old
            .filter(|w| {
                w.site.normal == site.normal && (w.site.cell - site.cell).abs().max_element() <= 1
            })
            .map_or(0., |w| w.damage);
        // Fractured sandstone uses the lower bound of intact block strength.
        // Cap the rate so a single landing can never count as sustained load.
        let excess = site.newtons_per_face() / STONE.compression_n - 1.;
        Self {
            site,
            damage: damage + excess.min(3.) * DT / OVERLOAD_SECONDS,
        }
    }
}

#[derive(Default)]
pub(crate) struct Crushing {
    previous: HashMap<BodyId, Wear>,
    next: HashMap<BodyId, Wear>,
    patches: HashMap<(IVec3, IVec3), VoxelPressure>,
}

impl Crushing {
    fn peak(&mut self, world: &PhysicsWorld, prop: &Prop) -> Option<VoxelPressure> {
        self.patches.clear();
        let v = &prop.volume;
        for patch in world.voxel_pressures(prop.id, &v.grid, &v.shape) {
            if v.grid.material(patch.cell) != Some(SANDSTONE) {
                continue;
            }
            // One face can straddle two collider pages or four terrain chunks.
            self.patches
                .entry((patch.cell, patch.normal))
                .and_modify(|p| {
                    p.force_n += patch.force_n;
                    p.faces = p.faces.max(patch.faces);
                })
                .or_insert(patch);
        }
        self.patches
            .values()
            .copied()
            .filter(|p| p.newtons_per_face() > STONE.compression_n)
            .max_by(|a, b| {
                a.newtons_per_face()
                    .total_cmp(&b.newtons_per_face())
                    .then_with(|| a.cell.to_array().cmp(&b.cell.to_array()))
                    .then_with(|| a.normal.to_array().cmp(&b.normal.to_array()))
            })
    }

    fn sample(
        &mut self,
        world: &mut PhysicsWorld,
        works: &Works,
    ) -> Option<(usize, VoxelPressure)> {
        self.next.clear();
        let mut candidate = None;
        let mut worst = 1.;
        for (i, prop) in works.props.iter().enumerate() {
            let limit = works.fracture_budget.cells;
            if prop.kind != Kind::DEBRIS
                || (limit != 0 && prop.volume.shape.count() as usize > limit)
            {
                continue;
            }
            let Some(site) = self.peak(world, prop) else {
                continue;
            };
            world.keep_awake(prop.id);
            let wear = Wear::advance(self.previous.get(&prop.id), site);
            if wear.damage >= worst {
                candidate = Some((i, site));
                worst = wear.damage;
            }
            self.next.insert(prop.id, wear);
        }
        std::mem::swap(&mut self.previous, &mut self.next);
        candidate
    }

    pub fn contacts(
        &mut self,
        world: &mut PhysicsWorld,
        works: &mut Works,
        hits: &[Impact],
    ) -> io::Result<()> {
        if works.limit_secondary_splits() {
            self.previous.clear();
            // Always drain pending work and process the player's projectile.
            let direct: Vec<_> = hits
                .iter()
                .copied()
                .filter(|h| h.other.is_some() && h.other == works.shot)
                .collect();
            return works.fractures(world, &direct);
        }
        // Zero budget pauses dispatch. Keep sampling so a loaded face
        // does not sleep forever while its cut is waiting for a slot.
        let cut = self.sample(world, works);
        let busy = works.fracture_load().1 != 0
            || works.fracture_budget.bodies == 0
            || works.fracture_budget.cells == 0;
        works.fractures(world, hits)?;
        // A worker could have replaced the collider or an impact could have
        // split the body. Take a new reading on the next step in either case.
        if !busy
            && works.attempts == 0
            && let Some((index, site)) = cut
        {
            self.previous.remove(&works.props[index].id);
            works.attempts += 1;
            crush(world, works, index, site)?;
        }
        Ok(())
    }
}

fn crushed_cells(grid: &roxlap_physics::VoxelVolume, site: VoxelPressure) -> Vec<TerrainVoxel> {
    let radius = IVec3::splat(2);
    let mut dust = Vec::new();
    for (at, color) in grid.cells_in_box(site.cell - radius, site.cell + radius) {
        let offset = at - site.cell;
        if offset.dot(site.normal) <= 0
            && offset.length_squared() <= 5
            && grid.material(at) == Some(SANDSTONE)
        {
            dust.push(TerrainVoxel {
                at,
                color,
                material: SANDSTONE,
            });
        }
    }
    dust
}

fn crush(
    world: &mut PhysicsWorld,
    works: &mut Works,
    index: usize,
    site: VoxelPressure,
) -> io::Result<()> {
    let prop = &mut works.props[index];
    let volume = &mut prop.volume;
    let dust = crushed_cells(&volume.grid, site);
    if let Some(pool) = &mut works.dust {
        let pose = world.body(prop.id).unwrap();
        let t = GridTransform {
            origin: pose.position - pose.rotation * (PIVOT.as_dvec3() * volume.scale),
            rotation: pose.rotation,
            voxel_world_size: volume.scale,
        };
        let from = t.origin + t.rotation * ((site.cell.as_dvec3() + 0.5) * volume.scale);
        pool.emit(&dust, from, t, false);
    }
    if dust.len() == volume.grid.cells().len() {
        world.remove(prop.id);
        works.props.swap_remove(index);
    } else {
        let changes: Vec<_> = dust.iter().map(|c| c.at).collect();
        for &p in &changes {
            volume.grid.set_voxel(p, None);
        }
        let pieces = world.rebuild_volume(
            prop.id,
            &volume.grid,
            PIVOT.as_dvec3(),
            volume.scale,
            volume.kg_per_cell,
        )?;
        let extra = volume.accept_pieces(pieces, &changes);
        works.add_shards(world, Kind::DEBRIS, extra);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::Volume;
    use glam::DVec3;
    use roxlap_physics::{Config, VoxelVolume};
    use roxlap_scene::VoxColor;

    #[test]
    fn only_a_persistent_overload_on_the_same_face_can_crush_it() {
        let site = VoxelPressure {
            cell: PIVOT,
            normal: IVec3::Z,
            force_n: STONE.compression_n * 2.,
            faces: 1.,
        };
        let first = Wear::advance(None, site);
        assert!((first.damage - DT / OVERLOAD_SECONDS).abs() < 1e-10);
        let landed = Wear::advance(
            None,
            VoxelPressure {
                force_n: 1e6,
                ..site
            },
        );
        assert!((landed.damage - 3. * first.damage).abs() < 1e-10);
        let next = |cell, normal| {
            Wear::advance(
                Some(&first),
                VoxelPressure {
                    cell,
                    normal,
                    ..site
                },
            )
            .damage
        };
        assert_eq!(next(PIVOT + IVec3::X, IVec3::Z), first.damage * 2.);
        assert_eq!(next(PIVOT + IVec3::Y * 2, IVec3::Z), first.damage);
        assert_eq!(next(PIVOT, -IVec3::Z), first.damage);
    }

    #[test]
    fn a_spall_stays_inside_the_loaded_face_and_spares_granite() {
        let mut grid = VoxelVolume::default();
        for x in -2..=2 {
            for y in -2..=2 {
                for z in -2..=2 {
                    grid.set_voxel(IVec3::new(x, y, z), Some(VoxColor::rgb(140, 90, 35)));
                }
            }
        }
        grid.fill_material(SANDSTONE);
        grid.set_material(IVec3::NEG_X, super::super::GRANITE);
        let patch = crushed_cells(
            &grid,
            VoxelPressure {
                cell: IVec3::ZERO,
                normal: IVec3::X,
                force_n: 222.,
                faces: 1.,
            },
        );
        let removed = |p| patch.iter().any(|c| c.at == p);
        assert!(removed(IVec3::ZERO));
        assert!(removed(IVec3::new(-2, 1, 0)));
        assert!(!removed(IVec3::new(-2, 1, 1)));
        assert!(!removed(IVec3::X));
        assert!(!removed(IVec3::NEG_X));
    }

    #[test]
    fn small_secondary_stone_leaves_no_collider_unless_the_player_holds_it() {
        use roxlap_physics::{Anchor, Attachment, Joint};
        for held in [false, true] {
            let mut world = PhysicsWorld::new(Config::default()).unwrap();
            let mut works = Works::default();
            let mut bar = VoxelVolume::default();
            // The five-cell pressure cut leaves 32 cells on the left, 31 on the right.
            for x in -34..=33 {
                bar.set_voxel(PIVOT + IVec3::X * x, Some(VoxColor::rgb(120, 98, 57)));
            }
            bar.fill_material(SANDSTONE);
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::ZERO,
                    Volume::debris(bar, 1.).unwrap(),
                    DVec3::ZERO,
                )
                .unwrap();
            let main = works.props[0].id;
            let at = DVec3::new(8.5, 0.5, 0.5);
            let grip = held.then(|| {
                world
                    .connect(
                        Attachment::World(at),
                        Attachment::Local(main, at),
                        Joint::Ball,
                    )
                    .unwrap()
            });
            crush(
                &mut world,
                &mut works,
                0,
                VoxelPressure {
                    cell: PIVOT,
                    normal: IVec3::Z,
                    force_n: 200.,
                    faces: 1.,
                },
            )
            .unwrap();
            assert_eq!(works.fragments(), 1 + usize::from(held));
            assert_eq!(works.count(main), 32);
            let here = [Anchor {
                center: DVec3::ZERO,
                radius: 100.,
            }];
            assert!(
                world
                    .step(&roxlap_scene::Scene::new(), &here)
                    .unwrap()
                    .advanced
            );
            let right = world.ray(at - DVec3::Z * 3., DVec3::Z, 5., None);
            assert_eq!(right.is_some(), held);
            if let Some(grip) = grip {
                let piece = right.unwrap().body.unwrap();
                assert_eq!(works.count(piece), 31);
                assert!(
                    matches!(world.joint_attachments(grip), Some([_,Attachment::Local(id,_)]) if id == piece)
                );
            }
        }
    }

    #[test]
    fn a_crushed_shim_leaves_no_invisible_collider() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        let mut grid = VoxelVolume::default();
        grid.set_voxel(PIVOT, Some(VoxColor::rgb(120, 98, 57)));
        grid.fill_material(SANDSTONE);
        works
            .detach(
                &mut world,
                GridTransform::identity(),
                IVec3::ZERO,
                Volume::debris(grid, 1.).unwrap(),
                DVec3::ZERO,
            )
            .unwrap();
        let id = works.props[0].id;
        crush(
            &mut world,
            &mut works,
            0,
            VoxelPressure {
                cell: PIVOT,
                normal: IVec3::Z,
                force_n: 200.,
                faces: 1.,
            },
        )
        .unwrap();
        assert_eq!(works.fragments(), 0);
        assert!(world.body(id).is_none());
    }
}
