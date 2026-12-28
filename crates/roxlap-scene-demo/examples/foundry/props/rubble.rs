//! One reversible terrain layer per scene. Probe one prop per completed
//! tick. Unsupported deposits take priority over adding new ones.
use super::{Works, cascade::on_ground, shards::is_grit};
use glam::DVec3;
use roxlap_physics::{Anchor, BodyId, PhysicsWorld, RubbleLayer, TerrainChipping, TerrainPiece};
use roxlap_scene::{GridId, GridTransform, RayHit, Scene};
use std::io;

pub(super) const MAX_STONE_CELLS: u32 = 8192;

pub(super) struct Pile {
    pub(super) layer: RubbleLayer,
    cursor: usize,
    ground: fn(glam::IVec3) -> bool,
}

impl Works {
    pub(super) fn enable_rubble(&mut self, scene: &mut Scene, grid: GridId) -> io::Result<()> {
        self.enable_rubble_in(
            scene,
            grid,
            super::cascade::rubble_region(),
            on_ground,
            crate::play::DEBRIS_STREAM,
        )
    }

    pub(super) fn enable_rubble_in(
        &mut self,
        scene: &mut Scene,
        grid: GridId,
        region: ([i32; 3], [u32; 3]),
        ground: fn(glam::IVec3) -> bool,
        stream: roxlap_physics::DebrisConfig,
    ) -> io::Result<()> {
        let mut layer = RubbleLayer::new(scene, grid)?;
        layer.enable_streaming(stream)?;
        scene.grid_mut(layer.grid()).unwrap().gpu_residency_hint = Some(region);
        self.rubble = Some(Pile {
            layer,
            cursor: 0,
            ground,
        });
        Ok(())
    }

    pub fn rubble_count(&self) -> usize {
        self.rubble.as_ref().map_or(0, |p| p.layer.len())
    }

    pub fn cached_stones(&self) -> usize {
        self.rubble.as_ref().map_or(0, |p| p.layer.archived())
    }

    pub fn stream_rubble(
        &mut self,
        world: &PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        anchors: &[Anchor],
    ) -> io::Result<bool> {
        let Some(pile) = &mut self.rubble else {
            return Ok(true);
        };
        let status = pile
            .layer
            .pump(world, scene, &mut chips.materials, anchors)?;
        Ok(status.blocking == 0)
    }

    pub fn is_rubble(&self, grid: GridId) -> bool {
        self.rubble.as_ref().is_some_and(|p| p.layer.grid() == grid)
    }

    pub fn lift_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        hit: RayHit,
    ) -> io::Result<Option<BodyId>> {
        let Some(pile) = &mut self.rubble else {
            return Ok(None);
        };
        if hit.grid != pile.layer.grid() {
            return Ok(None);
        }
        let Some(piece) = pile
            .layer
            .lift(world, scene, &mut chips.materials, hit.voxel)?
        else {
            return Ok(None);
        };
        let t = scene.grid(hit.grid).unwrap().transform;
        let slot = self.props.len();
        self.restore_rubble(world, t, vec![piece])?;
        Ok(self.props.get(slot).map(|p| p.id))
    }

    fn restore_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        t: GridTransform,
        pieces: Vec<TerrainPiece>,
    ) -> io::Result<()> {
        // Loose pieces retain their mass even when all cosmetic chip slots are full.
        let prepared = self.chip_batch(self.backend).prepare(&pieces, t, 0.)?;
        self.eject(world, t, pieces, prepared, |p| (p.as_dvec3(), DVec3::ZERO))
    }

    pub fn update_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<()> {
        if self.rubble.is_some() && !self.release_stone(world, scene, chips)? {
            self.settle_next(world, scene, chips)?;
        }
        Ok(())
    }

    pub(super) fn release_stone(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<bool> {
        let pile = self.rubble.as_mut().unwrap();
        let Some(cut) = pile.layer.release(world, scene, &mut chips.materials)? else {
            return Ok(false);
        };
        let t = scene.grid(pile.layer.grid()).unwrap().transform;
        self.restore_rubble(world, t, cut.pieces)?;
        Ok(true)
    }

    fn settle_next(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<()> {
        if self.props.is_empty() {
            return Ok(());
        }
        let pile = self.rubble.as_mut().unwrap();
        let index = pile.cursor % self.props.len();
        pile.cursor = index + 1;
        let prop = &mut self.props[index];
        if prop.fragment
            && world.body(prop.id).is_some_and(|b| b.sleeping)
            && is_grit(prop.kind, &prop.volume, MAX_STONE_CELLS + 1)
            && pile.layer.try_settle(
                world,
                scene,
                &mut chips.materials,
                &prop.debris(),
                pile.ground,
            )?
        {
            self.props.swap_remove(index);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        architecture::paint,
        edit::{PIVOT, Volume},
        props::{cascade::Arcade, stonework::GRANITE},
    };
    use glam::{DVec3, IVec3};
    use roxlap_physics::{Anchor, Config, PhysicsWorld, VoxelVolume};
    use roxlap_scene::GridTransform;

    impl super::Works {
        pub(crate) fn drop_test_stone(
            &mut self,
            world: &mut PhysicsWorld,
            pos: IVec3,
        ) -> super::BodyId {
            let mut v = VoxelVolume::default();
            for x in -2..=2 {
                for y in -2..=2 {
                    for z in 0..4 {
                        v.set_voxel(PIVOT + IVec3::new(x, y, z), Some(paint(0xb9_64_46)));
                    }
                }
            }
            v.fill_material(GRANITE);
            self.detach(
                world,
                GridTransform::identity(),
                pos,
                Volume::debris(v, 1.).unwrap(),
                DVec3::ZERO,
            )
            .unwrap();
            self.props.last().unwrap().id
        }
    }

    #[test]
    fn paving_receives_a_sleeping_stone_and_gives_it_back_after_an_undercut() {
        let mut world = PhysicsWorld::with_paged_terrain(Config {
            units_per_meter: crate::play::SCALE,
            ..Config::default()
        })
        .unwrap();
        let (mut scene, mut chips, mut works, arcade) = Arcade::build_temple(&mut world).unwrap();
        let id = scene.grids().next().unwrap().0;
        let pos = IVec3::new(-93, 0, 152);
        let live = works.drop_test_stone(&mut world, pos);
        let settle = |works: &mut crate::props::Works,
                      world: &mut PhysicsWorld,
                      scene: &mut roxlap_scene::Scene,
                      chips: &mut roxlap_physics::TerrainChipping| {
            let anchor = Anchor {
                center: pos.as_dvec3(),
                radius: 230.,
            };
            let start = std::time::Instant::now();
            for _ in 0..450 {
                while !world.step(scene, &[anchor]).unwrap().advanced {
                    assert!(start.elapsed().as_secs() < 10);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                works.update_rubble(world, scene, chips).unwrap();
                if works.rubble_count() > 0 {
                    break;
                }
            }
            assert_eq!(works.rubble_count(), 1);
        };
        settle(&mut works, &mut world, &mut scene, &mut chips);
        assert!(world.body(live).is_none());
        assert_eq!(works.fragments(), 0);
        let hit = scene.raycast(pos.as_dvec3(), DVec3::Z, 20.).unwrap();
        assert_ne!(hit.grid, id);
        assert_eq!(chips.materials.at(hit.grid, hit.voxel), GRANITE);
        assert_eq!(arcade.columns().count(), 20);
        let picked = works
            .lift_rubble(&mut world, &mut scene, &mut chips, hit)
            .unwrap()
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert!(world.body(picked).is_some());
        assert_eq!(works.fragments(), 1);
        settle(&mut works, &mut world, &mut scene, &mut chips);
        assert!(world.body(picked).is_none());
        assert_eq!(works.fragments(), 0);
        scene
            .grid_mut(id)
            .unwrap()
            .set_rect([-97, -4, 160].into(), [-89, 4, 167].into(), None);
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert_eq!(works.fragments(), 1);
        let stone = works.props.last().unwrap();
        assert_ne!(stone.id, live);
        assert_eq!(stone.volume.shape.count(), 100);
        assert!(
            stone
                .volume
                .grid
                .cells()
                .all(|(p, _)| stone.volume.grid.material(p) == Some(GRANITE))
        );
        assert!(!scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
    }
}
