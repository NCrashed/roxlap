//! Small stone fragments can become particles after a fracture or a slow
//! landing on the paving. Live attachments keep their colliders.
use super::{
    BodyId, Kind, PIVOT, PhysicsWorld, Volume, Works,
    stonework::{CERAMIC, GRANITE, SANDSTONE},
};
use glam::Vec3;
use roxlap_physics::BodyState;
use roxlap_render::Rgb;

pub(super) fn is_grit(kind: Kind, volume: &Volume, min: u32) -> bool {
    kind == Kind::DEBRIS
        && volume.shape.count() < min
        && volume
            .grid
            .cells()
            .all(|(p, _)| matches!(volume.grid.material(p), Some(SANDSTONE | GRANITE | CERAMIC)))
}

// A thin shaft or lintel can have less volume than a compact chip.
// Measure actual occupied cells, independent of the model's bake pivot.
pub(super) fn small_chip(points: impl Iterator<Item = glam::IVec3>) -> bool {
    let (mut lo, mut hi) = (glam::IVec3::MAX, glam::IVec3::MIN);
    for p in points {
        lo = lo.min(p);
        hi = hi.max(p);
        if (hi - lo).max_element() >= 12 {
            return false;
        }
    }
    true
}

pub(super) fn particle(kind: Kind, volume: &Volume, min: u32) -> bool {
    is_grit(kind, volume, min)
        && (volume.shape.count() < 32 || small_chip(volume.grid.cells().map(|(p, _)| p)))
}

pub(super) struct Spray {
    pub sites: Vec<([f32; 3], Rgb)>,
    pub center: [f32; 3],
    pub scale: f32,
}

pub(super) fn sample(body: BodyState, volume: &Volume) -> Spray {
    let cells = volume.grid.cells();
    let stride = cells.len().div_ceil(4);
    let sites: Vec<_> = cells
        .step_by(stride)
        .map(|(p, color)| {
            let local = (p.as_dvec3() - PIVOT.as_dvec3() + 0.5) * volume.scale;
            let world = body.position + body.rotation * local;
            (world.as_vec3().to_array(), color.rgb_part())
        })
        .collect();
    let n = sites.len() as f32;
    let center = sites
        .iter()
        .map(|(p, _)| Vec3::from_array(*p))
        .sum::<Vec3>()
        / n;
    // Keep roughly the original volume with at most four bouncing grains.
    let scale = volume.scale as f32 * (volume.shape.count() as f32 / n).cbrt();
    Spray {
        sites,
        center: center.to_array(),
        scale,
    }
}

impl Works {
    // During a temple collapse, a qualifying fracture can consume a small
    // remnant outright, even if it used to be the largest piece of a split.
    pub(super) fn remnant_limit(&self) -> u32 {
        if self.secondary.is_some() && self.fragments() > 32 {
            self.shard_limit() / 2
        } else {
            0
        }
    }

    // A real landing must precede retirement. The host supplies only slow
    // contacts on the paving, never a slab still resting on a gallery.
    pub(super) fn settle_stone(
        &mut self,
        world: &mut PhysicsWorld,
        grounded: impl Iterator<Item = BodyId>,
    ) {
        let Some(limit) = self.landing_limit() else {
            return;
        };
        let landed: std::collections::HashSet<_> = grounded.collect();
        let mut candidates: Vec<_> = self
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                p.fragment
                    && p.volume.shape.count() < limit
                    && landed.contains(&p.id)
                    && !self.splitting.iter().any(|job| job.body() == p.id)
            })
            .map(|(i, p)| (p.volume.shape.count(), i))
            .collect();
        candidates.sort_unstable();
        for (_, index) in candidates {
            if self.crumble(world, index, limit) {
                break;
            }
        }
    }

    pub(super) fn crumble(&mut self, world: &mut PhysicsWorld, index: usize, limit: u32) -> bool {
        let p = &self.props[index];
        if !p.fragment || !particle(p.kind, &p.volume, limit) {
            return false;
        }
        let Some(pose) = world.remove_if_unattached(p.id) else {
            return false;
        };
        let gone = self.props.swap_remove(index);
        if let Some(pool) = &mut self.dust {
            pool.shard(pose, &gone.volume);
        }
        true
    }

    pub(super) fn add_shards(
        &mut self,
        world: &mut PhysicsWorld,
        kind: Kind,
        pieces: impl IntoIterator<Item = (BodyId, Volume)>,
    ) {
        let limit = self.shard_limit();
        for (id, volume) in pieces {
            // Rapier has just rebound the joints. Never discard an endpoint,
            // even if the player picked up the stone while the worker ran.
            if particle(kind, &volume, limit)
                && let Some(body) = world.remove_if_unattached(id)
            {
                if let Some(dust) = &mut self.dust {
                    dust.shard(body, &volume);
                }
            } else {
                self.add_fragment(kind, id, volume);
            }
        }
    }

    pub fn particles(&self) -> usize {
        self.dust.as_ref().map_or(0, |d| d.pool.particle_count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DQuat, DVec3, IVec3};
    use roxlap_physics::{Config, Impact, VoxelVolume};
    use roxlap_scene::{GridTransform, VoxColor};

    fn bar(xs: std::ops::Range<i32>, material: u8, scale: f64) -> Volume {
        let mut grid = VoxelVolume::default();
        for x in xs {
            grid.set_voxel(PIVOT + IVec3::X * x, Some(VoxColor::rgb(x as u8, 77, 12)));
        }
        grid.fill_material(material);
        Volume::debris(grid, scale).unwrap()
    }

    fn block(size: IVec3) -> Volume {
        let mut grid = VoxelVolume::default();
        for x in 0..size.x {
            for y in 0..size.y {
                for z in 0..size.z {
                    grid.set_voxel(
                        PIVOT + IVec3::new(x, y, z),
                        Some(VoxColor::rgb(202, 137, 83)),
                    );
                }
            }
        }
        grid.fill_material(SANDSTONE);
        Volume::debris(grid, 1.).unwrap()
    }

    #[test]
    fn falling_column_keeps_its_solid_shaft_on_the_paving_under_pressure() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        for _ in 0..24 {
            works.observe_destruction_time(std::time::Duration::from_millis(32));
        }
        for i in 0..37 {
            let v = if i == 0 {
                block(IVec3::new(7, 7, 25))
            } else {
                bar(0..32, SANDSTONE, 1.)
            };
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::Y * i * 12,
                    v,
                    DVec3::ZERO,
                )
                .unwrap();
        }
        assert!(!works.limit_secondary_splits());
        for i in 37..48 {
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::Y * i * 12,
                    bar(0..32, SANDSTONE, 1.),
                    DVec3::ZERO,
                )
                .unwrap();
        }
        assert!(works.limit_secondary_splits());
        let shaft = works.props[0].id;
        works.settle_stone(&mut world, [shaft].into_iter());
        assert!(
            world.body(shaft).is_some(),
            "an entire shaft vanished on landing"
        );
        assert_eq!(works.count(shaft), 1225);
        assert!(!works.crumble(&mut world, 0, works.remnant_limit()));
        works.set_min_shard_cells(0);
        assert!(!works.limit_secondary_splits());
        for size in [
            IVec3::new(5, 5, 13),
            IVec3::new(5, 5, 14),
            IVec3::new(1, 21, 5),
            IVec3::new(12, 4, 10),
        ] {
            let v = block(size);
            assert_eq!(particle(Kind::DEBRIS, &v, 512), size.max_element() <= 12);
        }
    }

    #[test]
    fn only_secondary_stone_below_the_threshold_becomes_grit() {
        let mut v = bar(0..31, GRANITE, 1.);
        assert!(is_grit(Kind::DEBRIS, &v, 32));
        assert!(!is_grit(Kind::DEBRIS, &v, 31));
        assert!(!is_grit(Kind::STONE, &v, 32));
        v.grid
            .set_material(PIVOT + IVec3::X, super::super::stonework::TIMBER);
        assert!(!is_grit(Kind::DEBRIS, &v, 32));
    }

    #[test]
    fn grains_sample_the_rotated_voxel_centres_and_keep_their_colour_and_volume() {
        let pose = BodyState {
            position: DVec3::new(1., 2., 3.),
            rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            velocity: DVec3::ZERO,
            sleeping: false,
            suspended: false,
        };
        let spray = sample(pose, &bar(-2..6, GRANITE, 2.));
        assert_eq!(spray.sites.len(), 4);
        for (i, (p, colour)) in spray.sites.iter().enumerate() {
            let x = 2 * i as i32 - 2;
            assert!(Vec3::from_array(*p).distance(Vec3::new(0., 3. + 2. * x as f32, 4.)) < 1e-5);
            assert_eq!(*colour, VoxColor::rgb(x as u8, 77, 12).rgb_part());
        }
        assert!(Vec3::from_array(spray.center).distance(Vec3::new(0., 5., 4.)) < 1e-5);
        assert!((spray.scale.powi(3) * 4. - 64.).abs() < 1e-4);
        let one = sample(pose, &bar(0..1, SANDSTONE, 0.5));
        assert_eq!(one.sites.len(), 1);
        assert_eq!(one.scale, 0.5);
    }

    #[test]
    fn early_landing_keeps_large_shards_until_the_court_is_crowded() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        assert_eq!(works.shard_limit(), 32);
        works.secondary = Some(0);
        for i in 0..16 {
            assert_eq!(works.shard_limit(), 192);
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::Y * i * 4,
                    bar(0..32, SANDSTONE, 1.),
                    DVec3::ZERO,
                )
                .unwrap();
        }
        assert_eq!(works.shard_limit(), 256);
        works.set_min_shard_cells(0);
        assert_eq!(works.shard_limit(), 0);
    }

    #[test]
    fn debris_budget_preserves_first_impacts_and_only_retires_smaller_landed_stones() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        for _ in 0..24 {
            works.observe_destruction_time(std::time::Duration::from_millis(32));
        }
        for i in 0..37 {
            if i == 15 {
                assert_eq!(works.shard_limit(), 192);
            }
            let count = match i {
                0 => IVec3::new(4, 6, 8),
                1 => IVec3::new(4, 6, 7),
                _ => IVec3::new(4, 4, 2),
            };
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::Y * i * 4,
                    block(count),
                    DVec3::ZERO,
                )
                .unwrap();
        }
        assert_eq!(works.shard_limit(), 512);
        let ids = works.bodies(Kind::DEBRIS);
        works.settle_stone(&mut world, [ids[0]].into_iter());
        assert_eq!(works.fragments(), 37);
        works.settle_stone(&mut world, [ids[0], ids[1]].into_iter());
        assert!(world.body(ids[1]).is_none());
        assert!(world.body(ids[0]).is_some());
        assert!(world.body(ids[2]).is_some());
        works.settle_stone(&mut world, [ids[2]].into_iter());
        assert_eq!(works.fragments(), 36);
    }

    #[test]
    fn mass_collapse_retires_one_small_grounded_stone_and_keeps_joint_endpoints() {
        use roxlap_physics::{Attachment, Joint};
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        let mut ids = Vec::new();
        for i in 0..82 {
            let count = if i == 2 {
                IVec3::new(4, 6, 4)
            } else {
                IVec3::new(3, 3, 3 + i % 5)
            };
            works
                .detach(
                    &mut world,
                    GridTransform::identity(),
                    IVec3::Y * i * 4,
                    block(count),
                    DVec3::ZERO,
                )
                .unwrap();
            ids.push(works.props[i as usize].id);
        }
        world
            .connect(
                Attachment::World(DVec3::ZERO),
                Attachment::Local(ids[0], DVec3::ZERO),
                Joint::Ball,
            )
            .unwrap();
        // 1 is still in flight, 2 is a large block. 3 is the smallest eligible piece.
        let grounded = [ids[0], ids[2], ids[4], ids[3]];
        works.set_min_shard_cells(0);
        works.settle_stone(&mut world, grounded.into_iter());
        assert_eq!(works.fragments(), 82);
        works.budget.min_shard_cells = None;
        assert_eq!(works.shard_limit(), 384);
        works.settle_stone(&mut world, grounded.into_iter());
        assert_eq!(works.fragments(), 81);
        assert!(world.body(ids[3]).is_none());
        for i in [0, 1, 2, 4] {
            assert!(world.body(ids[i]).is_some());
        }
        works.settle_stone(&mut world, grounded.into_iter());
        assert_eq!(works.fragments(), 80);
        works.settle_stone(&mut world, [ids[1]].into_iter());
        assert_eq!(works.fragments(), 80);
        assert_eq!(works.shard_limit(), 256);
    }

    #[test]
    fn crowded_temple_breaks_only_struck_free_stone_and_preserves_batch_indices() {
        for min in [0, 196, 1024] {
            let mut world = PhysicsWorld::new(Config::default()).unwrap();
            let mut works = Works {
                secondary: Some(0),
                ..Works::default()
            };
            works.set_min_shard_cells(min);
            let mut hits = Vec::new();
            for i in 0..34 {
                let origin = IVec3::Y * i * 4;
                works
                    .detach(
                        &mut world,
                        GridTransform::identity(),
                        origin,
                        block(IVec3::new(7, 7, 2)),
                        DVec3::ZERO,
                    )
                    .unwrap();
                if i == 31 {
                    assert_eq!(works.remnant_limit(), 0);
                }
                hits.push(Impact {
                    body: works.props[i as usize].id,
                    other: None,
                    impulse: 24.,
                    speed: 5.,
                    point: DVec3::new(0.5, 0.5, 0.),
                    normal: -DVec3::Z,
                });
            }
            use roxlap_physics::{Attachment, Joint};
            let pinned = hits[1].body;
            world
                .connect(
                    Attachment::World(DVec3::Y * 4.),
                    Attachment::Local(pinned, DVec3::ZERO),
                    Joint::Ball,
                )
                .unwrap();
            assert!(!works.crumble(&mut world, 1, 512));
            works.fractures(&mut world, &[hits[0], hits[33]]).unwrap();
            assert_eq!(works.fracture_load().0, 2);
            for i in [0, 33] {
                assert_eq!(world.body(hits[i].body).is_none(), min == 1024);
            }
            assert_eq!(works.count(hits[1].body), 98);
            assert!(works.props.iter().all(|p| world.body(p.id).is_some()));
        }
    }

    #[test]
    fn impact_and_worker_keep_the_same_parent_and_respect_the_opt_out() {
        for limit in [1, 4096] {
            for threshold in [0, 32] {
                let mut world = PhysicsWorld::new(Config::default()).unwrap();
                let mut works = Works::default();
                works.set_min_shard_cells(threshold);
                works.fracture_budget.cells = limit;
                works.backend = Some(roxlap_render::Backend::Cpu);
                works
                    .detach(
                        &mut world,
                        GridTransform::identity(),
                        IVec3::ZERO,
                        bar(-86..12, SANDSTONE, 1.),
                        DVec3::ZERO,
                    )
                    .unwrap();
                let body = works.props[0].id;
                let hit = Impact {
                    body,
                    other: None,
                    impulse: 24.,
                    speed: 5.,
                    point: DVec3::new(0.5, 0.5, 0.),
                    normal: -DVec3::Z,
                };
                works.fractures(&mut world, &[hit]).unwrap();
                assert_eq!(works.fracture_load(), (1, usize::from(limit == 1)));
                works.drain_fractures(&mut world);
                assert_eq!(works.count(body), 86);
                assert_eq!(works.fragments() == 1, threshold == 32);
            }
        }
    }
}
