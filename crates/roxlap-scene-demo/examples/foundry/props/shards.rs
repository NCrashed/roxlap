//! Only secondary chips from impact and pressure cuts may become particles.
//! The parent, manual cuts and newly unsupported masonry stay interactive.
use super::{
    BodyId, Kind, PIVOT, PhysicsWorld, Volume, Works,
    stonework::{GRANITE, SANDSTONE},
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
            .all(|(p, _)| matches!(volume.grid.material(p), Some(SANDSTONE | GRANITE)))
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
    pub(super) fn add_shards(
        &mut self,
        world: &mut PhysicsWorld,
        kind: Kind,
        pieces: impl IntoIterator<Item = (BodyId, Volume)>,
    ) {
        for (id, volume) in pieces {
            // Rapier has just rebound the joints. Never discard an endpoint,
            // even if the player picked up the stone while the worker ran.
            if is_grit(kind, &volume, self.budget.min_shard_cells)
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
                        bar(-66..32, SANDSTONE, 1.),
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
                assert_eq!(works.count(body), 66);
                assert_eq!(works.fragments() == 1, threshold == 32);
            }
        }
    }
}
