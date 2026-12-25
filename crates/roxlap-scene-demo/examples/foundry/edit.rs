//! Prop-local solids survive a KV6 surface rebuild, including buried voxels.
use crate::architecture::{EMBER, JADE, paint};
use glam::{DVec3, IVec3};
use roxlap_physics::{BodyId, BodyState, PhysicsWorld, VoxelHit, VoxelShape};
use roxlap_render::{DynSpriteTransform, Kv6, SceneRenderer, SpriteInstanceId, SpriteModelId};
use roxlap_scene::{Grid, GridTransform};
use std::io;

const PIVOT: IVec3 = IVec3::splat(32);
const MARGIN: u32 = 12;

#[derive(Clone, Copy)]
pub struct Target {
    pub body: BodyId,
    pub hit: VoxelHit,
    pub corners: [DVec3; 4],
}

fn face_axes(normal: IVec3) -> (IVec3, IVec3) {
    let a = if normal.x == 0 { IVec3::X } else { IVec3::Y };
    (a, normal.cross(a))
}

pub struct Volume {
    pub grid: Grid,
    half: [u32; 3],
    pub shape: VoxelShape,
    pub scale: f64,
    pub kg_per_cell: f64,
    dirty: bool,
    private: Option<SpriteModelId>,
}

pub fn crop(g: &Grid, [a, b, c]: [u32; 3]) -> Kv6 {
    Kv6::from_fn(a * 2, b * 2, c * 2, |x, y, z| {
        let cell = PIVOT
            + IVec3::new(
                x as i32 - a as i32,
                y as i32 - b as i32,
                z as i32 - c as i32,
            );
        g.voxel_color(cell)
    })
}

fn materials() -> [(roxlap_render::Rgb, u8); 2] {
    [(paint(EMBER).rgb_part(), 1), (paint(JADE).rgb_part(), 1)]
}

fn bake(grid: &Grid, scale: f64) -> io::Result<VoxelShape> {
    let v = grid.chunk(IVec3::ZERO).expect("painted prop");
    VoxelShape::from_chunk(v, PIVOT.as_dvec3(), scale)?
        .ok_or_else(|| io::Error::other("empty prop"))
}

impl Volume {
    pub fn new(
        half: [u32; 3],
        scale: f64,
        mass: f64,
        paint_grid: impl FnOnce(&mut Grid),
    ) -> io::Result<Self> {
        let mut grid = Grid::new(GridTransform::identity());
        paint_grid(&mut grid);
        let shape = bake(&grid, scale)?;
        let kg_per_cell = mass / f64::from(shape.count());
        Ok(Self {
            grid,
            half,
            shape,
            scale,
            kg_per_cell,
            dirty: false,
            private: None,
        })
    }

    pub fn target(&self, body: BodyId, pose: BodyState, hit: VoxelHit, radius: i32) -> Target {
        let (u, v) = face_axes(hit.normal);
        let center =
            (hit.cell - PIVOT).as_dvec3() + DVec3::splat(0.5) + hit.normal.as_dvec3() * 0.5;
        let corners = [-u - v, u - v, u + v, -u + v].map(|d| {
            let at = center + d.as_dvec3() * (f64::from(radius) + 0.5);
            pose.position + pose.rotation * (at * self.scale)
        });
        Target { body, hit, corners }
    }

    fn padded(&self) -> [u32; 3] {
        self.half.map(|n| (n + MARGIN).min(32))
    }

    fn accepts(&self, p: IVec3, extent: IVec3, add: bool) -> bool {
        let local = p - PIVOT;
        local.cmpge(-extent).all() && local.cmplt(extent).all() && self.grid.voxel_solid(p) != add
    }

    fn brush_cells(&self, hit: VoxelHit, add: bool, radius: i32) -> Vec<IVec3> {
        let (u, v) = face_axes(hit.normal);
        let center = if add { hit.cell + hit.normal } else { hit.cell };
        let extent = IVec3::from_array(self.padded().map(|n| n as i32));
        let mut changes = Vec::new();
        for i in -radius..=radius {
            for j in -radius..=radius {
                let p = center + u * i + v * j;
                if self.accepts(p, extent, add) {
                    changes.push(p);
                }
            }
        }
        changes
    }

    pub fn edit(
        &mut self,
        world: &mut PhysicsWorld,
        target: Target,
        add: bool,
        radius: i32,
    ) -> io::Result<Option<Vec<(BodyId, Self)>>> {
        let changes = self.brush_cells(target.hit, add, radius);
        // Keep the last piece of a mechanism alive for its joints.
        if changes.is_empty() || (!add && changes.len() >= self.shape.count() as usize) {
            return Ok(None);
        }
        for p in changes {
            self.grid.set_voxel(p, add.then_some(paint(JADE)));
        }
        let source = self.grid.chunk(IVec3::ZERO).unwrap();
        let mut pieces = world
            .rebuild_voxels(
                target.body,
                source,
                PIVOT.as_dvec3(),
                self.scale,
                self.kg_per_cell,
            )?
            .into_iter();
        let main = pieces.next().unwrap();
        self.shape = main.shape.clone();
        self.dirty = true;
        if pieces.len() == 0 {
            return Ok(Some(Vec::new()));
        }
        let fragments = pieces
            .map(|part| {
                let mut grid = Grid::new(GridTransform::identity());
                grid.chunks.insert(IVec3::ZERO, part.to_chunk(source));
                (
                    part.body,
                    Self {
                        grid,
                        half: self.half,
                        shape: part.shape,
                        scale: self.scale,
                        kg_per_cell: self.kg_per_cell,
                        dirty: false,
                        private: None,
                    },
                )
            })
            .collect();
        let retained = main.to_chunk(source);
        self.grid.chunks.insert(IVec3::ZERO, retained);
        Ok(Some(fragments))
    }

    pub fn register(&self, r: &mut SceneRenderer) -> SpriteModelId {
        r.add_sprite_model_with_materials(&crop(&self.grid, self.half), &materials())
    }

    fn changed_surface(&mut self) -> Option<Kv6> {
        std::mem::take(&mut self.dirty).then(|| crop(&self.grid, self.padded()))
    }

    pub fn spawn_fragment(&mut self, r: &mut SceneRenderer) -> SpriteInstanceId {
        let model =
            r.add_sprite_model_with_materials(&crop(&self.grid, self.padded()), &materials());
        self.private = Some(model);
        self.dirty = false;
        r.add_sprite_instance_posed(model, DynSpriteTransform::default())
            .unwrap()
    }

    // Only the first edit forks a shared mesh. Later uploads keep fixed GPU dimensions.
    pub fn refresh(&mut self, r: &mut SceneRenderer, instance: &mut SpriteInstanceId) {
        let Some(kv6) = self.changed_surface() else {
            return;
        };
        let materials = materials();
        if let Some(model) = self.private {
            r.refresh_sprite_model_with_materials(model, &kv6, &materials);
        } else {
            let model = r.add_sprite_model_with_materials(&kv6, &materials);
            r.remove_sprite_instance(*instance);
            *instance = r
                .add_sprite_instance_posed(model, DynSpriteTransform::default())
                .unwrap();
            self.private = Some(model);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_physics::{Body, Config};

    #[test]
    fn brush_tracks_rotated_faces_and_retains_the_last_cell() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut body = Body::ball(DVec3::new(1., 2., 3.), 0.5, 2.);
        body.rotation = glam::DQuat::from_rotation_x(0.7);
        let id = world.spawn(body).unwrap();
        let pose = world.body(id).unwrap();
        let mut volume = Volume::new([2, 3, 4], 0.5, 2., |g| {
            g.set_voxel(PIVOT, Some(paint(EMBER)))
        })
        .unwrap();
        assert!(volume.changed_surface().is_none());
        assert_eq!(
            materials(),
            [(paint(EMBER).rgb_part(), 1), (paint(JADE).rgb_part(), 1)]
        );
        let model = crop(&volume.grid, volume.half);
        assert_eq!((model.xsiz, model.ysiz, model.zsiz), (4, 6, 8));
        assert_eq!(model.ylen[2][3], 1);
        assert_eq!(model.voxels[0].z, 4);
        for normal in [IVec3::X, -IVec3::Y, IVec3::Z] {
            let at = volume.target(
                id,
                pose,
                VoxelHit {
                    normal,
                    cell: PIVOT,
                    distance: 1.,
                },
                1,
            );
            let center = at.corners.iter().sum::<DVec3>() / 4.;
            let expected =
                pose.position + pose.rotation * ((DVec3::ONE + normal.as_dvec3()) * 0.25);
            assert!(center.distance(expected) < 1e-8);
            for i in 0..4 {
                assert!((at.corners[i].distance(at.corners[(i + 1) % 4]) - 1.5).abs() < 1e-8);
            }
            assert!(volume.edit(&mut world, at, false, 1).unwrap().is_none());
            assert!(volume.edit(&mut world, at, true, 1).unwrap().is_some());
            let grown = volume.changed_surface().unwrap();
            assert!(volume.changed_surface().is_none());
            assert_eq!(grown.voxels.len(), 10);
            let half = IVec3::new(14, 15, 16);
            let pos = (half + normal).as_uvec3();
            assert!(grown.ylen[pos.x as usize][pos.y as usize] > 0);
            let (u, v) = face_axes(normal);
            assert!(
                at.corners[0].distance(center - pose.rotation * ((u + v).as_dvec3() * 0.75)) < 1e-8
            );
            assert!(volume.edit(&mut world, at, true, 1).unwrap().is_none());
            let mut top = at;
            top.hit.cell += normal;
            assert!(volume.edit(&mut world, top, false, 1).unwrap().is_some());
            assert_eq!(volume.shape.count(), 1);
        }
    }

    #[test]
    fn crop_keeps_an_asymmetric_mark_on_the_correct_side_of_the_pivot() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(PIVOT + IVec3::new(1, -2, 3), Some(paint(JADE)));
        let kv = crop(&g, [3, 4, 5]);
        assert_eq!(kv.ylen[4][2], 1);
        assert_eq!(kv.voxels[0].z, 8);
        assert_eq!(kv.voxels[0].col, paint(JADE).0);
    }

    #[test]
    fn building_stops_at_both_sides_of_the_reserved_volume() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = world.spawn(Body::ball(DVec3::ZERO, 1., 2.)).unwrap();
        let mut volume = Volume::new([1; 3], 1., 2., |g| {
            g.set_rect(PIVOT - IVec3::ONE, PIVOT, Some(paint(EMBER)))
        })
        .unwrap();
        assert!((volume.kg_per_cell - 0.25).abs() < 1e-8);
        for normal in [-IVec3::Y, IVec3::Y] {
            let cell = PIVOT + normal * 12 + normal.min(IVec3::ZERO);
            let at = volume.target(
                id,
                world.body(id).unwrap(),
                VoxelHit {
                    normal,
                    cell,
                    distance: 1.,
                },
                0,
            );
            assert!(volume.edit(&mut world, at, true, 0).unwrap().is_none());
        }
    }
}
