//! Prop-local solids survive a KV6 surface rebuild, including buried voxels.
use crate::architecture::{EMBER, GLASS_RGB, JADE, paint};
use glam::{DVec3, IVec3};
use roxlap_physics::{
    BodyId, BodyState, PhysicsWorld, VoxelHit, VoxelPiece, VoxelShape, VoxelVolume,
};
use roxlap_render::{Kv6, SceneRenderer, SpriteModelId};
use roxlap_scene::{Grid, GridTransform};
use std::io;

pub const DEBRIS_KG_PER_CELL: f64 = 0.02;
pub const PIVOT: IVec3 = IVec3::splat(32);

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

pub fn outline(hit: VoxelHit, radius: i32) -> [DVec3; 4] {
    let (u, v) = face_axes(hit.normal);
    let center = hit.cell.as_dvec3() + DVec3::splat(0.5) + hit.normal.as_dvec3() * 0.5;
    [-u - v, u - v, u + v, -u + v].map(|d| center + d.as_dvec3() * (f64::from(radius) + 0.5))
}

pub fn brush(hit: VoxelHit, add: bool, radius: i32) -> impl Iterator<Item = IVec3> {
    let (u, v) = face_axes(hit.normal);
    let center = if add { hit.cell + hit.normal } else { hit.cell };
    (-radius..=radius).flat_map(move |i| (-radius..=radius).map(move |j| center + u * i + v * j))
}

pub struct Volume {
    pub grid: VoxelVolume,
    half: [u32; 3],
    pub shape: VoxelShape,
    pub scale: f64,
    pub kg_per_cell: f64,
    pub tiles: crate::tiles::Tiles,
}

pub fn crop(g: &VoxelVolume, [a, b, c]: [u32; 3]) -> Kv6 {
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

pub fn materials() -> [(roxlap_render::Rgb, u8); 3] {
    [
        (paint(EMBER).rgb_part(), 1),
        (paint(JADE).rgb_part(), 1),
        (paint(GLASS_RGB).rgb_part(), 2),
    ]
}

impl Volume {
    pub fn new(
        half: [u32; 3],
        scale: f64,
        mass: f64,
        texture: Option<&roxlap_scene::Texture3D>,
        paint_grid: impl FnOnce(&mut Grid),
    ) -> io::Result<Self> {
        let mut grid = Grid::new(GridTransform::identity());
        paint_grid(&mut grid);
        let grid = match texture {
            Some(t) => VoxelVolume::from_grid_with_interior(&grid, t),
            None => VoxelVolume::from_grid(&grid),
        };
        let shape = grid
            .bake(PIVOT.as_dvec3(), scale)?
            .ok_or_else(|| io::Error::other("empty prop"))?;
        let kg_per_cell = mass / f64::from(shape.count());
        Ok(Self {
            grid,
            half,
            shape,
            scale,
            kg_per_cell,
            tiles: crate::tiles::Tiles::default(),
        })
    }

    pub fn target(&self, body: BodyId, pose: BodyState, hit: VoxelHit, radius: i32) -> Target {
        let corners = outline(hit, radius)
            .map(|p| pose.position + pose.rotation * ((p - PIVOT.as_dvec3()) * self.scale));
        Target { body, hit, corners }
    }

    pub fn debris(grid: VoxelVolume, scale: f64) -> io::Result<Self> {
        let shape = grid
            .bake(PIVOT.as_dvec3(), scale)?
            .expect("nonempty island");
        Ok(Self::fragment(grid, shape, scale, DEBRIS_KG_PER_CELL))
    }

    pub fn fragment(grid: VoxelVolume, shape: VoxelShape, scale: f64, kg_per_cell: f64) -> Self {
        let mut tiles = crate::tiles::Tiles::default();
        tiles.rebuild(&grid);
        Self {
            grid,
            half: [0; 3],
            shape,
            scale,
            kg_per_cell,
            tiles,
        }
    }

    pub fn edit(
        &mut self,
        world: &mut PhysicsWorld,
        target: Target,
        add: bool,
        radius: i32,
    ) -> io::Result<Option<Vec<(BodyId, Self)>>> {
        let changes: Vec<_> = brush(target.hit, add, radius)
            .filter(|&p| self.grid.voxel_solid(p) != add)
            .collect();
        // Keep the last piece of a mechanism alive for its joints.
        if changes.is_empty() || (!add && changes.len() >= self.shape.count() as usize) {
            return Ok(None);
        }
        for &p in &changes {
            self.grid.set_voxel(p, add.then_some(paint(JADE)));
        }
        let pieces = world.rebuild_volume(
            target.body,
            &self.grid,
            PIVOT.as_dvec3(),
            self.scale,
            self.kg_per_cell,
        )?;
        Ok(Some(self.accept_pieces(pieces, &changes)))
    }

    pub fn accept_pieces(
        &mut self,
        pieces: Vec<VoxelPiece>,
        changes: &[IVec3],
    ) -> Vec<(BodyId, Self)> {
        let mut pieces = pieces.into_iter();
        let main = pieces.next().unwrap();
        // Local coordinates survive a split. Keep the largest component's
        // live pages and remove only the disjoint pieces that left it.
        self.shape = main.shape;
        let mut fragments = Vec::with_capacity(pieces.len());
        let mut detached = Vec::new();
        for part in pieces {
            let grid = part.to_volume(&self.grid);
            for (p, _) in grid.cells() {
                self.grid.set_voxel(p, None);
                detached.push(p);
            }
            fragments.push((
                part.body,
                Self::fragment(grid, part.shape, self.scale, self.kg_per_cell),
            ));
        }
        self.tiles
            .changed(&self.grid, changes.iter().copied().chain(detached));
        fragments
    }

    pub fn tiled(&self) -> bool {
        self.half == [0; 3]
    }

    pub fn register(&self, r: &mut SceneRenderer) -> SpriteModelId {
        r.add_sprite_model_with_materials(&crop(&self.grid, self.half), &materials())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_physics::{Body, Config};

    #[test]
    fn splitting_a_tip_keeps_the_untouched_end_of_the_beam_resident() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
        let at = |x| PIVOT + IVec3::X * x;
        let mut grid = VoxelVolume::default();
        for x in -40..=19 {
            grid.set_voxel(at(x), Some(paint(EMBER)));
        }
        grid.set_material(at(19), 7);
        let mut volume = Volume::debris(grid, 1.).unwrap();
        assert_eq!(volume.tiles.take_changes().len(), 3);
        volume.grid.set_voxel(at(14), None);
        let pieces = world
            .rebuild_volume(id, &volume.grid, PIVOT.as_dvec3(), 1., DEBRIS_KG_PER_CELL)
            .unwrap();
        let mut fragments = volume.accept_pieces(pieces, &[at(14)]);
        assert_eq!(volume.tiles.take_changes(), [[0, 0, 0], [1, 0, 0]]);
        assert_eq!(volume.grid.cells().len(), 54);
        assert_eq!(volume.shape.count(), 54);
        assert!(volume.grid.voxel_solid(at(-40)));
        assert!(!volume.grid.voxel_solid(at(15)));
        assert_eq!(fragments.len(), 1);
        let tip = &mut fragments[0].1;
        assert_eq!(tip.grid.material(at(19)), Some(7));
        assert_eq!(tip.grid.voxel_color(at(15)), Some(paint(EMBER)));
        assert_eq!(tip.grid.cells().len(), 5);
        assert_eq!(tip.tiles.take_changes(), [[0, 0, 0], [1, 0, 0]]);
    }

    #[test]
    fn brush_tracks_rotated_faces_and_retains_the_last_cell() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut body = Body::ball(DVec3::new(1., 2., 3.), 0.5, 2.);
        body.rotation = glam::DQuat::from_rotation_x(0.7);
        let id = world.spawn(body).unwrap();
        let pose = world.body(id).unwrap();
        let mut volume = Volume::new([2, 3, 4], 0.5, 2., None, |g| {
            g.set_voxel(PIVOT, Some(paint(EMBER)));
        })
        .unwrap();
        assert!(volume.tiles.take_changes().is_empty());
        assert_eq!(
            materials(),
            [
                (paint(EMBER).rgb_part(), 1),
                (paint(JADE).rgb_part(), 1),
                (paint(GLASS_RGB).rgb_part(), 2)
            ]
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
            let keys = volume.tiles.take_changes();
            assert_eq!(keys.len(), 1);
            let grown = crate::tiles::tile_model(&volume.grid, keys[0]);
            assert!(volume.tiles.take_changes().is_empty());
            assert_eq!(grown.voxels.len(), 10);
            let half = IVec3::splat(16);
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
        let mut g = VoxelVolume::default();
        g.set_voxel(PIVOT + IVec3::new(1, -2, 3), Some(paint(JADE)));
        let kv = crop(&g, [3, 4, 5]);
        assert_eq!(kv.ylen[4][2], 1);
        assert_eq!(kv.voxels[0].z, 8);
        assert_eq!(kv.voxels[0].col, paint(JADE).0);
    }

    #[test]
    fn brush_can_keep_building_past_the_old_reserve_in_all_six_directions() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = world.spawn(Body::ball(DVec3::ZERO, 1., 2.)).unwrap();
        let mut volume = Volume::new([1; 3], 1., 2., None, |g| {
            g.set_rect(PIVOT - IVec3::ONE, PIVOT, Some(paint(EMBER)));
        })
        .unwrap();
        assert!((volume.kg_per_cell - 0.25).abs() < 1e-8);
        for normal in [
            IVec3::X,
            -IVec3::X,
            IVec3::Y,
            -IVec3::Y,
            IVec3::Z,
            -IVec3::Z,
        ] {
            for i in 0..40 {
                let cell = PIVOT + normal * i + normal.min(IVec3::ZERO);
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
                assert!(
                    volume
                        .edit(&mut world, at, true, 0)
                        .unwrap()
                        .is_some_and(|fragments| fragments.is_empty()),
                    "cannot extend {normal} by layer {}",
                    i + 1
                );
                assert!(volume.grid.voxel_solid(cell + normal));
            }
        }
        assert_eq!(volume.shape.count(), 248);
        assert_eq!(world.body(id).unwrap().position, DVec3::ZERO);
    }
}
