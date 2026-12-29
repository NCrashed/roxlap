//! Walk solid column runs, including their buried interiors. Only a shared face
//! transmits loads. A diagonal or corner touch never joins two pieces.
use super::{Block, VoxelShape, VoxelVolume, runs};
use crate::{BodyId, PhysicsWorld, invalid, positive, rp};
use glam::{DVec3, IVec2, IVec3};
use roxlap_core::GridView;
use roxlap_formats::{
    edit::{SpanOp, Vspan, set_spans_with_colfunc},
    vxl::Vxl,
};
use roxlap_scene::{Solidity, VoxColor};
use std::{collections::HashMap, io};

/// One connected solid after [`PhysicsWorld::rebuild_voxels`] or [`PhysicsWorld::rebuild_volume`].
/// All parts keep the same local coordinates, including the original pivot.
pub struct VoxelPiece {
    /// Live body. The largest piece keeps the original handle.
    pub body: BodyId,
    /// Collider and picking geometry of this piece alone.
    pub shape: VoxelShape,
}

impl VoxelPiece {
    /// Copy the colours and material IDs of this piece from the sparse source. Preserve the local
    /// coordinates so the pivot, joints and picking rays need no translation.
    #[must_use]
    pub fn to_volume(&self, source: &VoxelVolume) -> VoxelVolume {
        source.subset(self.shape.runs().flat_map(|b| b.cells()))
    }

    /// Copy a piece returned by [`PhysicsWorld::rebuild_voxels`] from its original chunk.
    /// For signed volumes use [`Self::to_volume`] instead.
    /// If there is only one piece, keep using the input chunk instead.
    ///
    /// # Panics
    /// If the piece extends outside the source chunk.
    #[must_use]
    pub fn to_chunk(&self, source: &Vxl) -> Vxl {
        let view = GridView::from_single_vxl(source);
        let mut out = Vxl::empty(source.vsid);
        let spans: Vec<_> = self.shape.runs().map(|b| span(b, source.vsid)).collect();
        set_spans_with_colfunc(&mut out, &spans, SpanOp::Insert, |x, y, z| {
            view.surface_color(x as u32, y as u32, z as u32)
                .unwrap_or(VoxColor::BEDROCK_FALLBACK)
        });
        out
    }
}

fn span(b: &Block, side: u32) -> Vspan {
    let xy = b.lo.truncate().as_uvec2();
    // Negative signed coordinates also lie outside this unsigned chunk.
    assert!(xy.max_element() < side, "piece outside the source chunk");
    Vspan {
        x: xy.x,
        y: xy.y,
        z0: u8::try_from(b.lo.z).unwrap(),
        z1: u8::try_from(b.hi.z - 1).unwrap(),
    }
}

// A run already connects every pair of consecutive Z cells. In the other
// two axes look only in neighbouring columns for strictly overlapping runs.
fn flood(
    seed: usize,
    blocks: &[Block],
    columns: &HashMap<IVec2, Vec<usize>>,
    seen: &mut [bool],
) -> Vec<Block> {
    let mut stack = vec![seed];
    seen[seed] = true;
    let mut group = Vec::new();
    while let Some(i) = stack.pop() {
        let b = blocks[i];
        group.push(b);
        for d in [IVec2::X, IVec2::NEG_X, IVec2::Y, IVec2::NEG_Y] {
            for &j in columns.get(&(b.lo.truncate() + d)).into_iter().flatten() {
                let other = blocks[j];
                if !seen[j] && b.lo.z < other.hi.z && other.lo.z < b.hi.z {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
    }
    group
}

pub(super) fn components(blocks: &[Block]) -> Vec<Vec<Block>> {
    let mut columns: HashMap<IVec2, Vec<usize>> = HashMap::new();
    for (i, b) in blocks.iter().enumerate() {
        columns.entry(b.lo.truncate()).or_default().push(i);
    }
    let mut seen = vec![false; blocks.len()];
    let mut result = Vec::new();
    for seed in 0..blocks.len() {
        if seen[seed] {
            continue;
        }
        result.push(flood(seed, blocks, &columns, &mut seen));
    }
    result
}

fn pieces(id: BodyId, shapes: Vec<VoxelShape>) -> Vec<VoxelPiece> {
    let mut pieces: Vec<_> = shapes
        .into_iter()
        .map(|shape| VoxelPiece { body: id, shape })
        .collect();
    pieces.sort_by_key(|p| (std::cmp::Reverse(p.shape.count()), p.shape.first_cell()));
    pieces
}

fn owner(parts: &[VoxelPiece], point: rp::Vector) -> Option<rp::RigidBodyHandle> {
    // Surface anchors can sit slightly outside the material, e.g. a
    // sloped bridge hinge spanning the small clearance between planks.
    parts
        .iter()
        .flat_map(|p| {
            p.shape.parts.iter().map(move |part| {
                let projection = part.shape.project_local_point(point, true);
                (p.body.0, point.distance(projection.point))
            })
        })
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .filter(|&(_, d)| d <= parts[0].shape.scale * 0.25)
        .map(|(id, _)| id)
}

/// Result of applying a synchronous body split to the edited volume.
/// The source keeps its original coordinate frame and untouched collision pages.
pub struct VolumeSplit {
    /// Largest piece, with the original body handle and updated shape.
    pub retained: VoxelPiece,
    /// Other live bodies paired with their own local solids, in rebuild order.
    pub fragments: Vec<(VoxelPiece, VoxelVolume)>,
}

impl VolumeSplit {
    /// Cells that left the source with a fragment. Combine these with the
    /// original brush or fracture edits when invalidating the source mesh.
    pub fn detached_cells(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.fragments
            .iter()
            .flat_map(|(_, volume)| volume.cells().map(|(p, _)| p))
    }
}

impl VoxelVolume {
    /// Apply the complete, ordered result of [`PhysicsWorld::rebuild_volume`]
    /// or [`PhysicsWorld::fracture_volume`] to the volume used for that call.
    /// Apply once, before making further edits. Only smaller pieces are copied.
    /// Empty input leaves this volume unchanged and returns `None`.
    #[must_use]
    pub fn apply_split(&mut self, pieces: Vec<VoxelPiece>) -> Option<VolumeSplit> {
        let mut pieces = pieces.into_iter();
        let retained = pieces.next()?;
        let mut fragments = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let volume = piece.to_volume(self);
            for (p, _) in volume.cells() {
                self.set_voxel(p, None);
            }
            fragments.push((piece, volume));
        }
        Some(VolumeSplit {
            retained,
            fragments,
        })
    }

    pub(crate) fn pieces(&self, id: BodyId, shape: &VoxelShape) -> Vec<VoxelPiece> {
        pieces(id, self.shapes(shape.pivot, shape.scale))
    }
}

impl PhysicsWorld {
    /// Rebuild one edited rigid body, separating all face-connected components.
    /// Returns pieces by descending voxel count. Copy each with [`VoxelPiece::to_chunk`]
    /// before replacing the source. Joints follow the piece at their local anchor.
    /// An anchor farther than a quarter cell from every solid breaks the joint.
    /// Pieces share the old velocity field, including tangential motion from spin.
    ///
    /// # Errors
    /// Rejects expired handles, empty input, invalid pivot, scale or mass.
    pub fn rebuild_voxels(
        &mut self,
        id: BodyId,
        source: &Vxl,
        pivot: DVec3,
        scale: f64,
        kg_per_cell: f64,
    ) -> io::Result<Vec<VoxelPiece>> {
        self.rebuild(id, pivot, scale, kg_per_cell, || {
            components(&runs(source, Solidity::default()))
                .into_iter()
                .filter_map(|group| VoxelShape::from_runs(group, pivot, scale))
                .collect()
        })
    }

    /// Rebuild a growing prop with a fixed local pivot, including cells outside
    /// the original chunk. The largest piece keeps `id`. Pass the result to
    /// [`VoxelVolume::apply_split`] to keep its cells and extract the rest.
    /// Joints and velocities follow [`Self::rebuild_voxels`].
    ///
    /// Reuse the volume between strokes. At a fixed pivot and scale only
    /// changed 16³ pages need new collision geometry. Solids reconnect
    /// through matching face cells. Untouched colliders on the same body
    /// keep their Rapier handles and contacts.
    ///
    /// # Errors
    /// Rejects expired handles, empty input, invalid pivot, scale or mass.
    pub fn rebuild_volume(
        &mut self,
        id: BodyId,
        source: &VoxelVolume,
        pivot: DVec3,
        scale: f64,
        kg_per_cell: f64,
    ) -> io::Result<Vec<VoxelPiece>> {
        self.rebuild(id, pivot, scale, kg_per_cell, || {
            source.shapes(pivot, scale)
        })
    }

    fn rebuild(
        &mut self,
        id: BodyId,
        pivot: DVec3,
        scale: f64,
        kg_per_cell: f64,
        bake: impl FnOnce() -> Vec<VoxelShape>,
    ) -> io::Result<Vec<VoxelPiece>> {
        if !pivot.is_finite() || !positive(scale) {
            return Err(invalid("invalid voxel pivot or scale"));
        }
        if !self.sim.bodies.contains(id.0) {
            return Err(invalid("expired body"));
        }
        self.install_pieces(id, pieces(id, bake()), kg_per_cell)
    }

    // Only the simulation thread may publish a split. Sample the live pose,
    // velocity field and attachments here, even when baking took several ticks.
    pub(crate) fn install_pieces(
        &mut self,
        id: BodyId,
        mut parts: Vec<VoxelPiece>,
        kg_per_cell: f64,
    ) -> io::Result<Vec<VoxelPiece>> {
        let old = self
            .sim
            .bodies
            .get(id.0)
            .ok_or_else(|| invalid("expired body"))?
            .clone();
        let (first, others) = parts
            .split_first_mut()
            .ok_or_else(|| invalid("empty voxel body"))?;
        let material = *self.sim.colliders[old.colliders()[0]].material();
        self.set_voxel_shape(id, &first.shape, kg_per_cell)?;
        for p in others {
            let rb = rp::RigidBodyBuilder::dynamic()
                .pose(*old.position())
                .angvel(old.angvel())
                .locked_axes(old.locked_axes())
                .linear_damping(old.linear_damping())
                .angular_damping(old.angular_damping())
                .ccd_enabled(old.is_ccd_enabled())
                .enabled(old.is_enabled());
            p.body = BodyId(self.sim.insert_body(rb));
            self.install_parts(p.body, &p.shape, kg_per_cell, material);
        }
        for piece in &parts {
            let body = &mut self.sim.bodies[piece.body.0];
            body.set_linvel(old.velocity_at_point(body.center_of_mass()), true);
        }
        self.rebind(id, &parts);
        Ok(parts)
    }

    fn rebind(&mut self, id: BodyId, parts: &[VoxelPiece]) {
        let joints = &mut self.sim.impulse_joints;
        let links: Vec<_> = joints
            .attached_joints(id.0)
            .map(|(a, b, h, j)| {
                let end = if a == id.0 {
                    j.data.local_anchor1()
                } else {
                    j.data.local_anchor2()
                };
                (a, b, h, owner(parts, end))
            })
            .collect();
        for (a, b, h, replacement) in links {
            match replacement {
                None => {
                    joints.remove(h, true);
                }
                Some(new) if new != id.0 => {
                    let (a, b) = if a == id.0 { (new, b) } else { (a, new) };
                    joints.set_bodies(h, a, b, true);
                }
                _ => {}
            }
        }
    }
}

#[test]
fn applying_a_split_preserves_local_coordinates_materials_and_the_source_snapshot() {
    use crate::{Body, Config};
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let mut grid = VoxelVolume::default();
    let paint = VoxColor::rgb(19, 31, 44);
    for x in [-18, -17, -4, -3, -2, 32] {
        grid.set_voxel(IVec3::X * x, Some(paint));
    }
    grid.set_material(IVec3::X * -17, 7);
    let snapshot = grid.clone();
    assert!(grid.apply_split(vec![]).is_none());
    assert!(grid.same_snapshot(&snapshot));
    let rebuild = |world: &mut PhysicsWorld, grid: &VoxelVolume| {
        world
            .rebuild_volume(body, grid, DVec3::ZERO, 1., 0.25)
            .unwrap()
    };
    let split = grid.apply_split(rebuild(&mut world, &grid)).unwrap();
    assert_eq!(split.retained.body, body);
    assert_eq!(split.retained.shape.count(), 3);
    assert_eq!(grid.cells().len(), 3);
    assert_eq!(split.fragments.len(), 2);
    let detached = split.detached_cells().collect::<Vec<_>>();
    assert_eq!(detached, [-18, -17, 32].map(|x| IVec3::X * x));
    assert_eq!(split.fragments[0].1.material(IVec3::X * -17), Some(7));
    for (piece, cells) in split.fragments {
        assert_ne!(piece.body, body);
        assert!(world.body(piece.body).is_some());
        assert_eq!(piece.shape.count() as usize, cells.cells().len());
        for (p, color) in cells.cells() {
            assert_eq!(color, paint);
            assert!(snapshot.voxel_solid(p));
            assert!(!grid.voxel_solid(p));
        }
    }
    let intact = grid.clone();
    let one = grid.apply_split(rebuild(&mut world, &grid)).unwrap();
    assert!(one.fragments.is_empty());
    assert!(one.detached_cells().next().is_none());
    assert!(grid.same_snapshot(&intact));
}
