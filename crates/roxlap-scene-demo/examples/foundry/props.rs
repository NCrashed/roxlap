//! Rigid bodies drive compact KV6 instances. Each cable spans two attachment points.
use crate::architecture::{EMBER, GOLD, IRON, JADE, TEAL, WOOD, block, paint};
use crate::edit::{PIVOT, Target, Volume};
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{
    Attachment::{Local, World},
    Body, BodyId, Joint, JointId, PhysicsWorld,
};
use roxlap_render::{DynSpriteTransform, SceneRenderer, SpriteInstanceId};
use roxlap_scene::{Grid, GridTransform, SpanOp};
use std::io;

mod budget;
pub(crate) mod cascade;
pub(crate) mod city;
mod contact;
mod demolition;
mod interiors;
mod presentation;
pub use presentation::{Drawing, Models};
mod rubble;
mod save;
mod shards;
pub(crate) mod stonework;
mod streaming;
mod targets;

const PIN: DVec3 = DVec3::new(-80., -44., 100.);
const BELL_SCALE: f64 = 0.8;
const PLANKS: usize = 12;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Kind {
    pub name: &'static str,
    half: [u32; 3],
}
impl Kind {
    const fn new(name: &'static str, half: [u32; 3]) -> Self {
        Self { name, half }
    }

    fn needs_voxel_shape(self) -> bool {
        self.fragile() || matches!(self, Self::BELL | Self::GATE)
    }

    pub const DECK: Self = Self::new("Bridge", [4, 18, 3]);
    pub const GATE: Self = Self::new("Copper gate", [6, 16, 21]);
    pub const BELL: Self = Self::new("Foundry bell", [12, 12, 15]);
    pub const CLAPPER: Self = Self::new("Clapper", [4, 4, 10]);
    pub const GLASS: Self = Self::new("Cast glass", [11, 1, 14]);
    pub const STONE: Self = Self::new("Sandstone", [11, 4, 14]);
    pub const RAM: Self = Self::new("Battering ram", [6, 6, 6]);
    pub const CARGO: Self = Self::new("Cargo", [7, 7, 7]);
    pub const BALANCE: Self = Self::new("Balance beam", [11, 30, 2]);
    pub const CHAIN: Self = Self::new("Chain", [3, 3, 4]);
    pub const WEIGHT: Self = Self::new("Counterweight", [10, 10, 10]);
    // Extracted solids use tiles immediately and have no original model.
    pub const BOMB: Self = Self::new("Volcanic bomb", [12; 3]);
    pub const DEBRIS: Self = Self::new("Debris", [0; 3]);
}
struct Prop {
    id: BodyId,
    volume: Volume,
    kind: Kind,
    fragment: bool,
}
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum OnCut {
    Release,
    FollowFragment,
}

#[derive(Default)]
pub struct Works {
    secondary: Option<usize>,
    rubble: Option<rubble::Pile>,
    props: Vec<Prop>,
    demolition: Option<roxlap_physics::AsyncDemolition<stonework::PreparedChips>>,
    budget: budget::Budget,
    pub exact_debris: bool,
    far_boxes: Option<std::num::NonZeroUsize>,
    pub fracture_budget: roxlap_physics::FractureBudget,
    fractures: roxlap_physics::FractureQueue,
    splitting: std::collections::VecDeque<roxlap_physics::AsyncFracture<Volume>>,
    attempts: usize,
    fixed: usize,
    backend: Option<roxlap_render::Backend>,
    dust: Option<stonework::Dust>,
    shot: Option<BodyId>,
    cables: Vec<JointId>,
    hinges: Vec<JointId>,
    supports: Vec<(JointId, IVec3, OnCut)>,
    pub latch: Option<JointId>,
    pub bell: Option<JointId>,
}
pub fn pose(pos: DVec3, rot: DQuat, scale: f64) -> DynSpriteTransform {
    GridTransform {
        origin: pos,
        rotation: rot,
        voxel_world_size: scale,
    }
    .into()
}

#[cfg(test)]
fn link_pose(world: &PhysicsWorld, link: JointId) -> Option<DynSpriteTransform> {
    Some(cable_pose(world.joint_points(link)?))
}

fn cable_pose([from, to]: [DVec3; 2]) -> DynSpriteTransform {
    let delta = to - from;
    pose(
        from + delta * 0.5,
        DQuat::from_rotation_arc(DVec3::Z, delta.normalize_or(DVec3::Z)),
        delta.length().max(0.01) / 64.,
    )
}

fn cable_mesh() -> roxlap_render::Kv6 {
    let mut grid = Grid::new(GridTransform::identity());
    {
        let g = &mut grid;
        block(g, [31, 31, 0], [32, 32, 63], 0xba_71_3c);
        for z in (0..64).step_by(5) {
            block(g, [31, 31, z], [32, 32, z], GOLD);
        }
    }
    crate::edit::crop(&roxlap_physics::VoxelVolume::from_grid(&grid), [1, 1, 32])
}

fn deck_body(i: usize, p: DVec3, slope: f64) -> Body {
    // Leave room for the bottom corners to rotate past the stone banks.
    let half_length = if i == 0 || i == PLANKS - 1 {
        3.45
    } else {
        3.77
    };
    let mut board = Body::cuboid(p, DVec3::new(half_length, 18., 1.95), 14.);
    board.rotation = DQuat::from_rotation_y(-slope.atan());
    board
}

fn plank(g: &mut Grid, i: usize) {
    let colors = [0xd0_83_48, 0xb0_5e_39, 0xd9_90_51, 0xc9_79_3f];
    block(g, [28, 14, 30], [35, 49, 33], colors[i % 4]);
    block(g, [28, 14, 30], [28, 49, 33], WOOD);
    for y in [15, 46] {
        block(g, [28, y, 30], [35, y + 2, 33], IRON);
        block(g, [31, y + 1, 29], [32, y + 1, 30], GOLD);
    }
    let y = 20 + (i * 7 % 12) as i32;
    block(g, [33, y, 30], [33, y + 10, 30], 0xae_63_35);
}

fn gate(g: &mut Grid) {
    block(g, [30, 16, 11], [33, 47, 52], WOOD);
    for i in 0..8 {
        block(
            g,
            [30, 16 + i * 4, 11],
            [33, 18 + i * 4, 52],
            if i % 2 == 0 { 0xa9_48_28 } else { 0xbe_5c_2f },
        );
    }
    for y in [16, 45] {
        block(g, [29, y, 11], [34, y + 2, 52], IRON);
        block(g, [29, y + 1, 11], [34, y + 1, 52], GOLD);
    }
    for z in [12, 20, 43, 50] {
        block(g, [29, 16, z], [34, 47, z + 1], GOLD);
        for y in [18, 25, 38, 45] {
            block(g, [28, y, z], [35, y, z + 1], IRON);
        }
    }
    for d in -8i32..=8 {
        let r = 8 - d.abs();
        for y in [32 - r, 32 + r] {
            block(g, [29, y, 32 + d], [34, y, 32 + d], GOLD);
        }
    }
    block(g, [27, 30, 30], [36, 34, 34], TEAL);
    block(g, [26, 31, 31], [37, 33, 33], JADE);
    block(g, [27, 42, 29], [36, 43, 35], GOLD);
}

fn bell(g: &mut Grid) {
    for z in -11..=10 {
        let (outer, inner) = match z {
            -11..=-8 => (3, 0),
            -7..=-5 => (7, 0),
            -4..=4 => (9, 6),
            _ => (11, 7),
        };
        let color = match z {
            -11 | -6 | 1 | 5 | 9 => GOLD,
            -1 | 7 => JADE,
            _ => TEAL,
        };
        bell_ring(g, z, outer, inner, color);
    }
}

fn bell_ring(g: &mut Grid, z: i32, radius: i32, inner: i32, col: u32) {
    for y in -radius..radius {
        let row = |r: i32| {
            (f64::from(r * r) - (f64::from(y) + 0.5).powi(2))
                .max(0.)
                .sqrt()
                .round() as i32
        };
        let (x, hole) = (row(radius), row(inner));
        for (lo, hi) in [(-x, -hole), (hole, x)] {
            if lo < hi {
                block(g, [32 + lo, 32 + y, 32 + z], [31 + hi, 32 + y, 32 + z], col);
            }
        }
    }
}

fn clapper(g: &mut Grid) {
    block(g, [31, 31, 22], [32, 32, 36], IRON);
    g.set_sphere(IVec3::splat(32), 3, Some(paint(GOLD)));
    block(g, [30, 30, 36], [33, 33, 37], GOLD);
}

fn link(g: &mut Grid, i: i32) {
    let point = |u, v, z| if i % 2 == 0 { [u, v, z] } else { [v, u, z] };
    for x in [29, 33] {
        block(g, point(x, 31, 28), point(x + 1, 32, 35), GOLD);
    }
    for z in [28, 35] {
        block(g, point(29, 31, z), point(34, 32, z), IRON);
    }
}

fn weight_mesh(g: &mut Grid) {
    g.set_sphere_with_colfunc(IVec3::splat(32), 9, SpanOp::Insert, |x, y, z| {
        let d = (z - 32).abs();
        paint(if d == 2 {
            GOLD
        } else if d < 2 || (x + y) % 11 == 0 {
            EMBER
        } else {
            IRON
        })
    });
}

fn crate_brace(face: i32, along: i32, z: i32) -> bool {
    matches!(face, 25 | 38) && (along == z || along + z == 63)
}

fn cargo(g: &mut Grid) {
    g.set_rect_with_colfunc(
        IVec3::splat(25),
        IVec3::splat(38),
        SpanOp::Insert,
        |x, y, z| {
            let edge = |n| !(27..37).contains(&n);
            let rim = [x, y, z].into_iter().filter(|&v| edge(v)).count();
            let cross = crate_brace(x, y, z) || crate_brace(y, x, z);
            paint(if rim == 3 {
                GOLD
            } else if rim == 2 {
                WOOD
            } else if cross {
                0xff_cd_75
            } else if z % 3 == 0 {
                0xaf_5a_33
            } else {
                0xd7_80_3b
            })
        },
    );
}

fn balance(g: &mut Grid) {
    block(g, [21, 2, 30], [42, 61, 33], TEAL);
    for y in [2, 10, 31, 52, 60] {
        block(g, [21, y, 30], [42, y + 1, 33], GOLD);
    }
    for x in [21, 41] {
        block(g, [x, 2, 30], [x + 1, 61, 33], IRON);
    }
    for y in [5, 55] {
        block(g, [26, y, 30], [37, y + 3, 30], EMBER);
    }
}

impl Works {
    fn prop(
        &mut self,
        world: &mut PhysicsWorld,
        body: Body,
        kind: Kind,
        paint_grid: impl FnOnce(&mut Grid),
    ) -> io::Result<BodyId> {
        let id = world.spawn(body)?;
        if kind == Kind::CARGO {
            world.set_damping(id, 0., 1.6)?;
        }
        let scale = if kind == Kind::BELL { BELL_SCALE } else { 1. };
        let mut volume = Volume::new(
            kind.half,
            scale,
            body.mass,
            interiors::prop(kind).as_ref(),
            paint_grid,
        )?;
        if let Some(material) = kind.fracture_material() {
            volume.grid.fill_material(material);
        }
        if kind.needs_voxel_shape() {
            world.set_voxel_shape(id, &volume.shape, volume.kg_per_cell)?;
        }
        self.props.push(Prop {
            id,
            volume,
            kind,
            fragment: false,
        });
        Ok(id)
    }

    fn rope(
        &mut self,
        world: &mut PhysicsWorld,
        from: DVec3,
        to: BodyId,
        offset: DVec3,
        length: f64,
        on_cut: OnCut,
    ) -> io::Result<()> {
        let joint = world.connect(World(from), Local(to, offset), Joint::Rope { length })?;
        self.cables.push(joint);
        self.supports.push((joint, from.as_ivec3(), on_cut));
        Ok(())
    }

    fn suspend_plank(
        &mut self,
        world: &mut PhysicsWorld,
        id: BodyId,
        p: DVec3,
        index: usize,
    ) -> io::Result<()> {
        if matches!(index, 4 | 7) {
            for side in [-1., 1.] {
                let from = DVec3::new(54. * p.x.signum(), 22. * side, 122.);
                let offset = DVec3::new(0., 16. * side, -2.);
                self.rope(
                    world,
                    from,
                    id,
                    offset,
                    from.distance(p.with_z(167.5) + offset),
                    OnCut::Release,
                )?;
            }
        }
        Ok(())
    }

    fn bridge(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        // Match the pins to a shallow hanging curve at rest. Each local hinge
        // is exactly half its segment away from the plank centre.
        let sag = |x: f64| 5.6 * (1. - (x / 48.).powi(2));
        let hinge = |angle: f64| Joint::Hinge {
            axis: DVec3::Y,
            limits: [-angle, angle],
        };
        let mut previous = World(DVec3::new(-48., 0., 162.));
        for i in 0..PLANKS {
            let x = i as f64 * 8. - 44.;
            let (left, right) = (sag(x - 4.), sag(x + 4.));
            let p = DVec3::new(x, 0., 162. + f64::midpoint(left, right));
            let slope = (right - left) / 8.;
            let reach = DVec3::X * 4. * slope.hypot(1.);
            let board = deck_body(i, p, slope);
            let id = self.prop(world, board, Kind::DECK, |g| plank(g, i))?;
            world.set_damping(id, 3.5, 9.)?;
            let limit = if i == 0 { 0.42 } else { 0.115 };
            self.hinges
                .push(world.connect(previous, Local(id, -reach), hinge(limit))?);
            previous = Local(id, reach);
            self.suspend_plank(world, id, p, i)?;
        }
        self.hinges
            .push(world.connect(previous, World(DVec3::new(48., 0., 162.)), hinge(0.42))?);
        self.bridge_supports();
        Ok(())
    }

    fn bridge_supports(&mut self) {
        // Each end spans two posts and two bearing seats in the bank.
        for (end, sign, bank) in [(0, -1, -49), (PLANKS, 1, 48)] {
            let hinge = self.hinges[end];
            for side in [-1, 1] {
                self.supports
                    .push((hinge, IVec3::new(54 * sign, 22 * side, 122), OnCut::Release));
                self.supports
                    .push((hinge, IVec3::new(bank, 16 * side, 162), OnCut::Release));
            }
        }
    }

    // A real chain supports the hammer. Release the last joint and let
    // gravity, contacts and the beam's lever arms determine the launch.
    fn drop_hammer(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        let pin = DVec3::new(f64::from(crate::architecture::HAMMER_X), 21., 84.);
        let half = DVec3::Z * 4.;
        let mut last = World(pin);
        for i in 0..3 {
            let at = pin + half * f64::from(2 * i + 1);
            let id = self.prop(
                world,
                Body::cuboid(at, DVec3::new(1.6, 1.6, 3.8), 6.),
                Kind::CHAIN,
                |g| link(g, i),
            )?;
            let joint = world.connect(last, Local(id, -half), Joint::Ball)?;
            if i == 0 {
                self.supports
                    .push((joint, pin.as_ivec3() - IVec3::Z, OnCut::Release));
            }
            last = Local(id, half);
        }
        let weight = self.prop(
            world,
            Body::ball(pin + DVec3::Z * 33., 9., 75.),
            Kind::WEIGHT,
            weight_mesh,
        )?;
        self.latch = Some(world.connect(last, Local(weight, -DVec3::Z * 9.), Joint::Ball)?);
        self.prop(
            world,
            Body::cuboid(
                DVec3::new(f64::from(crate::architecture::HAMMER_X), -20., 140.),
                DVec3::splat(6.95),
                6.,
            ),
            Kind::CARGO,
            cargo,
        )?;
        Ok(())
    }

    fn install_gate(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        let door = DVec3::new(101., 0., 137.);
        let id = self.prop(
            world,
            Body::cuboid(door, DVec3::new(2., 16., 21.), 38.),
            Kind::GATE,
            gate,
        )?;
        // At the old edge pivot the 3-voxel iron trim swept through the jamb.
        // Inset the axis so the entire corner clears it in either direction.
        let hinge_offset = -DVec3::Y * 13.;
        let hinge = world.connect(
            World(door + hinge_offset),
            Local(id, hinge_offset),
            Joint::Hinge {
                axis: DVec3::Z,
                limits: [-1.6, 1.6],
            },
        )?;
        self.supports
            .push((hinge, IVec3::new(101, -19, 137), OnCut::Release));
        Ok(())
    }

    fn hang_bell(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        let radius = 10. * BELL_SCALE;
        let id = self.prop(
            world,
            Body::ball(PIN + DVec3::Z * 37., radius, 32.),
            Kind::BELL,
            bell,
        )?;
        world.set_damping(id, 0.8, 1.6)?;
        self.rope(
            world,
            PIN,
            id,
            -DVec3::Z * radius,
            37. - radius,
            OnCut::FollowFragment,
        )?;
        let tongue = self.prop(
            world,
            Body::ball(PIN + DVec3::Z * 44., 3., 2.4),
            Kind::CLAPPER,
            clapper,
        )?;
        world.set_damping(tongue, 0.22, 0.4)?;
        let swivel = world.connect(
            Local(id, -DVec3::Z * 3.),
            Local(tongue, -DVec3::Z * 10.),
            Joint::Ball,
        )?;
        world.set_joint_contacts(swivel, true);
        self.bell = Some(swivel);
        Ok(())
    }

    fn install_balance(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        let pivot = DVec3::new(f64::from(crate::architecture::HAMMER_X), 0., 150.);
        let id = self.prop(
            world,
            Body::cuboid(pivot, DVec3::new(11., 30., 2.), 26.),
            Kind::BALANCE,
            balance,
        )?;
        let hinge = world.connect(
            World(pivot),
            Local(id, DVec3::ZERO),
            Joint::Hinge {
                axis: DVec3::X,
                limits: [-0.26, 0.26],
            },
        )?;
        self.supports
            .push((hinge, pivot.as_ivec3() + IVec3::Z * 3, OnCut::Release));
        Ok(())
    }

    pub(crate) fn place_cargo(
        &mut self,
        world: &mut PhysicsWorld,
        mass: f64,
        crates: &[(f64, f64, f64)],
    ) -> io::Result<()> {
        for &(x, y, z) in crates {
            self.prop(
                world,
                Body::cuboid(DVec3::new(x, y, z), DVec3::splat(6.95), mass),
                Kind::CARGO,
                cargo,
            )?;
        }
        Ok(())
    }

    pub fn spillway(world: &mut PhysicsWorld) -> io::Result<Self> {
        let mut works = Works::default();
        works.place_cargo(
            world,
            56.,
            &[
                (-102., -25., 153.),
                (-91., 30., 153.),
                (-114., 44., 153.),
                (-51., -25., 114.),
            ],
        )?;
        Ok(works)
    }

    pub fn buoyant(&self) -> impl Iterator<Item = roxlap_physics::BuoyantVoxels<'_>> {
        self.props
            .iter()
            .filter(|p| p.fragment || p.kind == Kind::CARGO)
            .map(|p| roxlap_physics::BuoyantVoxels {
                body: p.id,
                shape: &p.volume.shape,
                // An intact crate encloses air. A severed piece is solid wood.
                // The masonry uses reduced collision masses for the cascade.
                density: match p.kind {
                    Kind::CARGO if !p.fragment && p.volume.shape.count() >= 14u32.pow(3) => {
                        p.volume.kg_per_cell * (crate::play::SCALE / p.volume.scale).powi(3)
                    }
                    Kind::CARGO => 420.,
                    _ => 2350.,
                },
            })
    }

    fn stack_cargo(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        self.place_cargo(
            world,
            14.,
            &[
                (-78., 36., 153.),
                (-78., 51., 153.),
                (-78., 36., 139.),
                (-78., 51., 139.),
                (-78., 43., 125.),
                (-94., 51., 153.),
            ],
        )
    }

    pub fn install(world: &mut PhysicsWorld) -> io::Result<Self> {
        let mut works = Self::default();
        works.bridge(world)?;
        works.install_gate(world)?;
        works.hang_bell(world)?;
        works.stack_cargo(world)?;
        works.install_balance(world)?;
        works.drop_hammer(world)?;
        works.install_targets(world)?;
        works.install_ram(world)?;
        Ok(works)
    }

    pub fn pick(
        &self,
        world: &PhysicsWorld,
        eye: DVec3,
        dir: DVec3,
        range: f64,
        radius: i32,
    ) -> Option<Target> {
        self.props
            .iter()
            .filter_map(|p| {
                let pose = world.body(p.id)?;
                let hit = p.volume.shape.pick(pose, eye, dir, range)?;
                Some(p.volume.target(p.id, pose, hit, radius))
            })
            .min_by(|a, b| a.hit.distance.total_cmp(&b.hit.distance))
    }

    pub fn carve(
        &mut self,
        world: &mut PhysicsWorld,
        grid: &mut Grid,
        quarry: roxlap_physics::TerrainBrush,
        hit: roxlap_physics::VoxelHit,
        radius: i32,
    ) -> io::Result<bool> {
        if !grid.voxel_solid(hit.cell) {
            return Ok(false);
        }
        let removed = quarry.cut(grid, hit, radius);
        for piece in quarry.detach_neighbors(grid, &removed, crate::quarry::MAX_LOOSE, |_| false) {
            let (origin, cells) = piece.to_volume(PIVOT);
            let volume = Volume::debris(cells, grid.transform.voxel_world_size)?;
            self.detach(world, grid.transform, origin, volume, DVec3::ZERO)?;
        }
        self.release_mounts(world, grid);
        Ok(true)
    }

    fn detach(
        &mut self,
        world: &mut PhysicsWorld,
        transform: GridTransform,
        origin: IVec3,
        volume: Volume,
        velocity: DVec3,
    ) -> io::Result<BodyId> {
        let scale = transform.voxel_world_size;
        let pos = transform.origin + transform.rotation * (origin.as_dvec3() * scale);
        let id = world.spawn_voxels(
            pos,
            transform.rotation,
            velocity,
            &volume.shape,
            volume.kg_per_cell,
        )?;
        self.transfer_mounts(world, id, origin, &volume)?;
        self.add_fragment(Kind::DEBRIS, id, volume);
        Ok(id)
    }

    fn release_mounts(&mut self, world: &mut PhysicsWorld, grid: &Grid) {
        self.supports.retain(|&(joint, cell, _)| {
            if !grid.voxel_solid(cell) {
                world.disconnect(joint);
            }
            world.joint_attachments(joint).is_some()
        });
        self.hinges
            .retain(|&j| world.joint_attachments(j).is_some());
    }

    fn transfer_mounts(
        &mut self,
        world: &mut PhysicsWorld,
        id: BodyId,
        origin: IVec3,
        volume: &Volume,
    ) -> io::Result<()> {
        // Only a surviving mounting cell can take a world pin with it.
        for (joint, _, _) in self.supports.extract_if(.., |&mut (_, cell, rule)| {
            rule == OnCut::FollowFragment && volume.grid.voxel_solid(PIVOT + cell - origin)
        }) {
            world.transfer_pin(joint, id)?;
        }
        Ok(())
    }

    fn add_fragment(&mut self, kind: Kind, id: BodyId, volume: Volume) {
        self.props.push(Prop {
            id,
            volume,
            kind,
            fragment: true,
        });
    }

    pub fn edit(
        &mut self,
        world: &mut PhysicsWorld,
        target: Target,
        add: bool,
        radius: i32,
    ) -> io::Result<bool> {
        let p = self.props.iter_mut().find(|p| p.id == target.body).unwrap();
        let kind = p.kind;
        let Some(fragments) = p.volume.edit(world, target, add, radius)? else {
            return Ok(false);
        };
        for (id, volume) in fragments {
            self.add_fragment(kind, id, volume);
        }
        if kind == Kind::DECK && !add {
            self.check_hinges(world);
        }
        self.latch = self.latch.filter(|&j| world.joint_attachments(j).is_some());
        Ok(true)
    }

    // A wide hinge represents a pair of rivets at the two iron straps.
    // A short offcut under the centre pin cannot hold the entire span.
    fn check_hinges(&mut self, world: &mut PhysicsWorld) {
        let supported = |end| {
            let Local(id, at) = end else {
                return true;
            };
            let plank = self.props.iter().find(|p| p.id == id).unwrap();
            let x = if at.x < 0. { 28 } else { 35 };
            [16, 47]
                .into_iter()
                .all(|y| plank.volume.grid.voxel_solid(IVec3::new(x, y, 32)))
        };
        self.hinges.retain(|&j| {
            let Some(ends) = world.joint_attachments(j) else {
                return false;
            };
            if ends.into_iter().all(supported) {
                return true;
            }
            world.disconnect(j);
            false
        });
    }

    pub fn kind(&self, id: BodyId) -> Option<Kind> {
        self.props.iter().find(|p| p.id == id).map(|p| p.kind)
    }
}

#[cfg(test)]
impl Works {
    // A headless test can run thirty simulated ticks before a worker gets a turn.
    pub fn drain_fractures(&mut self, world: &mut PhysicsWorld) {
        let start = std::time::Instant::now();
        while self.fracture_load().1 > 0 {
            self.fractures(world, &[]).unwrap();
            assert!(start.elapsed().as_secs() < 8, "fracture worker stalled");
            std::thread::yield_now();
        }
    }

    pub fn check_demolition_joints(&self, world: &PhysicsWorld) {
        let mut attached = Vec::new();
        for joint in &self.cables {
            if let Some([Local(frame, _), Local(body, _)]) = world.joint_attachments(*joint) {
                assert_eq!(self.kind(frame), Some(Kind::DEBRIS));
                attached.push(self.kind(body).unwrap());
            }
        }
        assert!(attached.contains(&Kind::BELL));
        assert!(attached.contains(&Kind::RAM));
        assert_eq!(self.hinges.len(), PLANKS - 1);
        assert!(self.cables.iter().all(|&joint| !matches!(
            world.joint_attachments(joint), Some([_, Local(id,_)]) if self.kind(id)==Some(Kind::DECK)
        )));
    }

    pub fn count(&self, id: BodyId) -> u32 {
        self.props
            .iter()
            .find(|p| p.id == id)
            .unwrap()
            .volume
            .shape
            .count()
    }
    pub fn bodies(&self, kind: Kind) -> Vec<BodyId> {
        self.props
            .iter()
            .filter(|p| p.kind == kind)
            .map(|p| p.id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_physics::{Anchor, Config, TerrainMaterials, VoxelHit};

    fn step(world: &mut PhysicsWorld, scene: &roxlap_scene::Scene, center: DVec3) {
        while !world
            .step(
                scene,
                &[Anchor {
                    center,
                    radius: 55.,
                }],
            )
            .unwrap()
            .advanced
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn stroke(
        works: &mut Works,
        world: &mut PhysicsWorld,
        body: BodyId,
        cell: IVec3,
        normal: IVec3,
        add: bool,
    ) {
        let hit = VoxelHit {
            cell,
            normal,
            distance: 0.,
        };
        assert!(
            works
                .edit(
                    world,
                    Target {
                        body,
                        hit,
                        corners: [DVec3::ZERO; 4]
                    },
                    add,
                    0
                )
                .unwrap()
        );
    }

    #[test]
    fn both_posts_release_the_intact_bell_frame() {
        let mut scene = crate::architecture::build();
        let grid_id = scene.query_grids().next().unwrap().0;
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: 16.,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::default();
        works.hang_bell(&mut world).unwrap();
        let grid = scene.grid_mut(grid_id).unwrap();
        for y in [-62, -26] {
            assert!(works.bodies(Kind::DEBRIS).is_empty());
            let hit = VoxelHit {
                cell: IVec3::new(-80, y, 155),
                normal: IVec3::NEG_Z,
                distance: 0.,
            };
            assert!(
                works
                    .carve(
                        &mut world,
                        grid,
                        roxlap_physics::TerrainBrush::new(grid_id, &TerrainMaterials::default()),
                        hit,
                        2
                    )
                    .unwrap()
            );
        }
        let debris = works.bodies(Kind::DEBRIS);
        assert_eq!(debris.len(), 1);
        assert!(!grid.voxel_solid(PIN.as_ivec3()));
        let frame = debris[0];
        assert_eq!(works.count(frame), 7200);
        let rope = works.cables[0];
        let Some([Local(a, offset), Local(b, end)]) = world.joint_attachments(rope) else {
            panic!("the bell must remain tied to the falling frame");
        };
        assert_eq!(a, frame);
        assert_eq!(Some(Kind::BELL), works.kind(b));
        let point = |world: &PhysicsWorld, id, offset: DVec3| {
            let pose = world.body(id).unwrap();
            pose.position + pose.rotation * offset
        };
        assert!(point(&world, a, offset).distance(PIN) < 1e-8);
        assert!((point(&world, b, end).distance(PIN) - 29.).abs() < 1e-8);
        // Later terrain strokes must not release a transferred rope.
        let hit = VoxelHit {
            cell: IVec3::new(-80, -26, 156),
            normal: IVec3::NEG_Z,
            distance: 0.,
        };
        assert!(
            works
                .carve(
                    &mut world,
                    grid,
                    roxlap_physics::TerrainBrush::new(grid_id, &TerrainMaterials::default()),
                    hit,
                    0
                )
                .unwrap()
        );
        world
            .apply_impulse_at(frame, DVec3::X * 2200., PIN)
            .unwrap();
        for _ in 0..90 {
            step(&mut world, &scene, PIN);
        }
        let start = point(&world, a, offset);
        let finish = point(&world, b, end);
        assert!(start.distance(PIN) > 2.);
        assert!(start.distance(finish) < 30.);
        let cable = link_pose(&world, rope).unwrap();
        let mid = DVec3::from(cable.pos.map(f64::from));
        assert!(mid.distance((start + finish) * 0.5) < 1e-4);
        let delta = DVec3::from(cable.forward.map(f64::from)) * 64.;
        assert!(delta.distance(finish - start) < 1e-4);
        assert!(world.joint_attachments(works.bell.unwrap()).is_some());

        // Cut the moving iron hanger above the pin. The rope now belongs to
        // the smaller piece, even though the big frame kept its BodyId.
        let hit = VoxelHit {
            cell: PIVOT + offset.round().as_ivec3() - IVec3::Z * 2,
            normal: IVec3::Z,
            distance: 0.,
        };
        let target = Target {
            body: frame,
            hit,
            corners: [DVec3::ZERO; 4],
        };
        assert!(works.edit(&mut world, target, false, 2).unwrap());
        let Some([Local(hanger, _), Local(bell, _)]) = world.joint_attachments(rope) else {
            panic!("rope lost during the second cut");
        };
        assert_ne!(hanger, frame);
        assert_eq!(works.count(hanger), 50);
        assert_eq!(bell, b);
    }

    #[test]
    fn removing_the_mount_itself_breaks_even_a_persistent_rope() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.hang_bell(&mut world).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        let grid_id = roxlap_scene::Scene::new().add_grid(grid.transform);
        let cell = PIN.as_ivec3();
        grid.set_rect(cell - IVec3::X, cell + IVec3::X, Some(paint(IRON)));
        let hit = VoxelHit {
            cell,
            normal: IVec3::Z,
            distance: 0.,
        };
        assert!(
            works
                .carve(
                    &mut world,
                    &mut grid,
                    roxlap_physics::TerrainBrush::new(grid_id, &TerrainMaterials::default()),
                    hit,
                    0
                )
                .unwrap()
        );
        assert_eq!(works.bodies(Kind::DEBRIS).len(), 2);
        assert!(world.joint_attachments(works.cables[0]).is_none());
        assert!(world.joint_attachments(works.bell.unwrap()).is_some());
    }

    #[test]
    fn one_last_fibre_keeps_the_pylon_and_bridge_end_anchored() {
        let mut scene = crate::architecture::build();
        let grid_id = scene.query_grids().next().unwrap().0;
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: 16.,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::install(&mut world).unwrap();
        let deck = works.bodies(Kind::DECK);
        let hinge = works.hinges[0];
        let far = works.hinges[PLANKS];
        let cable = works.cables[0];
        let center = DVec3::new(-50., 0., 153.);
        for _ in 0..100 {
            step(&mut world, &scene, center);
        }
        let grid = scene.grid_mut(grid_id).unwrap();
        for x in -57..=-51 {
            for y in -25..=-19 {
                assert!(world.joint_attachments(hinge).is_some());
                assert!(world.joint_attachments(cable).is_some());
                let hit = VoxelHit {
                    cell: IVec3::new(x, y, 145),
                    normal: IVec3::NEG_Z,
                    distance: 0.,
                };
                assert!(
                    works
                        .carve(
                            &mut world,
                            grid,
                            roxlap_physics::TerrainBrush::new(
                                grid_id,
                                &TerrainMaterials::default()
                            ),
                            hit,
                            0
                        )
                        .unwrap()
                );
            }
        }
        assert!(!grid.voxel_solid(IVec3::new(-54, -22, 122)));
        assert!(grid.voxel_solid(IVec3::new(-54, -22, 146)));
        assert_eq!(works.bodies(Kind::DEBRIS).len(), 1);
        assert!(world.joint_attachments(hinge).is_none());
        assert!(world.joint_attachments(cable).is_none());
        assert!(world.joint_attachments(far).is_some());
        assert!(world.joint_attachments(works.cables[1]).is_some());
        for _ in 0..160 {
            step(&mut world, &scene, center);
        }
        let near = world.body(deck[0]).unwrap().position;
        assert!(near.z > 178., "still supported at {near}");
        assert!(world.body(deck[PLANKS - 1]).unwrap().position.z < 167.);
    }

    #[test]
    fn built_up_gate_opens_without_a_spurious_reversal() {
        let scene = crate::architecture::build();
        for direction in [-1., 1.] {
            let mut world = PhysicsWorld::new(Config {
                units_per_meter: 16.,
                ..Config::default()
            })
            .unwrap();
            let mut works = Works::install(&mut world).unwrap();
            let id = works.bodies(Kind::GATE)[0];
            let center = world.body(id).unwrap().position;
            for _ in 0..30 {
                step(&mut world, &scene, center);
            }
            for i in 0..10 {
                stroke(
                    &mut works,
                    &mut world,
                    id,
                    IVec3::new(30 - i, 43, 25),
                    IVec3::NEG_X,
                    true,
                );
            }
            step(&mut world, &scene, center);
            world
                .apply_impulse_at(id, DVec3::X * 1248. * direction, center + DVec3::Y * 11.)
                .unwrap();
            let mut previous = 0.;
            for _ in 0..180 {
                step(&mut world, &scene, center);
                let b = world.body(id).unwrap();
                let angle = -b.rotation.to_scaled_axis().z * direction;
                assert!(
                    angle >= previous - 0.002 && angle <= 1.61,
                    "gate bounced at {previous} to {angle}"
                );
                previous = angle;
            }
            assert!((previous - 1.6).abs() < 0.01);
            let open = world.body(id).unwrap();
            assert!(open.velocity.length() < 0.01);
            // The centre of the passage must clear a walker, even if a
            // different hinge offset would also allow a quarter turn.
            assert!(open.position.y < -12.);
            assert!(
                world
                    .ray(center - DVec3::X * 24., DVec3::X, 48., None)
                    .is_none()
            );
        }
    }

    #[test]
    fn deck_has_wood_grain_under_the_surface_and_iron_in_the_straps() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.bridge(&mut world).unwrap();
        let board = works.props.iter().find(|p| p.kind == Kind::DECK).unwrap();
        let color = |x, y| board.volume.grid.voxel_color(IVec3::new(x, y, 31)).unwrap();
        assert_eq!(color(32, 16), paint(IRON));
        assert_ne!(color(32, 24), paint(0xd0_83_48));
        assert_ne!(color(32, 24), color(33, 24));
    }

    #[test]
    fn breach_a_submerged_chip_of_masonry_drifts_but_still_sinks() {
        let scale = crate::play::SCALE;
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: scale,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::default();
        let mut grid = roxlap_physics::VoxelVolume::default();
        grid.set_voxel(PIVOT, Some(paint(0xbb_88_22)));
        let piece = Volume::debris(grid, 1.).unwrap();
        let body = works
            .detach(
                &mut world,
                GridTransform::identity(),
                IVec3::ZERO,
                piece,
                DVec3::ZERO,
            )
            .unwrap();
        let scene = roxlap_scene::Scene::new();
        let anchors = [Anchor {
            center: DVec3::ZERO,
            radius: 32.,
        }];
        let mut hits = roxlap_physics::Impacts::default();
        world
            .step_with_voxel_buoyancy(&scene, &anchors, &mut hits, works.buoyant(), |_| {
                Some(roxlap_physics::WaterColumn::new(
                    -1.,
                    2.,
                    DVec3::NEG_X * scale,
                ))
            })
            .unwrap();
        let v = world.body(body).unwrap().velocity;
        assert!(v.x < 0.);
        let fall = scale * 9.81 * roxlap_physics::DT;
        assert!((v.z - fall * (1. - 1000. / 2350.)).abs() < 1e-8);
    }

    #[test]
    fn breach_both_halves_of_a_sawn_crate_float_like_timber() {
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: crate::play::SCALE,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::default();
        works.place_cargo(&mut world, 56., &[(0., 0., 0.)]).unwrap();
        let body = works.bodies(Kind::CARGO)[0];
        let packed = works.buoyant().next().unwrap();
        assert_eq!(packed.shape.count(), 14u32.pow(3));
        assert!((packed.density - 56. * (16_f64 / 14.).powi(3)).abs() < 1e-8);
        for y in 25..=38 {
            for z in 25..=38 {
                stroke(
                    &mut works,
                    &mut world,
                    body,
                    IVec3::new(31, y, z),
                    IVec3::NEG_X,
                    false,
                );
            }
        }
        let pieces: Vec<_> = works.buoyant().collect();
        assert_eq!(pieces.len(), 2);
        for p in pieces {
            assert_eq!(p.density, 420.);
        }
    }

    #[test]
    fn sawing_through_a_plank_opens_a_gap_in_the_bridge() {
        let scene = crate::architecture::build();
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: 16.,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::install(&mut world).unwrap();
        let id = works.bodies(Kind::DECK)[5];
        let center = world.body(id).unwrap().position;
        for _ in 0..60 {
            step(&mut world, &scene, center);
        }
        for z in 30..=33 {
            for x in 28..=35 {
                assert_eq!(works.bodies(Kind::DECK).len(), PLANKS);
                assert_eq!(works.hinges.len(), PLANKS + 1);
                stroke(
                    &mut works,
                    &mut world,
                    id,
                    IVec3::new(x, 31, z),
                    IVec3::NEG_Z,
                    false,
                );
            }
        }
        let deck = works.bodies(Kind::DECK);
        assert_eq!(deck.len(), PLANKS + 1);
        let other = deck[PLANKS];
        assert_eq!(works.count(id) + works.count(other), 8 * 35 * 4 + 4);
        for _ in 0..60 {
            step(&mut world, &scene, center);
        }
        for piece in [id, other] {
            let at = world.body(piece).unwrap().position;
            assert!(at.z > center.z + 15., "still held at {at}");
        }
    }

    #[test]
    fn ropes_follow_separated_ends_and_fragments_can_be_edited_again() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.bridge(&mut world).unwrap();
        let id = works.bodies(Kind::DECK)[4];
        for z in 30..=33 {
            for x in 28..=35 {
                stroke(
                    &mut works,
                    &mut world,
                    id,
                    IVec3::new(x, 28, z),
                    IVec3::NEG_Z,
                    false,
                );
            }
        }
        let piece = works.bodies(Kind::DECK)[PLANKS];
        let to = |w: &PhysicsWorld, i| match w.joint_attachments(works.cables[i]) {
            Some([World(_), Local(b, _)]) => b,
            _ => panic!("expected a live cable"),
        };
        assert_eq!(to(&world, 0), piece);
        let xf = link_pose(&world, works.cables[0]).unwrap();
        let b = world.body(piece).unwrap();
        let point = b.position + b.rotation * DVec3::new(0., -16., -2.);
        let mid = DVec3::from(xf.pos.map(f64::from));
        let axis = DVec3::from(xf.forward.map(f64::from)) * 32.;
        assert!((mid - axis).distance(DVec3::new(-54., -22., 122.)) < 1e-4);
        assert!((mid + axis).distance(point) < 1e-4);
        assert_eq!(to(&world, 1), id);
        assert_eq!(works.hinges.len(), PLANKS - 1);
        let count = works.count(id);
        let before = works.count(piece);
        stroke(
            &mut works,
            &mut world,
            piece,
            IVec3::new(30, 20, 30),
            IVec3::NEG_Z,
            true,
        );
        assert_eq!(works.count(piece), before + 1);
        assert_eq!(works.count(id), count);
        let loose = works.props.last().unwrap();
        assert_eq!(
            loose.volume.grid.voxel_color(IVec3::new(30, 20, 29)),
            Some(paint(JADE))
        );
        assert!(!loose.volume.grid.voxel_solid(IVec3::new(30, 34, 32)));
    }

    #[test]
    fn splitting_lengthwise_keeps_each_hinge_on_its_own_side() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.bridge(&mut world).unwrap();
        let id = works.bodies(Kind::DECK)[5];
        let left = works.hinges[5];
        let right = works.hinges[6];
        for y in 14..=49 {
            for z in 30..=33 {
                stroke(
                    &mut works,
                    &mut world,
                    id,
                    IVec3::new(30, y, z),
                    IVec3::NEG_Z,
                    false,
                );
            }
        }
        let piece = works.bodies(Kind::DECK)[PLANKS];
        assert!(matches!(world.joint_attachments(left),Some([_,Local(b,_)]) if b==piece));
        assert!(matches!(world.joint_attachments(right),Some([Local(b,_),_]) if b==id));
        assert_eq!(works.hinges.len(), PLANKS + 1);
        assert!(!works.cables.contains(&left));
    }

    #[test]
    fn carving_a_hinge_pin_removes_its_link_only_once() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.bridge(&mut world).unwrap();
        let id = works.bodies(Kind::DECK)[3];
        let hinge = works.hinges[3];
        let target = Target {
            body: id,
            hit: VoxelHit {
                cell: IVec3::new(28, 32, 32),
                normal: IVec3::NEG_X,
                distance: 0.,
            },
            corners: [DVec3::ZERO; 4],
        };
        assert!(works.edit(&mut world, target, false, 1).unwrap());
        assert!(!works.edit(&mut world, target, false, 1).unwrap());
        assert!(world.joint_attachments(hinge).is_none());
        assert_eq!(works.hinges.len(), PLANKS);
    }

    #[test]
    fn workshop_bell_has_a_solid_cap_and_a_flared_hollow_mouth() {
        let mut g = Grid::new(GridTransform::identity());
        bell(&mut g);
        let solid = |x, z| g.voxel_solid(IVec3::new(32 + x, 32, 32 + z));
        assert!(solid(0, -5) && !solid(0, -4));
        // Voxel centres on opposite sides of the axis are half a cell off.
        for y in [32 + 5, 32 - 6] {
            assert!(g.voxel_solid(IVec3::new(32 + 6, y, 32)));
            assert!(!g.voxel_solid(IVec3::new(32 + 7, y, 32)));
        }
        for (z, inner, outer) in [(-4, 6, 9), (4, 6, 9), (5, 7, 11), (10, 7, 11)] {
            assert!(!solid(inner - 1, z) && solid(inner, z));
            assert!(solid(outer - 1, z) && !solid(outer, z));
            assert!(solid(-outer, z) && !solid(-outer - 1, z));
        }
    }

    #[test]
    fn workshop_crates_have_cross_braces_on_the_four_sides_only() {
        let mut g = Grid::new(GridTransform::identity());
        cargo(&mut g);
        assert_eq!(
            g.voxel_color(IVec3::new(25, 28, 33)),
            Some(paint(0xaf_5a_33))
        );
        assert_eq!(
            g.voxel_color(IVec3::new(25, 28, 32)),
            Some(paint(0xd7_80_3b))
        );
        let brace = Some(paint(0xff_cd_75));
        for side in [25, 38] {
            for z in 27..37 {
                for along in [z, 63 - z] {
                    assert_eq!(g.voxel_color(IVec3::new(side, along, z)), brace);
                    assert_eq!(g.voxel_color(IVec3::new(along, side, z)), brace);
                    assert_ne!(g.voxel_color(IVec3::new(along, z, side)), brace);
                }
            }
            assert_eq!(g.voxel_color(IVec3::splat(side)), Some(paint(GOLD)));
            assert_eq!(g.voxel_color(IVec3::new(side, side, 32)), Some(paint(WOOD)));
        }
    }
}
