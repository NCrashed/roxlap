//! Rigid bodies drive compact KV6 instances. Each cable spans two attachment points.
use crate::architecture::{EMBER, GOLD, IRON, JADE, TEAL, WOOD, block, paint};
use crate::edit::{Target, Volume};
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{
    Attachment::{Local, World},
    Body, BodyId, Joint, JointId, PhysicsWorld,
};
use roxlap_render::{DynSpriteTransform, SceneRenderer, SpriteInstanceId};
use roxlap_scene::{Grid, GridTransform, SpanOp};
use std::io;

const PIN: DVec3 = DVec3::new(-80., -44., 100.);
const BELL_SCALE: f64 = 0.8;
const PLANKS: usize = 12;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Deck,
    Gate,
    Bell,
    Clapper,
    Cargo,
    Balance,
    Chain,
    Weight,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Deck => "Bridge",
            Self::Gate => "Copper gate",
            Self::Bell => "Foundry bell",
            Self::Clapper => "Clapper",
            Self::Cargo => "Cargo",
            Self::Balance => "Balance beam",
            Self::Chain => "Chain",
            Self::Weight => "Counterweight",
        }
    }
}
struct Prop {
    id: BodyId,
    volume: Volume,
    kind: Kind,
}
struct Cable {
    from: DVec3,
    to: BodyId,
    offset: DVec3,
}
#[derive(Default)]
pub struct Works {
    props: Vec<Prop>,
    cables: Vec<Cable>,
    pub latch: Option<JointId>,
    pub bell: Option<(BodyId, BodyId)>,
}
fn pose(pos: DVec3, rot: DQuat, scale: f64) -> DynSpriteTransform {
    let axis = |v: DVec3| (rot * v * scale).as_vec3().to_array();
    DynSpriteTransform {
        pos: pos.as_vec3().to_array(),
        right: axis(DVec3::X),
        up: axis(DVec3::Y),
        forward: axis(DVec3::Z),
    }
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
    for z in -11i32..=10 {
        let radius = match z {
            -11..=-8 => 3,
            -7..=-5 => 7,
            5.. => 11,
            _ => 9,
        };
        let col = match z {
            -11 | -6 | 1 | 5 | 9 => GOLD,
            -1 | 7 => JADE,
            _ => TEAL,
        };
        let inner = if z < -4 {
            0
        } else if z < 5 {
            6
        } else {
            7
        };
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
}

fn clapper(g: &mut Grid) {
    block(g, [31, 31, 22], [32, 32, 36], IRON);
    g.set_sphere(IVec3::splat(32), 3, Some(paint(GOLD)));
    block(g, [30, 30, 36], [33, 33, 37], GOLD);
}

fn cargo(g: &mut Grid) {
    g.set_rect_with_colfunc(
        IVec3::splat(25),
        IVec3::splat(38),
        SpanOp::Insert,
        |x, y, z| {
            let edge = |n| !(27..37).contains(&n);
            let rim = [x, y, z].into_iter().filter(|&v| edge(v)).count();
            let cross = (x == 25 || x == 38) && (y == z || y + z == 63)
                || (y == 25 || y == 38) && (x == z || x + z == 63);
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
        if kind == Kind::Cargo {
            world.set_damping(id, 0., 1.6)?;
        }
        let half = match kind {
            Kind::Deck => [4, 18, 3],
            Kind::Bell => [12, 12, 15],
            Kind::Clapper => [4, 4, 10],
            Kind::Cargo => [7, 7, 7],
            Kind::Balance => [11, 30, 2],
            Kind::Gate => [6, 16, 21],
            Kind::Chain => [3, 3, 4],
            Kind::Weight => [10, 10, 10],
        };
        let scale = if kind == Kind::Bell { BELL_SCALE } else { 1. };
        let volume = Volume::new(half, scale, body.mass, paint_grid)?;
        if matches!(kind, Kind::Bell | Kind::Gate) {
            world.set_voxel_shape(id, &volume.shape, volume.kg_per_cell)?;
        }
        self.props.push(Prop { id, volume, kind });
        Ok(id)
    }

    fn rope(
        &mut self,
        world: &mut PhysicsWorld,
        from: DVec3,
        to: BodyId,
        offset: DVec3,
        length: f64,
    ) -> io::Result<()> {
        world.connect(World(from), Local(to, offset), Joint::Rope { length })?;
        self.cables.push(Cable { from, to, offset });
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
            // Leave room for the bottom corners to rotate past the stone banks.
            let half_length = if i == 0 || i == PLANKS - 1 {
                3.45
            } else {
                3.77
            };
            let mut board = Body::cuboid(p, DVec3::new(half_length, 18., 1.95), 14.);
            board.rotation = DQuat::from_rotation_y(-slope.atan());
            let id = self.prop(world, board, Kind::Deck, |g| plank(g, i))?;
            world.set_damping(id, 3.5, 9.)?;
            let limit = if i == 0 { 0.42 } else { 0.115 };
            world.connect(previous, Local(id, -reach), hinge(limit))?;
            previous = Local(id, reach);
            if i == 4 || i == 7 {
                for side in [-1., 1.] {
                    let from = DVec3::new(54. * x.signum(), 22. * side, 122.);
                    let offset = DVec3::new(0., 16. * side, -2.);
                    let length = from.distance(p.with_z(167.5) + offset);
                    self.rope(world, from, id, offset, length)?;
                }
            }
        }
        world.connect(previous, World(DVec3::new(48., 0., 162.)), hinge(0.42))?;
        Ok(())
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
                Kind::Chain,
                |g| {
                    let point = |u, v, z| if i % 2 == 0 { [u, v, z] } else { [v, u, z] };
                    for x in [29, 33] {
                        block(g, point(x, 31, 28), point(x + 1, 32, 35), GOLD);
                    }
                    for z in [28, 35] {
                        block(g, point(29, 31, z), point(34, 32, z), IRON);
                    }
                },
            )?;
            world.connect(last, Local(id, -half), Joint::Ball)?;
            last = Local(id, half);
        }
        let weight = self.prop(
            world,
            Body::ball(pin + DVec3::Z * 33., 9., 75.),
            Kind::Weight,
            |g| {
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
            },
        )?;
        self.latch = Some(world.connect(last, Local(weight, -DVec3::Z * 9.), Joint::Ball)?);
        self.prop(
            world,
            Body::cuboid(
                DVec3::new(f64::from(crate::architecture::HAMMER_X), -20., 140.),
                DVec3::splat(6.95),
                6.,
            ),
            Kind::Cargo,
            cargo,
        )?;
        Ok(())
    }

    pub fn install(world: &mut PhysicsWorld) -> io::Result<Self> {
        let mut works = Self::default();
        works.bridge(world)?;
        let door = DVec3::new(101., 0., 137.);
        let id = works.prop(
            world,
            Body::cuboid(door, DVec3::new(2., 16., 21.), 38.),
            Kind::Gate,
            gate,
        )?;
        // At the old edge pivot the 3-voxel iron trim swept through the jamb.
        // Inset the axis so the entire corner clears it in either direction.
        let hinge_offset = -DVec3::Y * 13.;
        world.connect(
            World(door + hinge_offset),
            Local(id, hinge_offset),
            Joint::Hinge {
                axis: DVec3::Z,
                limits: [-1.6, 1.6],
            },
        )?;
        let radius = 10. * BELL_SCALE;
        let id = works.prop(
            world,
            Body::ball(PIN + DVec3::Z * 37., radius, 32.),
            Kind::Bell,
            bell,
        )?;
        world.set_damping(id, 0.8, 1.6)?;
        works.rope(world, PIN, id, -DVec3::Z * radius, 37. - radius)?;
        let tongue = works.prop(
            world,
            Body::ball(PIN + DVec3::Z * 44., 3., 2.4),
            Kind::Clapper,
            clapper,
        )?;
        world.set_damping(tongue, 0.22, 0.4)?;
        let swivel = world.connect(
            Local(id, -DVec3::Z * 3.),
            Local(tongue, -DVec3::Z * 10.),
            Joint::Ball,
        )?;
        world.set_joint_contacts(swivel, true);
        works.bell = Some((id, tongue));
        for (x, y, z) in [
            (-78., 36., 153.),
            (-78., 51., 153.),
            (-78., 36., 139.),
            (-78., 51., 139.),
            (-78., 43., 125.),
            (-94., 51., 153.),
        ] {
            works.prop(
                world,
                Body::cuboid(DVec3::new(x, y, z), DVec3::splat(6.95), 14.),
                Kind::Cargo,
                cargo,
            )?;
        }
        let pivot = DVec3::new(f64::from(crate::architecture::HAMMER_X), 0., 150.);
        let id = works.prop(
            world,
            Body::cuboid(pivot, DVec3::new(11., 30., 2.), 26.),
            Kind::Balance,
            balance,
        )?;
        world.connect(
            World(pivot),
            Local(id, DVec3::ZERO),
            Joint::Hinge {
                axis: DVec3::X,
                limits: [-0.26, 0.26],
            },
        )?;
        works.drop_hammer(world)?;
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

    pub fn edit(
        &mut self,
        world: &mut PhysicsWorld,
        target: Target,
        add: bool,
        radius: i32,
    ) -> io::Result<bool> {
        let p = self.props.iter_mut().find(|p| p.id == target.body).unwrap();
        p.volume.edit(world, target, add, radius)
    }

    pub fn kind(&self, id: BodyId) -> Option<Kind> {
        self.props.iter().find(|p| p.id == id).map(|p| p.kind)
    }
    pub fn instances(&self, r: &mut SceneRenderer) -> Vec<SpriteInstanceId> {
        let mut grid = Grid::new(GridTransform::identity());
        {
            let g = &mut grid;
            block(g, [31, 31, 0], [32, 32, 63], 0xba_71_3c);
            for z in (0..64).step_by(5) {
                block(g, [31, 31, z], [32, 32, z], GOLD);
            }
        }
        let cable = crate::edit::crop(&grid, [1, 1, 32]);
        let mut instances = Vec::new();
        let mut crate_model = None;
        for p in &self.props {
            let mut register = || p.volume.register(r);
            let m = if p.kind == Kind::Cargo {
                *crate_model.get_or_insert_with(register)
            } else {
                register()
            };
            instances.push(
                r.add_sprite_instance_posed(m, DynSpriteTransform::default())
                    .unwrap(),
            );
        }
        let m = r.add_sprite_model(&cable);
        for _ in &self.cables {
            instances.push(
                r.add_sprite_instance_posed(m, DynSpriteTransform::default())
                    .unwrap(),
            );
        }
        instances
    }

    pub fn sync(
        &mut self,
        world: &PhysicsWorld,
        r: &mut SceneRenderer,
        instances: &mut [SpriteInstanceId],
    ) {
        for (prop, instance) in self.props.iter_mut().zip(instances.iter_mut()) {
            prop.volume.refresh(r, instance);
        }
        let bodies = self.props.iter().map(|p| {
            let b = world.body(p.id).unwrap();
            pose(b.position, b.rotation, p.volume.scale)
        });
        let cables = self.cables.iter().map(|c| {
            let b = world.body(c.to).unwrap();
            let delta = b.position + b.rotation * c.offset - c.from;
            pose(
                c.from + delta * 0.5,
                DQuat::from_rotation_arc(DVec3::Z, delta.normalize_or(DVec3::Z)),
                delta.length().max(0.01) / 64.,
            )
        });
        for (&id, xf) in instances.iter().zip(bodies.chain(cables)) {
            r.set_sprite_instance_transform(id, xf);
        }
    }
}

#[cfg(test)]
impl Works {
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
    use roxlap_physics::{Anchor, Config, VoxelHit};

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
    fn built_up_gate_opens_without_a_spurious_reversal() {
        let scene = crate::architecture::build();
        for direction in [-1., 1.] {
            let mut world = PhysicsWorld::new(Config {
                units_per_meter: 16.,
                ..Config::default()
            })
            .unwrap();
            let mut works = Works::install(&mut world).unwrap();
            let id = works.bodies(Kind::Gate)[0];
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
            assert!(world.body(id).unwrap().velocity.length() < 0.01);
        }
    }
}
