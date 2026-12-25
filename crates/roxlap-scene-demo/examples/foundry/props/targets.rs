//! Two materials on the firing range. The shot is an ordinary rigid body.
use super::stonework::{GRANITE, SANDSTONE, TIMBER};
use super::{
    Body, DVec3, GOLD, Grid, IRON, IVec3, Kind, PhysicsWorld, SceneRenderer, SpanOp, Works, io,
    paint, pose,
};
use crate::architecture::{GLASS_RGB, GLASS_X, STONE_X};
use roxlap_physics::{FractureMaterial, Impact, patterns};

const GLASS: u8 = 1;

impl Kind {
    pub(super) fn fracture_material(self) -> Option<u8> {
        match self {
            Self::GLASS => Some(GLASS),
            Self::STONE => Some(SANDSTONE),
            _ => None,
        }
    }

    pub fn fragile(self) -> bool {
        self.fracture_material().is_some()
    }
}

fn material(id: u8) -> Option<FractureMaterial<'static>> {
    match id {
        GLASS => Some(FractureMaterial {
            threshold: 2.,
            radius: 32,
            pattern: &patterns::glass,
        }),
        SANDSTONE | GRANITE | TIMBER => Some(FractureMaterial {
            threshold: match id {
                GRANITE => 24.,
                TIMBER => 12.,
                _ => 18.,
            },
            radius: 32,
            pattern: &patterns::stone,
        }),
        _ => None,
    }
}

fn pane(x: i32, z: i32) -> u32 {
    let (u, v) = ((2 * x - 63).abs(), (2 * z - 63).abs());
    match (u, v) {
        (21, _) | (_, 27) => 0xbc_f9_ff,
        (19, _) | (_, 25) => 0x25_a3_af,
        _ if u + v == 14 || u + v <= 4 => 0xe7_ff_fa,
        _ if matches!(x + z, 50 | 53 | 54 | 75) => 0x8a_e8_f6,
        _ => GLASS_RGB,
    }
}

fn sandstone(x: i32, z: i32) -> u32 {
    let (u, v) = ((2 * x - 63).abs(), (2 * z - 63).abs());
    let grain = (x * 53 + z * 41 + x * z).rem_euclid(16) as u32;
    let base = match (u, v) {
        (21, _) | (_, 27) => 0xae_61_3e,
        (19, _) | (_, 25) => 0xe9_b1_6e,
        _ if u + v == 16 || u + v <= 6 => 0x87_48_36,
        _ if u + v == 14 || u + v == 8 => 0xf0_c5_83,
        _ if (z + x / 7) % 6 == 0 => 0xc3_77_49,
        _ => 0xd8_95_5a,
    };
    base + grain * 0x01_01_01
}

fn panel(g: &mut Grid, half: IVec3, rgb: fn(i32, i32) -> u32) {
    let mid = crate::edit::PIVOT;
    g.set_rect_with_colfunc(
        mid - half,
        mid + half - IVec3::ONE,
        SpanOp::Insert,
        |x, _, z| paint(rgb(x, z)),
    );
}

impl Works {
    pub(super) fn install_targets(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        for (kind, x, mass, rgb) in [
            (Kind::GLASS, GLASS_X, 12., pane as fn(i32, i32) -> u32),
            (Kind::STONE, STONE_X, 50., sandstone),
        ] {
            let at = DVec3::new(f64::from(x), 62., 146.);
            let half = IVec3::from_array(kind.half.map(|n| n as i32));
            self.prop(world, Body::cuboid(at, half.as_dvec3(), mass), kind, |g| {
                panel(g, half, rgb);
            })?;
        }
        Ok(())
    }

    pub fn fracture_load(&self) -> (usize, usize) {
        (self.attempts, self.fractures.pending())
    }

    pub fn fractures(&mut self, world: &mut PhysicsWorld, hits: &[Impact]) -> io::Result<()> {
        self.attempts = 0;
        if hits.is_empty() && self.fractures.pending() == 0 {
            return Ok(());
        }
        // Streaming can swap-remove props between ticks. Index this tick's
        // live targets once. Fracture only appends, so the indices stay valid.
        let targets: std::collections::HashMap<_, _> = self
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                (p.kind.fragile() || p.kind == Kind::DEBRIS) && p.volume.shape.count() >= 96
            })
            .map(|(i, p)| (p.id, i))
            .collect();
        let batch = self.fractures.next_batch(
            hits,
            |id| {
                let v = &self.props[*targets.get(&id)?].volume;
                Some((&v.grid, &v.shape))
            },
            material,
            self.fracture_budget,
        );
        self.attempts = batch.len();
        for hit in batch {
            let p = &mut self.props[targets[&hit.body]];
            let v = &mut p.volume;
            let Some(cut) = world.fracture_volume(
                p.id,
                &mut v.grid,
                &v.shape,
                v.kg_per_cell,
                &[hit],
                material,
            )?
            else {
                continue;
            };
            let kind = p.kind;
            let pieces = v.accept_pieces(cut.pieces, &cut.removed);
            p.fragment |= !pieces.is_empty();
            self.add_fragments(kind, pieces);
        }
        Ok(())
    }

    pub fn fire(
        &mut self,
        world: &mut PhysicsWorld,
        at: DVec3,
        dir: DVec3,
        heavy: bool,
    ) -> io::Result<()> {
        // At 60 Hz travel less than one radius per step even on a collider seam.
        let mass = if heavy { 3.5 } else { 1.25 };
        let mut shot = Body::ball(at, 3., mass);
        shot.velocity = dir * (11. * crate::play::SCALE);
        if let Some(old) = self.shot.replace(world.spawn(shot)?) {
            world.remove(old);
        }
        Ok(())
    }

    pub(super) fn sync_shot(&mut self, world: &PhysicsWorld, r: &mut SceneRenderer) {
        let Some(body) = self.shot.and_then(|id| world.body(id)) else {
            return;
        };
        let xf = pose(body.position, body.rotation, 1.);
        if let Some(id) = self.shot_sprite {
            r.set_sprite_instance_transform(id, xf);
        } else {
            let model = r.add_sprite_model(&roxlap_render::Kv6::from_fn(6, 6, 6, |x, y, z| {
                let v = DVec3::new(x as f64, y as f64, z as f64) - DVec3::splat(2.5);
                (v.length_squared() <= 9.).then(|| paint(if z == 2 { GOLD } else { IRON }))
            }));
            self.shot_sprite = r.add_sprite_instance_posed(model, xf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Prop;
    use super::*;
    use roxlap_physics::Config;

    #[test]
    fn cascade_spreads_a_burst_and_tracks_bodies_across_reordering() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.fracture_budget.bodies = 2;
        let half = IVec3::new(4, 1, 3);
        let mut hits = Vec::new();
        for n in 0..24 {
            let body = Body::cuboid(DVec3::X * (20. * f64::from(n)), half.as_dvec3(), 1.);
            let id = works
                .prop(&mut world, body, Kind::GLASS, |g| panel(g, half, pane))
                .unwrap();
            hits.push(Impact {
                body: id,
                other: None,
                impulse: 2.,
                speed: 5.,
                point: DVec3::new(0.5, -1., 0.5),
                normal: -DVec3::Y,
            });
        }
        works.fractures(&mut world, &hits).unwrap();
        assert_eq!(works.fracture_load(), (2, 22));
        works.props.reverse();
        for i in 1..12 {
            works.fractures(&mut world, &[]).unwrap();
            assert_eq!(works.fracture_load(), (2, 22 - 2 * i));
            for (index, hit) in hits.iter().enumerate() {
                assert_eq!(works.count(hit.body) < 96, index < (i + 1) * 2);
            }
        }
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (0, 0));
    }

    #[test]
    fn cascade_processes_the_last_detached_slab_on_a_quiet_tick() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.install_targets(&mut world).unwrap();
        let glass = &works.props[0];
        let first = Impact {
            body: glass.id,
            other: None,
            impulse: 2.,
            speed: 5.,
            point: DVec3::new(0.5, -1., 0.5),
            normal: -DVec3::Y,
        };
        let slab = crate::edit::Volume::debris(glass.volume.grid.clone(), 1.).unwrap();
        works
            .detach(
                &mut world,
                roxlap_scene::GridTransform::identity(),
                IVec3::ZERO,
                slab,
                DVec3::ZERO,
            )
            .unwrap();
        let second = Impact {
            body: works.bodies(Kind::DEBRIS)[0],
            ..first
        };
        works.fracture_budget.bodies = 1;
        works.fractures(&mut world, &[first, second]).unwrap();
        assert_eq!(works.fracture_load(), (1, 1));
        assert_eq!(works.bodies(Kind::DEBRIS).len(), 1);
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (1, 0));
        assert_eq!(works.bodies(Kind::DEBRIS).len(), 8);
    }

    #[test]
    fn another_hit_can_split_a_shard_but_spares_small_chips() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works.install_targets(&mut world).unwrap();
        let strike = |p: &Prop, impulse| {
            let at = p
                .volume
                .grid
                .cells()
                .map(|(p, _)| p)
                .filter(|p| p.y == 31)
                .nth(p.volume.shape.count() as usize / 4)
                .unwrap();
            Impact {
                body: p.id,
                other: None,
                impulse,
                speed: 5.,
                point: (at - crate::edit::PIVOT).as_dvec3() + DVec3::new(0.5, 0., 0.5),
                normal: -DVec3::Y,
            }
        };
        let hit = Impact {
            point: DVec3::new(0.5, -1., 0.5),
            ..strike(&works.props[0], 2.)
        };
        works.fractures(&mut world, &[hit]).unwrap();
        let panes = works.bodies(Kind::GLASS);
        assert_eq!(panes.len(), 8);
        let large = works.props.iter().find(|p| p.id == panes[1]).unwrap();
        let again = strike(large, 2.);
        let small = strike(works.props.iter().find(|p| p.id == panes[7]).unwrap(), 80.);
        let before = works.count(small.body);
        assert!(before < 96);
        works.fractures(&mut world, &[again, small]).unwrap();
        assert_eq!(works.count(small.body), before);
        assert!(works.bodies(Kind::GLASS).len() > panes.len());
        assert_eq!(works.bodies(Kind::STONE).len(), 1);
    }

    #[test]
    fn a_pane_at_the_96_cell_limit_still_breaks() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        let half = IVec3::new(4, 1, 3);
        let body = Body::cuboid(DVec3::ZERO, half.as_dvec3(), 1.);
        let id = works
            .prop(&mut world, body, Kind::GLASS, |g| panel(g, half, pane))
            .unwrap();
        assert_eq!(works.count(id), 96);
        let hit = Impact {
            body: id,
            other: None,
            impulse: 2.,
            speed: 5.,
            point: DVec3::new(0.5, -1., 0.5),
            normal: -DVec3::Y,
        };
        works.fractures(&mut world, &[hit]).unwrap();
        assert!(works.bodies(Kind::GLASS).len() > 1);
    }

    #[test]
    fn repeated_shots_replace_the_previous_ball() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        works
            .fire(&mut world, DVec3::ZERO, DVec3::X, false)
            .unwrap();
        let old = works.shot.unwrap();
        works.fire(&mut world, DVec3::Y, DVec3::Z, true).unwrap();
        assert!(world.body(old).is_none());
        let next = world.body(works.shot.unwrap()).unwrap();
        assert_eq!(next.position, DVec3::Y);
        assert_eq!(next.velocity, DVec3::Z * (11. * crate::play::SCALE));
    }
}
