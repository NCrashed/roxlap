//! Two materials on the firing range. The shot is an ordinary rigid body.
use super::stonework::{CERAMIC, GLASS, GRANITE, SANDSTONE, TIMBER};
use super::{Body, DVec3, Grid, IVec3, Kind, PhysicsWorld, SpanOp, Works, io, paint};
use super::{BodyId, Volume};
use crate::architecture::{GLASS_RGB, GLASS_X, STONE_X};
use roxlap_physics::{FractureMaterial, Impact, patterns};
use std::{collections::HashMap, task::Poll};

pub(super) const BALL_RADIUS: f64 = 3.;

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
        SANDSTONE | GRANITE | TIMBER | CERAMIC => Some(FractureMaterial {
            threshold: match id {
                GRANITE => 24.,
                TIMBER => 12.,
                CERAMIC => 7.,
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
        (
            self.attempts,
            self.fractures.pending() + self.splitting.len(),
        )
    }

    fn finish_split(
        &mut self,
        world: &mut PhysicsWorld,
        targets: &HashMap<BodyId, usize>,
    ) -> io::Result<()> {
        // A terrain edit gets the other slot of the default tick budget.
        // Skip slow or removed bodies instead of blocking the ready ones.
        for _ in 0..self.splitting.len() {
            let mut job = self.splitting.pop_front().unwrap();
            let Some(&index) = targets.get(&job.body()) else {
                continue;
            };
            let prop = &mut self.props[index];
            match job.poll(world, &prop.volume.grid, &prop.volume.shape)? {
                Poll::Pending => self.splitting.push_back(job),
                Poll::Ready(None) => {}
                Poll::Ready(Some(cut)) => {
                    let mut pieces = cut.pieces.into_iter();
                    let (_, main) = pieces.next().unwrap();
                    prop.volume = main;
                    prop.fragment |= pieces.len() > 0;
                    let kind = prop.kind;
                    self.add_shards(world, kind, pieces);
                    break;
                }
            }
        }
        Ok(())
    }

    fn fracture_targets(&self) -> HashMap<BodyId, usize> {
        // Streaming can swap-remove props between ticks. Index this tick's
        // live targets once. Fracture only appends, so the indices stay valid.
        self.props
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                (p.kind.fragile() || p.kind == Kind::DEBRIS) && p.volume.shape.count() >= 96
            })
            .map(|(i, p)| (p.id, i))
            .collect()
    }

    pub fn fractures(&mut self, world: &mut PhysicsWorld, hits: &[Impact]) -> io::Result<()> {
        self.attempts = 0;
        if hits.is_empty() && self.fracture_load().1 == 0 {
            return Ok(());
        }
        let mut targets = self.fracture_targets();
        let lookup = |id| {
            // These contacts were solved on the intact collider. Never replay
            // them on a newly committed piece, even on the publication tick.
            if self.splitting.iter().any(|job| job.body() == id) {
                return None;
            }
            let v = &self.props[*targets.get(&id)?].volume;
            Some((&v.grid, &v.shape))
        };
        let batch = if self.splitting.len() >= world.destruction_workers() {
            self.fractures.next_batch_with_limit(
                hits,
                lookup,
                material,
                self.fracture_budget,
                self.fracture_budget.cells,
            )
        } else {
            self.fractures
                .next_batch(hits, lookup, material, self.fracture_budget)
        };
        self.finish_split(world, &targets)?;
        self.attempts = batch.len();
        self.apply_fractures(world, &mut targets, batch)
    }

    fn apply_fractures(
        &mut self,
        world: &mut PhysicsWorld,
        targets: &mut HashMap<BodyId, usize>,
        batch: Vec<Impact>,
    ) -> io::Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let limit = self.remnant_limit();
        for hit in batch {
            let index = targets[&hit.body];
            if self.crumble(world, index, limit) {
                // A swap-remove can move a later target in this very batch.
                if let Some(moved) = self.props.get(index) {
                    targets.insert(moved.id, index);
                }
            } else {
                self.fracture_one(world, hit, index)?;
            }
        }
        Ok(())
    }

    fn fracture_one(
        &mut self,
        world: &mut PhysicsWorld,
        hit: Impact,
        index: usize,
    ) -> io::Result<()> {
        let min = self.shard_limit();
        let p = &mut self.props[index];
        let v = &mut p.volume;
        if v.shape.count() as usize > self.fracture_budget.cells {
            let (scale, density, backend) = (v.scale, v.kg_per_cell, self.backend);
            let kind = p.kind;
            self.splitting.push_back(world.fracture_async(
                hit,
                &v.grid,
                &v.shape,
                density,
                material,
                move |grid, shape| {
                    let mut part = Volume::fragment(grid, shape, scale, density);
                    // A tiny piece with a live grip will get its tiles at sync.
                    if let Some(backend) = backend
                        && !super::shards::particle(kind, &part, min)
                    {
                        part.tiles.prepare(&part.grid, backend);
                    }
                    Ok(part)
                },
            )?);
            return Ok(());
        }
        let Some(cut) =
            world.fracture_volume(p.id, &mut v.grid, &v.shape, v.kg_per_cell, &[hit], material)?
        else {
            return Ok(());
        };
        let kind = p.kind;
        let pieces = v.accept_pieces(cut.pieces, &cut.removed);
        p.fragment |= !pieces.is_empty();
        self.add_shards(world, kind, pieces);
        Ok(())
    }

    pub fn ball_position(&self, world: &PhysicsWorld) -> Option<DVec3> {
        world.body(self.shot?).map(|ball| ball.position)
    }

    // Transfer momentum once on contact. The light shot slows more than
    // the heavy one for the same impulse, and both keep their Rapier path.
    pub fn hit_person(&self, world: &mut PhysicsWorld) -> io::Result<()> {
        if let Some(id) = self.shot
            && let Some(ball) = world.body(id)
        {
            world.apply_impulse(id, -0.65 * ball.velocity)?;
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
        let mut shot = Body::ball(at, BALL_RADIUS, mass);
        shot.velocity = dir * (11. * crate::play::SCALE);
        if let Some(old) = self.shot.replace(world.spawn(shot)?) {
            world.remove(old);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::Prop;
    use super::*;
    use roxlap_physics::Config;

    #[test]
    fn both_shots_slow_down_at_a_resident_but_heavy_retains_more_speed() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        for (heavy, fraction) in [(false, 0.48), (true, 1. - 0.65 / 3.5)] {
            works
                .fire(&mut world, DVec3::ZERO, DVec3::X, heavy)
                .unwrap();
            let id = works.shot.unwrap();
            let velocity = world.body(id).unwrap().velocity;
            works.hit_person(&mut world).unwrap();
            let after = world.body(id).unwrap().velocity;
            assert!(after.distance(velocity * fraction) < 1e-6);
        }
    }

    fn strike_stone(works: &mut Works, world: &mut PhysicsWorld, half: IVec3) -> Impact {
        let body = Body::cuboid(DVec3::ZERO, half.as_dvec3(), 50.);
        let id = works
            .prop(world, body, Kind::STONE, |g| panel(g, half, sandstone))
            .unwrap();
        Impact {
            body: id,
            other: None,
            impulse: 24.,
            speed: 5.,
            point: DVec3::new(0.5, -f64::from(half.y), 0.5),
            normal: -DVec3::Y,
        }
    }

    #[test]
    fn large_stone_keeps_moving_until_tiles_and_colliders_can_be_swapped_together() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works {
            backend: Some(roxlap_render::Backend::Cpu),
            ..Works::default()
        };
        let hit = strike_stone(&mut works, &mut world, IVec3::new(11, 4, 14));
        works.fractures(&mut world, &[hit]).unwrap();
        assert_eq!(works.fracture_load(), (1, 1));
        assert_eq!(works.count(hit.body), 4928);
        world.apply_impulse(hit.body, DVec3::X * 50.).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
        while works.fracture_load().1 > 0 {
            works.fractures(&mut world, &[hit]).unwrap();
            assert_eq!(works.fracture_load().0, 0);
            assert!(std::time::Instant::now() < until);
            std::thread::yield_now();
        }
        assert!(works.props.len() > 1);
        for p in &works.props {
            assert!(p.fragment);
            assert!((world.body(p.id).unwrap().velocity.x - 1.).abs() < 1e-8);
            assert_eq!(p.volume.grid.cells().len(), p.volume.shape.count() as usize);
        }
    }

    #[test]
    fn parallel_splits_keep_distinct_targets_and_share_the_publication_limit() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        world.set_destruction_workers(2).unwrap();
        world.set_destruction_commit_limit(0);
        let mut works = Works::default();
        let hits = [11, 12].map(|x| strike_stone(&mut works, &mut world, IVec3::new(x, 4, 14)));
        works.fractures(&mut world, &hits).unwrap();
        works.fractures(&mut world, &hits).unwrap();
        assert_eq!(works.fracture_load(), (1, 2));
        let end = std::time::Instant::now() + std::time::Duration::from_secs(8);
        while world.destruction_stats().completed < 2 {
            works.fractures(&mut world, &hits).unwrap();
            assert!(std::time::Instant::now() < end);
            std::thread::yield_now();
        }
        works.props.reverse();
        assert_eq!(works.props.len(), 2);
        world.set_destruction_commit_limit(1);
        works.fractures(&mut world, &hits).unwrap();
        assert_eq!(works.fracture_load(), (0, 1));
        assert_eq!(world.destruction_stats().commits, 1);
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (0, 1));
        world.step(&roxlap_scene::Scene::new(), &[]).unwrap();
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (0, 0));
        assert!(works.count(hits[0].body) < 4928);
        assert!(works.count(hits[1].body) < 5376);
    }

    #[test]
    fn small_hits_bypass_a_pending_stone_and_a_removed_stone_never_reappears() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        let big = strike_stone(&mut works, &mut world, IVec3::new(11, 4, 14));
        let next = strike_stone(&mut works, &mut world, IVec3::new(12, 4, 14));
        let small = strike_stone(&mut works, &mut world, IVec3::new(8, 8, 8));
        works.fractures(&mut world, &[big, next, small]).unwrap();
        assert_eq!(works.fracture_load(), (1, 3));
        assert!(world.remove(big.body));
        works.props.swap_remove(0);
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (1, 1));
        assert!(works.count(small.body) < 4096);
        assert!(works.kind(big.body).is_none());
        assert_eq!(works.count(next.body), 5376);
        works.fractures(&mut world, &[]).unwrap();
        assert_eq!(works.fracture_load(), (1, 1));
        works.props.reverse();
        works.drain_fractures(&mut world);
        assert!(works.count(next.body) < 5376);
        assert!(works.kind(big.body).is_none());
    }

    #[test]
    fn only_a_split_marks_the_original_as_streamable_debris() {
        for (split, cells) in [(true, 256), (false, 256), (true, 4096), (false, 4096)] {
            let mut world = PhysicsWorld::new(Config::default()).unwrap();
            let mut works = Works::default();
            works.fracture_budget.cells = cells;
            let hit = strike_stone(&mut works, &mut world, IVec3::new(16, 5, 1));
            let grid = &mut works.props[0].volume.grid;
            grid.fill_material(0);
            // A glass seam through the block, or just a single glass inlay.
            for y in -5..5 {
                for z in -1..=0 {
                    if split || (y == -5 && z == 0) {
                        grid.set_material(crate::edit::PIVOT + IVec3::new(0, y, z), GLASS);
                    }
                }
            }
            works.fractures(&mut world, &[hit]).unwrap();
            works.drain_fractures(&mut world);
            assert_eq!(works.count(hit.body), if split { 320 } else { 639 });
            assert_eq!(works.props.len(), if split { 2 } else { 1 });
            assert_eq!(works.props[0].fragment, split);
        }
    }

    #[test]
    #[ignore = "release timing probe for one large fracture"]
    fn benchmark_large_fracture() {
        use std::time::{Duration, Instant};
        for run in 0..6 {
            for cells in [usize::MAX, 4096] {
                let mut world = PhysicsWorld::new(Config::default()).unwrap();
                let mut works = Works::default();
                works.fracture_budget.cells = cells;
                let hit = strike_stone(&mut works, &mut world, IVec3::new(32, 12, 32));
                let count = works.count(hit.body);
                let start = Instant::now();
                works.fractures(&mut world, &[hit]).unwrap();
                let submit = start.elapsed();
                let mut peak = submit;
                while works.fracture_load().1 > 0 {
                    std::thread::sleep(Duration::from_micros(500));
                    let tick = Instant::now();
                    works.fractures(&mut world, &[]).unwrap();
                    peak = peak.max(tick.elapsed());
                    assert!(start.elapsed() < Duration::from_secs(8));
                }
                let total = start.elapsed();
                let sizes: Vec<_> = works.props.iter().map(|p| p.volume.shape.count()).collect();
                assert!(sizes.len() > 1);
                println!(
                    "run={run} cells={cells} source={count} pieces={sizes:?} submit={submit:?} peak={peak:?} total={total:?}"
                );
            }
        }
    }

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
