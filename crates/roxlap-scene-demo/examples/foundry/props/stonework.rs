//! A quarried arch on the left bank, with a working pendulum and two rock types.
use super::{
    Body, BodyId, DVec3, GOLD, Grid, IRON, IVec3, Kind, OnCut, PIVOT, PhysicsWorld, SceneRenderer,
    SpanOp, TEAL, Volume, Works, block, io, paint,
};
use crate::{
    architecture::{EMBER, JADE},
    play::SCALE,
};
use roxlap_physics::{
    ChipMaterial, DT, FractureAction, TerrainChipping, TerrainCut, TerrainImpact, TerrainPiece,
    TerrainVoxel, patterns,
};
use roxlap_render::{CollisionMode, Kv6, ParticleEmitterDef, ParticleSystem};
use roxlap_scene::{GridId, GridTransform, Scene};

/// Start a detached block on a 16-cell collision page. Longer axes start
/// on a render tile boundary as well. Choose the pivot nearest the middle.
fn fragment_origin(lo: IVec3, hi: IVec3) -> IVec3 {
    let side = roxlap_render::VoxelTiles::SIDE;
    let half = IVec3::splat(side / 2);
    let extent = hi - lo;
    lo + IVec3::select(
        extent.cmplt(half),
        IVec3::ZERO,
        (extent / (2 * side)) * side + half,
    )
}

// Only bodies above this size participate in secondary structural impacts.
pub(super) const STRUCTURAL_CELLS: u32 = 96;
pub(super) const GLASS: u8 = 1;
pub(super) const CERAMIC: u8 = 6;
pub(super) const SANDSTONE: u8 = 2;
pub(super) const GRANITE: u8 = 3;
pub(super) const TIMBER: u8 = 4;
pub(super) const SOIL: u8 = 5;
pub(super) const CHIP_RADIUS: u16 = 7;

pub(crate) fn is_masonry(material: u8) -> bool {
    !matches!(material, 0 | SOIL)
}

pub(super) const WEST: i32 = -143;
pub(super) const EAST: i32 = -112;
const RAM_PIN: DVec3 = DVec3::new(EAST as f64, -45., 109.);

fn pillar(g: &mut Grid, x: i32, base: u32, inlay: u32) {
    g.set_rect_with_colfunc(
        IVec3::new(x - 4, -59, 115),
        IVec3::new(x + 4, -53, 159),
        SpanOp::Insert,
        |u, _, z| {
            let dx = (u - x).abs();
            let fleck = (u * 19 + z * 13 + z * u).rem_euclid(17) as u32;
            paint(match (dx, z) {
                (4, _) => base + 0x1a_15_10,
                (_, 122 | 150) => GOLD,
                _ if dx + (z - 136).abs() == 3 => inlay,
                _ if (z + 2) % 8 == 0 => base - 0x16_10_10,
                _ => base + fleck * 0x01_01_01,
            })
        },
    );
    for z in [115, 154] {
        block(g, [x - 6, -61, z], [x + 6, -51, z + 4], base);
        block(g, [x - 7, -62, z + 1], [x + 7, -50, z + 2], GOLD);
        block(g, [x - 3, -52, z + 3], [x + 3, -51, z + 3], TEAL);
    }
}

pub(crate) fn arch(g: &mut Grid) {
    pillar(g, WEST, 0xc3_77_41, EMBER);
    pillar(g, EAST, 0x52_65_75, JADE);
    block(g, [WEST - 7, -60, 108], [EAST + 7, -52, 114], TEAL);
    block(g, [WEST - 8, -61, 106], [EAST + 8, -51, 107], GOLD);
    for i in 0..5 {
        for x in [WEST + 5 + i, EAST - 5 - i] {
            block(g, [x, -59, 115], [x, -53, 123 - i * 2], 0xcc_93_68);
        }
    }
    for i in 0..7 {
        let x = WEST - 3 + i * 6;
        for d in -2_i32..=2 {
            let z = 111 - (2 - d.abs());
            block(g, [x + d, -51, z], [x + d, -51, z], GOLD);
            block(g, [x + d, -51, 222 - z], [x + d, -51, 222 - z], GOLD);
        }
        block(g, [x, -51, 111], [x, -51, 111], JADE);
    }
    block(g, [EAST - 2, -52, 105], [EAST + 2, -43, 108], IRON);
    block(g, [EAST - 1, -46, 109], [EAST + 1, -44, 109], GOLD);
}

pub(crate) fn configure(grid: GridId) -> TerrainChipping {
    let mut chips = TerrainChipping::default();
    chips.limits.loose = crate::quarry::MAX_LOOSE;
    chips.limits.search = 2 * chips.limits.loose;
    let map = &mut chips.materials;
    super::interiors::configure(map, 0xef_af_74, 0x91_b9_be);
    for (x, id) in [(WEST, SANDSTONE), (EAST, GRANITE)] {
        map.paint(
            grid,
            IVec3::new(x - 4, -59, 120),
            IVec3::new(x + 4, -53, 153),
            id,
        );
    }
    for x in [-54, 54] {
        for y in [-22, 22] {
            map.paint(
                grid,
                IVec3::new(x - 4, y - 4, 120),
                IVec3::new(x + 4, y + 4, 151),
                TIMBER,
            );
        }
    }
    for y in [-62, -26] {
        map.paint(
            grid,
            IVec3::new(-83, y - 3, 97),
            IVec3::new(-77, y + 3, 159),
            TIMBER,
        );
    }
    chips
}

fn granite(h: &TerrainImpact, d: IVec3) -> FractureAction {
    match patterns::spall(h, d) {
        FractureAction::Detach(_) => FractureAction::Detach(u16::from(d.x > d.y / 2)),
        other => other,
    }
}

fn splinter(h: &TerrainImpact, d: IVec3) -> FractureAction {
    // On the sides of an upright post the second face axis follows the grain.
    let width = if h.impulse >= 20. { 4 } else { 2 };
    let across = d.x.abs();
    let end = 6 - across / 2 - d.y.abs();
    if !(0..=width + 1).contains(&d.z) || end < 0 || across > width {
        FractureAction::Keep
    } else if across == 0 || across == width || end <= 1 {
        FractureAction::Crush
    } else {
        FractureAction::Detach(u16::from(d.x < 0))
    }
}

fn rule(id: u8) -> Option<ChipMaterial<'static>> {
    type Stencil = &'static dyn Fn(&TerrainImpact, IVec3) -> FractureAction;
    let (threshold, cost, pattern): (f64, f64, Stencil) = match id {
        GLASS => (2., 0.08, &patterns::spall),
        CERAMIC => (4., 0.15, &patterns::spall),
        SOIL => (3., 0.11, &patterns::spall),
        SANDSTONE => (6., 0.20, &patterns::spall),
        GRANITE => (17., 0.26, &granite),
        TIMBER => (8., 0.25, &splinter),
        _ => return None,
    };
    Some(ChipMaterial {
        threshold,
        joules_per_cell: cost,
        radius: CHIP_RADIUS,
        pattern,
    })
}

pub(super) struct Dust {
    pub(super) pool: ParticleSystem,
    pub(super) small: ParticleEmitterDef,
    grit: ParticleEmitterDef,
}
impl Dust {
    pub(super) fn new(r: &mut SceneRenderer) -> Self {
        let model = r.add_sprite_model(&Kv6::from_fn(1, 1, 1, |_, _, _| Some(paint(0xff_ff_ff))));
        let mut pool = ParticleSystem::new(9478);
        pool.set_max_particles(384);
        let mut grit = ParticleEmitterDef::new(model);
        grit.gravity = [0., 0., (SCALE * 9.81) as f32];
        grit.scale = 0.75;
        grit.scale_end = Some(0.1);
        grit.lifetime = 0.3..0.65;
        grit.spin = -9.0..9.0;
        let mut small = grit.clone();
        small.lifetime = 1.1..1.7;
        small.scale = 1.;
        small.collision = CollisionMode::Bounce { restitution: 0.34 };
        Self { pool, small, grit }
    }

    pub(super) fn shard(&mut self, body: roxlap_physics::BodyState, volume: &Volume) {
        let spray = super::shards::sample(body, volume);
        let mut def = self.small.clone();
        def.velocity.base = body.velocity.as_vec3().to_array();
        def.scale = spray.scale;
        self.pool
            .voxel_debris(&spray.sites, spray.center, 1.0..5.0, &def);
    }

    pub(super) fn emit(
        &mut self,
        cells: &[TerrainVoxel],
        from: DVec3,
        t: GridTransform,
        small: bool,
    ) {
        let sites: Vec<_> = cells
            .iter()
            .map(|v| {
                let pos = t.origin
                    + t.rotation * ((v.at.as_dvec3() + DVec3::splat(0.5)) * t.voxel_world_size);
                (pos.as_vec3().to_array(), v.color.rgb_part())
            })
            .collect();
        self.pool.voxel_debris(
            &sites,
            from.as_vec3().to_array(),
            19.0..43.0,
            if small { &self.small } else { &self.grit },
        );
    }
}

// Supports and attached hardware always fall under gravity. Only a
// free chip consumes the budget for ejecting ordinary rigid debris.
fn launch_speed(count: usize, loose: bool, pinned: bool, slots: usize, speed: f64) -> Option<f64> {
    if loose || pinned {
        Some(0.)
    } else if count < 32 || slots == 0 {
        None
    } else {
        Some(speed)
    }
}

pub(super) struct PreparedChip {
    origin: IVec3,
    volume: Volume,
    speed: f64,
    free: bool,
}

// One entry per piece, in cut order. None goes straight to the particle pool.
pub(super) type PreparedChips = Vec<Option<PreparedChip>>;

pub(super) struct ChipBatch {
    pins: Vec<IVec3>,
    falling_min: usize,
    slots: usize,
    backend: Option<roxlap_render::Backend>,
}

impl ChipBatch {
    pub(super) fn prepare(
        mut self,
        pieces: &[TerrainPiece],
        t: GridTransform,
        speed: f64,
    ) -> io::Result<PreparedChips> {
        pieces
            .iter()
            .map(|piece| self.piece(piece, t, speed, false))
            .collect()
    }

    // Loss of support creates structural bodies even if decorative chips
    // are disabled. They acquire motion from gravity and contact alone.
    pub(super) fn falling(
        mut self,
        pieces: &[TerrainPiece],
        t: GridTransform,
    ) -> io::Result<PreparedChips> {
        // A small cut can consist entirely of splinters. Always keep its
        // largest load-bearing island, including ties, at every detail level.
        let largest = pieces.iter().map(|p| p.cells.len()).max().unwrap_or(0);
        self.falling_min = self.falling_min.min(largest.max(STRUCTURAL_CELLS as usize));
        pieces
            .iter()
            .map(|piece| self.piece(piece, t, 0., true))
            .collect()
    }

    fn falling_grit(&self, piece: &TerrainPiece) -> bool {
        let n = piece.cells.len();
        n < self.falling_min
            && super::shards::small_chip(piece.cells.iter().map(|v| v.at))
            && (n < STRUCTURAL_CELLS as usize
                || piece
                    .cells
                    .iter()
                    .all(|v| matches!(v.material, SANDSTONE | GRANITE | CERAMIC)))
    }

    fn piece(
        &mut self,
        piece: &TerrainPiece,
        t: GridTransform,
        speed: f64,
        structural: bool,
    ) -> io::Result<Option<PreparedChip>> {
        let pinned = piece.cells.iter().any(|v| self.pins.contains(&v.at));
        // A rough split can leave hundreds of tiny disconnected islands.
        // Keep the entry aligned with its particle source. Never lose a pin.
        if structural && !pinned && self.falling_grit(piece) {
            return Ok(None);
        }
        let Some(speed) = launch_speed(
            piece.cells.len(),
            piece.loose || structural,
            pinned,
            self.slots,
            speed,
        ) else {
            return Ok(None);
        };
        self.slots = self.slots.saturating_sub(1);
        let first = piece.cells[0].at;
        let (lo, hi) = piece
            .cells
            .iter()
            .fold((first, first), |(lo, hi), c| (lo.min(c.at), hi.max(c.at)));
        let origin = fragment_origin(lo, hi);
        // to_volume places the first cell at its argument. Compensate for
        // the shifted pivot so the world pose and mounting points stay put.
        let (_, cells) = piece.to_volume(PIVOT + (first - origin));
        let mut volume = Volume::debris(cells, t.voxel_world_size)?;
        if let Some(backend) = self.backend {
            volume.tiles.prepare(&volume.grid, backend);
        }
        Ok(Some(PreparedChip {
            origin,
            volume,
            speed,
            free: !piece.loose && !pinned && !structural,
        }))
    }
}

impl Works {
    pub(super) fn chip_batch(&self, backend: Option<roxlap_render::Backend>) -> ChipBatch {
        ChipBatch {
            falling_min: self.falling_limit(),
            pins: self.supports.iter().map(|&(_, at, _)| at).collect(),
            slots: self.chip_slots(),
            backend,
        }
    }

    pub(super) fn install_ram(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        let id = self.prop(
            world,
            Body::ball(RAM_PIN + DVec3::Z * 29., 5.5, 30.),
            Kind::RAM,
            |g| {
                g.set_sphere_with_colfunc(PIVOT, 5, SpanOp::Insert, |x, y, z| {
                    paint(match (z - 32).abs() {
                        0 | 3 => GOLD,
                        1 => TEAL,
                        _ if x == 32 || y == 32 => 0x77_50_38,
                        _ => IRON,
                    })
                });
            },
        )?;
        world.set_damping(id, 0.12, 1.1)?;
        self.rope(world, RAM_PIN, id, DVec3::ZERO, 29., OnCut::FollowFragment)
    }

    pub fn secondary_hits(&self) -> usize {
        self.secondary.unwrap_or_default()
    }

    pub(super) fn structural_hit(&self, h: &TerrainImpact) -> bool {
        h.speed >= 1.5
            && self.props.iter().find(|p| p.id == h.body).is_some_and(|p| {
                p.kind == Kind::DEBRIS && p.volume.shape.count() >= STRUCTURAL_CELLS
            })
    }

    fn damaging_hit(&self, h: &TerrainImpact, chips: &TerrainChipping) -> bool {
        // Only the player's shot digs into the island. Collapsing buildings
        // must not excavate their own foundations.
        if self.shot != Some(h.body) && chips.materials.at(h.grid, h.cell) == SOIL {
            return false;
        }
        let Some(p) = self.props.iter().find(|p| p.id == h.body) else {
            return true;
        };
        p.kind != Kind::DEBRIS
            || (self.secondary.is_some() && h.energy() >= 10. && self.structural_hit(h))
    }

    fn record_secondary_hit(&mut self, body: BodyId) {
        if self.kind(body) == Some(Kind::DEBRIS)
            && let Some(n) = &mut self.secondary
        {
            *n += 1;
        }
    }

    pub fn strike_terrain(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        hits: &[TerrainImpact],
        walker: BodyId,
    ) -> io::Result<Option<TerrainImpact>> {
        if let Some(dust) = &mut self.dust {
            dust.pool.update_with_scene(DT, scene);
        }
        if hits.is_empty() && chips.pending() == 0 {
            return Ok(None);
        }
        // A dropped chip cannot start an unbounded landslide. Player steps are harmless.
        let sources: Vec<_> = hits
            .iter()
            .copied()
            .filter(|h| h.body != walker && self.damaging_hit(h, chips))
            .collect();
        if let Some(cut) = chips.apply(world, scene, &sources, rule)? {
            let impact = cut.hit;
            self.record_secondary_hit(cut.hit.body);
            let g = scene.grid(cut.hit.grid).unwrap();
            let rubble = self.is_rubble(cut.hit.grid);
            self.spawn_chips(world, g, cut)?;
            if !rubble {
                self.release_mounts(world, g);
            }
            return Ok(Some(impact));
        }
        Ok(None)
    }

    fn spawn_chips(
        &mut self,
        world: &mut PhysicsWorld,
        g: &Grid,
        cut: TerrainCut,
    ) -> io::Result<()> {
        let t = g.transform;
        let hit = cut.hit;
        let normal = t.rotation * hit.normal.as_dvec3();
        if let Some(dust) = &mut self.dust {
            dust.emit(&cut.dust, hit.point - normal * 6., t, false);
        }
        let total = cut
            .pieces
            .iter()
            .filter(|p| !p.loose)
            .map(|p| p.cells.len())
            .sum::<usize>();
        // At most 4% of estimated work becomes outgoing rigid chip energy.
        let speed = (0.08 * hit.energy() / (crate::edit::DEBRIS_KG_PER_CELL * total.max(1) as f64))
            .sqrt()
            .min(3.);
        let prepared = self.chip_batch(None).prepare(&cut.pieces, t, speed)?;
        self.eject(world, t, cut.pieces, prepared, |_| {
            (hit.point - normal * 6., normal)
        })
    }

    pub(super) fn eject(
        &mut self,
        world: &mut PhysicsWorld,
        t: GridTransform,
        pieces: Vec<TerrainPiece>,
        prepared: PreparedChips,
        launch: impl Fn(IVec3) -> (DVec3, DVec3),
    ) -> io::Result<()> {
        let mut slots = self.chip_slots();
        debug_assert_eq!(pieces.len(), prepared.len());
        for (piece, chip) in pieces.into_iter().zip(prepared) {
            let (from, normal) = launch(piece.cells[0].at);
            // Other impacts can fill slots during preparation. Structural
            // islands and mounted hardware must still be installed.
            if let Some(chip) = chip.filter(|chip| !chip.free || slots > 0) {
                slots = slots.saturating_sub(1);
                let velocity = normal * chip.speed * SCALE;
                self.detach(world, t, chip.origin, chip.volume, velocity)?;
            } else if let Some(dust) = &mut self.dust {
                dust.emit(&piece.cells, from, t, piece.cells.len() >= 8);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_physics::{Anchor, Attachment::Local, Config, Impacts};
    use std::time::{Duration, Instant};

    fn column(x: i32, n: i32, material: u8) -> TerrainPiece {
        TerrainPiece {
            cells: (0..n)
                .map(|z| TerrainVoxel {
                    at: IVec3::new(x, 0, z),
                    color: paint(TEAL),
                    material,
                })
                .collect(),
            loose: false,
        }
    }

    fn chunk(x: i32, n: i32, material: u8) -> TerrainPiece {
        let mut piece = column(x, n, material);
        for v in &mut piece.cells {
            let i = v.at.z;
            v.at = IVec3::new(x * 12 + i % 6, (i / 6) % 6, i / 36);
        }
        piece
    }

    #[test]
    fn only_a_free_chip_needs_room_in_the_debris_budget_and_a_kick() {
        assert_eq!(launch_speed(31, false, false, 1, 2.), None);
        assert_eq!(launch_speed(32, false, false, 1, 2.), Some(2.));
        assert_eq!(launch_speed(32, false, false, 0, 2.), None);
        assert_eq!(launch_speed(2, true, false, 0, 2.), Some(0.));
        assert_eq!(launch_speed(2, false, true, 0, 2.), Some(0.));
    }

    #[test]
    fn falling_temple_grit_goes_to_particles_except_at_mounts() {
        let mut works = Works {
            secondary: Some(0),
            ..Default::default()
        };
        let mut batch = works.chip_batch(None);
        batch.pins.push(IVec3::X * 12);
        let pieces = [(0, 95), (1, 1), (2, 96)].map(|(x, n)| chunk(x, n, SANDSTONE));
        let t = GridTransform::identity();
        let ready = batch.falling(&pieces, t).unwrap();
        assert!(ready[0].is_none());
        assert!(ready[1].is_some());
        assert!(ready[2].is_some());
        works.set_min_shard_cells(0);
        assert!(works.chip_batch(None).falling(&pieces, t).unwrap()[0].is_some());
        assert!(
            Works::default()
                .chip_batch(None)
                .falling(&pieces, t)
                .unwrap()[0]
                .is_some()
        );
    }

    #[test]
    fn debris_budget_keeps_the_main_falling_piece_mounts_and_other_materials() {
        let mut works = Works {
            secondary: Some(0),
            ..Default::default()
        };
        let t = GridTransform::identity();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let pieces = [
            (200, GRANITE),
            (120, SANDSTONE),
            (96, TIMBER),
            (320, SANDSTONE),
        ]
        .into_iter()
        .enumerate()
        .map(|(x, (n, kind))| chunk(x as i32, n, kind))
        .collect::<Vec<_>>();
        let prepare = |w: &Works| {
            let mut batch = w.chip_batch(None);
            batch.pins.push(IVec3::X * 12);
            batch
                .falling(&pieces, t)
                .unwrap()
                .iter()
                .map(Option::is_some)
                .collect::<Vec<_>>()
        };
        for _ in 0..24 {
            works.observe_destruction_time(Duration::from_millis(32));
        }
        assert_eq!(prepare(&works), [true; 4]);
        let pile: Vec<_> = (0..16).map(|x| column(x, 96, SANDSTONE)).collect();
        let ready = works.chip_batch(None).falling(&pile, t).unwrap();
        works
            .eject(&mut world, t, pile, ready, |_| (DVec3::ZERO, DVec3::ZERO))
            .unwrap();
        assert_eq!(prepare(&works), [false, true, true, true]);
        works.set_min_shard_cells(0);
        assert_eq!(prepare(&works), [true; 4]);
    }

    #[test]
    fn detached_block_occupies_one_tile_regardless_of_the_first_cell() {
        let mut piece = TerrainPiece {
            cells: Vec::new(),
            loose: true,
        };
        for x in -18..-2 {
            for z in -2..30 {
                piece.cells.push(TerrainVoxel {
                    at: IVec3::new(x, 7, z),
                    color: paint(TEAL),
                    material: 2,
                });
            }
        }
        piece.cells.rotate_left(123);
        let mut batch = Works::default().chip_batch(None);
        let mut chip = batch
            .piece(&piece, GridTransform::identity(), 0., true)
            .unwrap()
            .unwrap();
        let updates = chip
            .volume
            .tiles
            .publish(&chip.volume.grid, roxlap_render::Backend::Cpu)
            .unwrap();
        assert_eq!(updates.keys().collect::<Vec<_>>(), [[0; 3]]);
        for cell in piece.cells {
            let at = PIVOT + (cell.at - chip.origin);
            assert_eq!(chip.volume.grid.voxel_color(at), Some(cell.color));
            assert_eq!(chip.volume.grid.material(at), Some(cell.material));
        }
    }

    #[test]
    fn debris_budget_rechecks_worker_output_when_the_host_slows_down() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works::default();
        let t = GridTransform::identity();
        let mut pieces: Vec<_> = (0..20).map(|x| column(x, 32, SANDSTONE)).collect();
        pieces[18].loose = true;
        let mut batch = works.chip_batch(None);
        batch.pins.push(IVec3::new(19, 0, 9));
        let prepared = batch.prepare(&pieces, t, 3.).unwrap();
        assert_eq!(prepared.iter().flatten().count(), 20);
        for _ in 0..24 {
            works.observe_destruction_time(Duration::from_millis(32));
        }
        works
            .eject(&mut world, t, pieces, prepared, |_| (DVec3::ZERO, DVec3::X))
            .unwrap();
        let ids = works.bodies(Kind::DEBRIS);
        assert_eq!(ids.len(), 18);
        for (i, x) in [(15, 15.), (16, 18.), (17, 19.)] {
            assert_eq!(world.body(ids[i]).unwrap().position.x, x);
        }
    }

    #[test]
    fn recheck_the_last_slot_at_commit_and_always_keep_structural_and_pinned_bodies() {
        for slots in [0, 1] {
            let mut world = PhysicsWorld::new(Config::default()).unwrap();
            let mut works = Works::default();
            let t = GridTransform::identity();
            let mut pieces = [0, 1, 2].map(|x| column(x, 32, SANDSTONE));
            pieces[1].loose = true;
            let mut batch = works.chip_batch(None);
            batch.pins.push(IVec3::new(2, 0, 9));
            let prepared = batch.prepare(&pieces, t, 3.).unwrap();
            assert_eq!(prepared.iter().flatten().count(), 3);
            works.set_debris_budget(slots);
            works
                .eject(&mut world, t, pieces.into(), prepared, |_| {
                    (DVec3::ZERO, DVec3::X)
                })
                .unwrap();
            let ids = works.bodies(Kind::DEBRIS);
            assert_eq!(ids.len(), 2 + slots);
            for (i, id) in ids.into_iter().enumerate() {
                let state = world.body(id).unwrap();
                let x = i + 1 - slots;
                assert_eq!(state.position.x, x as f64);
                assert_eq!(
                    state.velocity,
                    if x == 0 {
                        DVec3::X * 3. * SCALE
                    } else {
                        DVec3::ZERO
                    }
                );
            }
        }
    }

    #[test]
    fn breaking_the_last_support_transfers_the_ram_to_the_lintel() {
        let mut scene = crate::architecture::build();
        let id = scene.query_grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        // Leave just one column of sandstone across the saw cut.
        for x in [WEST, EAST] {
            g.set_rect(
                IVec3::new(x - 4, -59, 146),
                IVec3::new(x + 4, -53, 152),
                None,
            );
        }
        let last = IVec3::new(WEST, -53, 149);
        g.set_rect(
            last - IVec3::Z * 3,
            last + IVec3::Z * 3,
            Some(paint(0xca_83_60)),
        );
        let mut world = PhysicsWorld::with_paged_terrain(Config {
            units_per_meter: SCALE,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::default();
        works.install_ram(&mut world).unwrap();
        let rope = works.cables[0];
        let ram = works.bodies(Kind::RAM)[0];
        let mut chips = configure(id);
        let center = last.as_dvec3() + DVec3::splat(0.5);
        let mut ball = Body::ball(center + DVec3::Y * 8., 1., 2.);
        ball.velocity = DVec3::NEG_Y * 160.;
        let shot = world.spawn(ball).unwrap();
        let mut hits = Impacts::default();
        let start = Instant::now();
        let mut ticks = 0;
        loop {
            assert!(start.elapsed() < Duration::from_secs(8));
            if !world
                .step_with_impacts(
                    &scene,
                    &[Anchor {
                        center,
                        radius: 100.,
                    }],
                    &mut hits,
                )
                .unwrap()
                .advanced
            {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            ticks += 1;
            assert!(ticks < 12);
            if hits.terrain().iter().any(|h| h.body == shot) {
                // Classifying the same contact as the walker must suppress it.
                works
                    .strike_terrain(&mut world, &mut scene, &mut chips, hits.terrain(), shot)
                    .unwrap();
                assert!(scene.grid(id).unwrap().voxel_solid(last));
                works
                    .strike_terrain(&mut world, &mut scene, &mut chips, hits.terrain(), ram)
                    .unwrap();
                break;
            }
        }
        assert!(!scene.grid(id).unwrap().voxel_solid(last));
        assert!(!scene.grid(id).unwrap().voxel_solid(RAM_PIN.as_ivec3()));
        let Some([Local(beam, _), Local(ball, _)]) = world.joint_attachments(rope) else {
            panic!("the ram should stay attached to the falling lintel");
        };
        assert_eq!(ball, ram);
        assert_eq!(works.kind(beam), Some(Kind::DEBRIS));
        assert!(works.count(beam) > 8192);
    }
}
