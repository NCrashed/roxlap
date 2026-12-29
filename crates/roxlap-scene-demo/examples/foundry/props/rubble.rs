//! One terrain layer per scene. Probe sleepers in bounded
//! batches. Unsupported deposits take priority over adding new ones.
use super::{Kind, Works, cascade::on_ground};
use glam::DVec3;
use roxlap_physics::{
    Anchor, BodyId, PhysicsWorld, RubbleLayer, RubbleOutcome, RubblePolicy, TerrainChipping,
    TerrainPiece,
};
use roxlap_scene::{GridId, GridTransform, RayHit, Scene};
use std::{
    collections::{BTreeMap, HashMap},
    io,
};

pub(super) const MAX_STONE_CELLS: u32 = 8192;

fn rubble_limit(policy: &mut RubblePolicy, arg: &str) -> io::Result<()> {
    let (key, value) = arg.split_once('=').unwrap_or((arg, ""));
    let invalid = || io::Error::other(format!("invalid value for {key}"));
    match key {
        "--rubble-max-angle" => {
            policy.max_angle_degrees = Some(value.parse().map_err(|_| invalid())?);
        }
        "--rubble-max-cells" => policy.max_cells = value.parse().map_err(|_| invalid())?,
        "--rubble-shift" => policy.max_vertical_shift = value.parse().map_err(|_| invalid())?,
        "--liftable-rubble" | "--rubble-sleep" => return Err(invalid()),
        _ => {}
    }
    Ok(())
}

const DEFAULT_RUBBLE: RubblePolicy = RubblePolicy {
    max_cells: MAX_STONE_CELLS,
    ..RubblePolicy::terrain()
};

fn rubble_policy(flags: impl IntoIterator<Item = impl AsRef<str>>) -> io::Result<RubblePolicy> {
    let mut policy = DEFAULT_RUBBLE;
    for arg in flags {
        match arg.as_ref() {
            "--liftable-rubble" => policy.allow_lift = true,
            "--rubble-sleep" => policy.require_sleep = true,
            arg => rubble_limit(&mut policy, arg)?,
        }
    }
    if policy.max_cells > MAX_STONE_CELLS {
        return Err(io::Error::other(format!(
            "--rubble-max-cells exceeds the {MAX_STONE_CELLS}-cell tick budget"
        )));
    }
    // Never let repeated grabs turn a resampled diagonal into a new source.
    if policy.allow_lift {
        policy.max_angle_degrees.get_or_insert(5.);
    }
    Ok(policy)
}

// Inspect up to half a second's worth of the old one-body scan, but only
// rasterise a few candidates and dirty terrain once per completed tick.
const SCAN: usize = 32;
const ATTEMPTS: usize = 3;
const RETRY: u64 = 120;

// Do not keep voxelising the same impossible fit when both the pose and
// supporting grids are unchanged. Awake or edited pieces can try again.
#[derive(PartialEq)]
struct Stamp {
    position: DVec3,
    rotation: glam::DQuat,
    cells: u32,
    revisions: [u64; 2],
}

struct Deferred {
    retry: u64,
    stamp: Stamp,
    blocker: Option<(BodyId, DVec3, glam::DQuat)>,
}

impl Deferred {
    fn unchanged(&self, tick: u64, stamp: &Stamp, world: &PhysicsWorld) -> bool {
        if tick < self.retry {
            return true;
        }
        if *stamp != self.stamp {
            return false;
        }
        let Some((id, position, rotation)) = self.blocker else {
            return true;
        };
        // A shape can be edited in place. Recheck even a stationary
        // obstacle after ten seconds, within the usual projection budget.
        tick < self.retry + 4 * RETRY
            && world
                .body(id)
                .is_some_and(|b| b.position == position && b.rotation == rotation)
    }
}

#[derive(Default)]
struct Candidates {
    cursor: usize,
    tick: u64,
    deferred: HashMap<BodyId, Deferred>,
}

impl Candidates {
    fn advance(&mut self, world: &PhysicsWorld) {
        self.tick += 1;
        if self.tick.is_multiple_of(RETRY) {
            self.deferred.retain(|&id, _| world.body(id).is_some());
        }
    }

    fn defer(
        &mut self,
        id: BodyId,
        stamp: Stamp,
        outcome: RubbleOutcome,
        world: &mut PhysicsWorld,
        supports: Option<[GridId; 2]>,
    ) {
        let blocker = match outcome {
            RubbleOutcome::Occupied(other) => {
                // A supported fit with no room to merge can rest at the
                // original pose. Lost support or an impact still wakes it.
                if let Some(grids) = supports {
                    world.rest_debris(id, |grid, _| grids.contains(&grid));
                }
                world.body(other).map(|b| (other, b.position, b.rotation))
            }
            _ => None,
        };
        self.deferred.insert(
            id,
            Deferred {
                retry: self.tick + RETRY,
                stamp,
                blocker,
            },
        );
    }

    fn probe(
        &self,
        prop: &super::Prop,
        world: &PhysicsWorld,
        revisions: [u64; 2],
        policy: RubblePolicy,
    ) -> Option<Stamp> {
        let cells = prop.volume.shape.count();
        if !prop.fragment || prop.kind != Kind::DEBRIS || cells > policy.max_cells {
            return None;
        }
        let b = world.body(prop.id)?;
        if b.suspended || (policy.require_sleep && !b.sleeping) {
            return None;
        }
        let stamp = Stamp {
            position: b.position,
            rotation: b.rotation,
            cells,
            revisions,
        };
        let waiting = self
            .deferred
            .get(&prop.id)
            .is_some_and(|d| d.unchanged(self.tick, &stamp, world));
        (!waiting).then_some(stamp)
    }
}

// Outside the player's radius a falling body may have been suspended in
// midair when a building's short-lived anchor expired. Finish one cluster
// at a time after the surge, never baking suspended poses into the ground.
#[derive(Default)]
struct Distant {
    visited: Vec<Anchor>,
    focus: Option<Anchor>,
    remaining: u32,
    stops: u8,
}

impl Distant {
    fn start(&mut self) {
        // Give the last buildings a chance to release their debris before
        // choosing the first pile. End the pass even if streaming replaces
        // every body handle or more props enter the region later.
        *self = Self {
            remaining: 120,
            stops: 6,
            ..Self::default()
        };
    }

    fn advance(&mut self, world: &PhysicsWorld, props: &[super::Prop]) {
        if self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        if self.remaining != 0 {
            return;
        }
        self.focus = None;
        if self.stops > 0 {
            self.stops -= 1;
            self.remaining = 180;
            self.focus = self.choose(world, props);
            if let Some(anchor) = self.focus {
                self.visited.push(anchor);
            }
        }
    }

    // Only spend a visit on clusters. The player can still wake isolated
    // stones by walking up to them.
    fn choose(&self, world: &PhysicsWorld, props: &[super::Prop]) -> Option<Anchor> {
        let mut groups = BTreeMap::<_, (usize, DVec3)>::new();
        for p in props
            .iter()
            .filter(|p| p.fragment && p.kind == Kind::DEBRIS)
        {
            if let Some(b) = world.body(p.id).filter(|b| b.suspended) {
                let key = (b.position / 96.).floor().as_ivec3().to_array();
                let group = groups.entry(key).or_default();
                group.0 += 1;
                group.1 += b.position;
            }
        }
        groups
            .into_values()
            .filter(|(n, _)| *n >= 4)
            .map(|(n, sum)| (n, sum / n as f64))
            .filter(|(_, center)| {
                self.visited
                    .iter()
                    .all(|a| a.center.distance_squared(*center) > a.radius * a.radius)
            })
            .max_by_key(|(n, _)| *n)
            .map(|(_, center)| Anchor {
                center,
                radius: 112.,
            })
    }
}

pub(super) struct Pile {
    base: GridId,
    distant: Distant,
    pub(super) layer: RubbleLayer,
    candidates: Candidates,
    ground: fn(glam::IVec3) -> bool,
}

impl Works {
    pub(super) fn enable_rubble(&mut self, scene: &mut Scene, grid: GridId) -> io::Result<()> {
        self.enable_rubble_in(
            scene,
            grid,
            super::cascade::rubble_region(),
            on_ground,
            crate::play::DEBRIS_STREAM,
        )
    }

    pub(super) fn enable_rubble_in(
        &mut self,
        scene: &mut Scene,
        grid: GridId,
        region: ([i32; 3], [u32; 3]),
        ground: fn(glam::IVec3) -> bool,
        stream: roxlap_physics::DebrisConfig,
    ) -> io::Result<()> {
        let mut layer = RubbleLayer::with_policy(scene, grid, DEFAULT_RUBBLE)?;
        layer.enable_streaming(stream)?;
        scene.grid_mut(layer.grid()).unwrap().gpu_residency_hint = Some(region);
        self.rubble = Some(Pile {
            base: grid,
            distant: Distant::default(),
            layer,
            candidates: Candidates::default(),
            ground,
        });
        Ok(())
    }

    pub fn configure_rubble(
        &mut self,
        flags: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> io::Result<()> {
        if let Some(pile) = &mut self.rubble {
            let mut policy = rubble_policy(flags)?;
            policy.require_sleep |= self.exact_debris;
            pile.layer.set_policy(policy)?;
            pile.candidates.deferred.clear();
        }
        Ok(())
    }

    pub fn can_lift_rubble(&self) -> bool {
        self.rubble
            .as_ref()
            .is_some_and(|p| p.layer.policy().allow_lift && !p.layer.is_empty())
    }

    pub fn finish_piles(&mut self, world: &PhysicsWorld, wave_ended: bool) {
        if let Some(pile) = &mut self.rubble {
            if wave_ended {
                pile.distant.start();
            } else {
                pile.distant.advance(world, &self.props);
            }
        }
    }

    pub fn pile_anchor(&self, anchors: &mut Vec<Anchor>) {
        if let Some(anchor) = self.rubble.as_ref().and_then(|pile| pile.distant.focus) {
            anchors.push(anchor);
        }
    }

    pub fn rubble_count(&self) -> usize {
        self.rubble.as_ref().map_or(0, |p| p.layer.len())
    }

    pub fn rubble_grids(&self) -> Option<(GridId, GridId)> {
        self.rubble.as_ref().map(|p| (p.base, p.layer.grid()))
    }

    pub fn rubble_voxels(&self) -> usize {
        self.rubble.as_ref().map_or(0, |p| p.layer.voxel_count())
    }

    pub fn cached_stones(&self) -> usize {
        self.rubble.as_ref().map_or(0, |p| p.layer.archived())
    }

    pub fn stream_rubble(
        &mut self,
        world: &PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        anchors: &[Anchor],
    ) -> io::Result<bool> {
        let Some(pile) = &mut self.rubble else {
            return Ok(true);
        };
        let status = pile
            .layer
            .pump(world, scene, &mut chips.materials, anchors)?;
        Ok(status.blocking == 0)
    }

    pub fn is_rubble(&self, grid: GridId) -> bool {
        self.rubble.as_ref().is_some_and(|p| p.layer.grid() == grid)
    }

    pub fn lift_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        hit: RayHit,
    ) -> io::Result<Option<BodyId>> {
        let Some(pile) = &mut self.rubble else {
            return Ok(None);
        };
        if hit.grid != pile.layer.grid() {
            return Ok(None);
        }
        let Some(piece) = pile
            .layer
            .lift(world, scene, &mut chips.materials, hit.voxel)?
        else {
            return Ok(None);
        };
        let t = scene.grid(hit.grid).unwrap().transform;
        let slot = self.props.len();
        self.restore_rubble(world, t, vec![piece])?;
        Ok(self.props.get(slot).map(|p| p.id))
    }

    fn restore_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        t: GridTransform,
        pieces: Vec<TerrainPiece>,
    ) -> io::Result<()> {
        // Loose pieces retain their mass even when all cosmetic chip slots are full.
        let prepared = self.chip_batch(self.backend).prepare(&pieces, t, 0.)?;
        self.eject(world, t, pieces, prepared, |p| (p.as_dvec3(), DVec3::ZERO))
    }

    pub fn update_rubble(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<()> {
        if self.rubble.is_some() && !self.release_stone(world, scene, chips)? {
            self.settle_next(world, scene, chips)?;
        }
        Ok(())
    }

    pub(super) fn release_stone(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<bool> {
        let pile = self.rubble.as_mut().unwrap();
        let Some(cut) = pile.layer.release(world, scene, &mut chips.materials)? else {
            return Ok(false);
        };
        let t = scene.grid(pile.layer.grid()).unwrap().transform;
        self.restore_rubble(world, t, cut.pieces)?;
        Ok(true)
    }

    fn settle_next(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
    ) -> io::Result<()> {
        let pile = self.rubble.as_mut().unwrap();
        let scan = &mut pile.candidates;
        scan.advance(world);
        let revisions =
            [pile.base, pile.layer.grid()].map(|id| scene.grid(id).unwrap().mutation_counter());
        let (mut tries, mut cells) = (0, 0);
        for _ in 0..SCAN.min(self.props.len()) {
            let index = scan.cursor % self.props.len();
            let prop = &mut self.props[index];
            scan.cursor = index + 1;
            let Some(stamp) = scan.probe(prop, world, revisions, pile.layer.policy()) else {
                continue;
            };
            if !pile.layer.ready_to_pack(world, prop.id) {
                continue;
            }
            let count = stamp.cells;
            if cells + count > MAX_STONE_CELLS {
                scan.cursor = index;
                break;
            }
            let outcome = pile.layer.try_pack_detailed(
                world,
                scene,
                &mut chips.materials,
                &prop.debris(),
                pile.ground,
            )?;
            if outcome == RubbleOutcome::Merged {
                self.props.swap_remove(index);
                scan.cursor = index;
                break;
            }
            let supports = (!self.exact_debris).then_some([pile.base, pile.layer.grid()]);
            scan.defer(prop.id, stamp, outcome, world, supports);
            cells += count;
            tries += 1;
            if tries == ATTEMPTS {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        architecture::paint,
        edit::{PIVOT, Volume},
        props::{cascade::Arcade, stonework::GRANITE},
    };
    use glam::{DVec3, IVec3};
    use roxlap_physics::{Anchor, Config, PhysicsWorld, VoxelVolume};
    use roxlap_scene::GridTransform;

    impl super::Works {
        pub(crate) fn drop_test_stone(
            &mut self,
            world: &mut PhysicsWorld,
            pos: IVec3,
        ) -> super::BodyId {
            let mut v = VoxelVolume::default();
            for x in -2..=2 {
                for y in -2..=2 {
                    for z in 0..4 {
                        v.set_voxel(PIVOT + IVec3::new(x, y, z), Some(paint(0xb9_64_46)));
                    }
                }
            }
            v.fill_material(GRANITE);
            self.detach(
                world,
                GridTransform::identity(),
                pos,
                Volume::debris(v, 1.).unwrap(),
                DVec3::ZERO,
            )
            .unwrap();
            self.props.last().unwrap().id
        }
    }

    #[test]
    fn rubble_flags_choose_terrain_or_rigid_lifting_and_reject_bad_limits() {
        let standard = super::rubble_policy([] as [&str; 0]).unwrap();
        assert!(!standard.allow_lift);
        assert_eq!(standard.max_angle_degrees, None);
        assert_eq!(standard.max_cells, 8192);
        let reversible = super::rubble_policy(["--liftable-rubble"]).unwrap();
        assert!(reversible.allow_lift);
        assert_eq!(reversible.max_angle_degrees, Some(5.));
        let strict = super::rubble_policy([
            "--rubble-max-angle=1.5",
            "--rubble-shift=0",
            "--rubble-max-cells=256",
            "--rubble-sleep",
        ])
        .unwrap();
        assert_eq!(strict.max_angle_degrees, Some(1.5));
        assert_eq!(strict.max_vertical_shift, 0);
        assert_eq!(strict.max_cells, 256);
        assert!(strict.require_sleep);
        let mut scene = roxlap_scene::Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        let mut works = super::Works::default();
        works.enable_rubble(&mut scene, base).unwrap();
        for arg in [
            "--rubble-max-angle=NaN",
            "--rubble-max-angle=-1",
            "--rubble-max-cells=8193",
            "--rubble-max-cells=0",
            "--rubble-shift=3",
            "--rubble-max-cells=abc",
            "--rubble-shift",
            "--rubble-max-angle=bad",
            "--rubble-sleep=no",
            "--liftable-rubble=false",
        ] {
            assert!(works.configure_rubble([arg]).is_err(), "{arg}");
        }
    }

    #[test]
    fn distant_settling_visits_one_frozen_pile_at_a_time_and_finishes() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut scene = roxlap_scene::Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        let mut works = super::Works::default();
        works.enable_rubble(&mut scene, base).unwrap();
        for x in [300, 600] {
            for y in 0..12 {
                works.drop_test_stone(&mut world, IVec3::new(x, y * 6, 10));
            }
        }
        let player = Anchor {
            center: DVec3::ZERO,
            radius: 12.,
        };
        assert!(world.step(&scene, &[player]).unwrap().advanced);
        let mut visits = Vec::new();
        for tick in 0..1500 {
            works.finish_piles(&world, tick == 0);
            let mut anchors = vec![player];
            works.pile_anchor(&mut anchors);
            assert_eq!(
                anchors.len(),
                if (120..480).contains(&tick) { 2 } else { 1 }
            );
            if let Some(a) = anchors.get(1) {
                let x = a.center.x;
                if visits.last() != Some(&x) {
                    assert_eq!(tick, 120 + visits.len() * 180);
                    visits.push(x);
                }
            }
        }
        assert_eq!(visits.len(), 2);
        let mut anchors = vec![player];
        works.pile_anchor(&mut anchors);
        assert_eq!(anchors.len(), 1);
    }

    fn stone_court() -> (
        roxlap_scene::Scene,
        PhysicsWorld,
        super::Works,
        roxlap_physics::TerrainChipping,
        roxlap_scene::GridId,
    ) {
        let world = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
        let mut scene = roxlap_scene::Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        scene.grid_mut(base).unwrap().set_rect(
            [-8, -8, 12].into(),
            [8, 8, 13].into(),
            Some(paint(0x84_b1_ad)),
        );
        let mut works = super::Works::default();
        works
            .enable_rubble_in(
                &mut scene,
                base,
                ([-1, -1, 0], [2, 2, 1]),
                |p| p.z == 12,
                crate::play::DEBRIS_STREAM,
            )
            .unwrap();
        let chips = roxlap_physics::TerrainChipping::default();
        (scene, world, works, chips, base)
    }

    #[test]
    fn occupied_stone_can_rest_on_its_support_until_the_neighbour_leaves() {
        let (mut scene, mut world, mut works, mut chips, _) = stone_court();
        let pos = IVec3::new(0, 0, 8);
        let id = works.drop_test_stone(&mut world, pos);
        let anchor = Anchor {
            center: pos.as_dvec3(),
            radius: 30.,
        };
        for _ in 0..180 {
            while !world.step(&scene, &[anchor]).unwrap().advanced {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if works
                .rubble
                .as_ref()
                .unwrap()
                .layer
                .ready_to_pack(&world, id)
            {
                break;
            }
        }
        assert!(!world.body(id).unwrap().sleeping);
        let blocker = world
            .spawn(roxlap_physics::Body::ball([0.5, 0.5, 8.5].into(), 0.25, 1.))
            .unwrap();
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert!(world.resting_debris(id));
        let retry = works.rubble.as_ref().unwrap().candidates.deferred[&id].retry;
        for _ in 0..=super::RETRY {
            works
                .update_rubble(&mut world, &mut scene, &mut chips)
                .unwrap();
        }
        assert_eq!(
            works.rubble.as_ref().unwrap().candidates.deferred[&id].retry,
            retry
        );
        assert!(world.remove(blocker));
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert!(world.body(id).is_none());
        assert_eq!(works.rubble_count(), 1);
    }

    #[test]
    fn mixed_fragments_settle_behind_awake_props_in_one_tick() {
        let (mut scene, mut world, mut works, mut chips, base) = stone_court();
        for x in 0..8 {
            works.drop_test_stone(&mut world, IVec3::new(x * 8, 0, -300));
        }
        let pos = IVec3::new(0, 0, 8);
        let id = works.drop_test_stone(&mut world, pos);
        let timber = crate::props::stonework::TIMBER;
        works
            .props
            .last_mut()
            .unwrap()
            .volume
            .grid
            .set_material(PIVOT, timber);
        let anchor = Anchor {
            center: pos.as_dvec3(),
            radius: 30.,
        };
        for _ in 0..300 {
            while !world.step(&scene, &[anchor]).unwrap().advanced {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if world.body(id).unwrap().sleeping {
                break;
            }
        }
        assert!(world.body(id).unwrap().sleeping);
        // No ground under the sleeper yet. A stationary failed probe should
        // cost nothing until the supporting terrain actually changes.
        scene
            .grid_mut(base)
            .unwrap()
            .set_rect([-8, -8, 12].into(), [8, 8, 13].into(), None);
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        let retry = works.rubble.as_ref().unwrap().candidates.deferred[&id].retry;
        for _ in 0..=super::RETRY {
            works
                .update_rubble(&mut world, &mut scene, &mut chips)
                .unwrap();
        }
        assert_eq!(
            works.rubble.as_ref().unwrap().candidates.deferred[&id].retry,
            retry
        );
        scene.grid_mut(base).unwrap().set_rect(
            [-8, -8, 12].into(),
            [8, 8, 13].into(),
            Some(paint(0x84_b1_ad)),
        );
        // A body can leave the destination without changing the original
        // sleeper's pose or either terrain revision.
        let blocker = world
            .spawn(roxlap_physics::Body::ball([0.5, 0.5, 8.5].into(), 0.25, 1.))
            .unwrap();
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert!(world.remove(blocker));
        for _ in 1..super::RETRY {
            works
                .update_rubble(&mut world, &mut scene, &mut chips)
                .unwrap();
            assert_eq!(works.rubble_count(), 0);
        }
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert_eq!(works.rubble_count(), 1);
        assert!(world.body(id).is_none());
        assert_eq!(works.fragments(), 8);
        let grid = works.rubble.as_ref().unwrap().layer.grid();
        assert_eq!(chips.materials.at(grid, pos), timber);
        assert_eq!(chips.materials.at(grid, pos + IVec3::Z), GRANITE);
    }

    #[test]
    fn paving_receives_a_sleeping_stone_and_gives_it_back_after_an_undercut() {
        let mut world = PhysicsWorld::with_paged_terrain(Config {
            units_per_meter: crate::play::SCALE,
            ..Config::default()
        })
        .unwrap();
        let (mut scene, mut chips, mut works, arcade) = Arcade::build_temple(&mut world).unwrap();
        let id = scene.grids().next().unwrap().0;
        let pos = IVec3::new(-93, 0, 152);
        works.configure_rubble(["--liftable-rubble"]).unwrap();
        let live = works.drop_test_stone(&mut world, pos);
        let settle = |works: &mut crate::props::Works,
                      world: &mut PhysicsWorld,
                      scene: &mut roxlap_scene::Scene,
                      chips: &mut roxlap_physics::TerrainChipping| {
            let anchor = Anchor {
                center: pos.as_dvec3(),
                radius: 230.,
            };
            let start = std::time::Instant::now();
            for _ in 0..450 {
                while !world.step(scene, &[anchor]).unwrap().advanced {
                    assert!(start.elapsed().as_secs() < 10);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                works.update_rubble(world, scene, chips).unwrap();
                if works.rubble_count() > 0 {
                    break;
                }
            }
            assert_eq!(works.rubble_count(), 1);
        };
        settle(&mut works, &mut world, &mut scene, &mut chips);
        assert!(world.body(live).is_none());
        assert_eq!(works.fragments(), 0);
        let hit = scene.raycast(pos.as_dvec3(), DVec3::Z, 20.).unwrap();
        assert_ne!(hit.grid, id);
        assert_eq!(chips.materials.at(hit.grid, hit.voxel), GRANITE);
        assert_eq!(arcade.columns().count(), 20);
        let picked = works
            .lift_rubble(&mut world, &mut scene, &mut chips, hit)
            .unwrap()
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert!(world.body(picked).is_some());
        assert_eq!(works.fragments(), 1);
        settle(&mut works, &mut world, &mut scene, &mut chips);
        assert!(world.body(picked).is_none());
        assert_eq!(works.fragments(), 0);
        scene
            .grid_mut(id)
            .unwrap()
            .set_rect([-97, -4, 160].into(), [-89, 4, 167].into(), None);
        works
            .update_rubble(&mut world, &mut scene, &mut chips)
            .unwrap();
        assert_eq!(works.rubble_count(), 0);
        assert_eq!(works.fragments(), 1);
        let stone = works.props.last().unwrap();
        assert_ne!(stone.id, live);
        assert_eq!(stone.volume.shape.count(), 100);
        assert!(
            stone
                .volume
                .grid
                .cells()
                .all(|(p, _)| stone.volume.grid.material(p) == Some(GRANITE))
        );
        assert!(!scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
    }
}
