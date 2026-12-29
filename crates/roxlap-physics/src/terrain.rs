//! Single-owner simulation. Workers only receive immutable VXL snapshots or archive handles.
use crate::{Anchor, Config, DT, geometry, invalid, pose, rp, vec};
use glam::{DVec3, IVec3};
use roxlap_formats::vxl::Vxl;
use roxlap_scene::{
    CHUNK_SIZE_XY, CHUNK_SIZE_Z, Grid, GridId, Scene, SceneInstance, Solidity,
    archive::ArchivedChunk,
};
use std::{collections::HashMap, io, sync::mpsc, thread};

/// Progress for the current union of regions, counting each chunk once.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerrainStatus {
    /// Requested chunks, including those still queued and known-empty shapes.
    pub chunks: usize,
    /// Number of installed, nonempty terrain colliders.
    pub colliders: usize,
    /// Work not yet drained, including obsolete jobs. Never exceeds the configured limit.
    pub in_flight: usize,
    /// Requested chunks that have not finished building.
    pub pending: usize,
    /// Pending chunks intersecting a body's next predicted motion.
    pub blocking: usize,
}

impl TerrainStatus {
    /// All requested terrain has been processed, including empty chunks.
    #[must_use]
    pub fn is_ready(self) -> bool {
        self.pending == 0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Key(GridId, IVec3);

#[derive(Clone, Copy, PartialEq)]
struct Revision {
    scene: SceneInstance,
    version: u64,
    scale: f64,
}

struct Request {
    revision: Revision,
    pose: rp::Pose,
    distance: f64,
    blocking: bool,
}

type Requests = HashMap<Key, Request>;

fn origin(at: IVec3) -> DVec3 {
    let xy = f64::from(CHUNK_SIZE_XY);
    at.as_dvec3() * DVec3::new(xy, xy, f64::from(CHUNK_SIZE_Z))
}

fn prefer_sparse_index(radius: f64, count: usize) -> bool {
    (radius / f64::from(CHUNK_SIZE_XY)).powi(3) > count as f64
}

fn nearby(grid: &Grid, eye: DVec3, radius: f64, mut visit: impl FnMut(IVec3, f64)) {
    // For a tiny grid scale, a walk through the entire surrounding *air* can
    // cost more than inspecting the sparse index. Never inflate pages here.
    if prefer_sparse_index(radius, grid.chunk_count()) {
        let local = grid.transform.world_to_local(eye);
        for &at in grid.chunk_indices() {
            let lo = origin(at);
            let d2 = local.distance_squared(local.clamp(lo, lo + origin(IVec3::ONE)));
            if d2 <= radius * radius {
                visit(at, d2);
            }
        }
    } else {
        grid.nearby_chunks(eye, radius, visit);
    }
}

fn valid_grid(grid: &Grid) -> bool {
    let t = grid.transform;
    crate::positive(t.voxel_world_size) && t.origin.is_finite() && t.rotation.is_normalized()
}

fn request_region(
    requests: &mut Requests,
    scene: &Scene,
    region: Anchor,
    blocking: bool,
) -> io::Result<()> {
    if !region.center.is_finite() || !region.radius.is_finite() || region.radius < 0. {
        return Err(invalid("expected a finite anchor with nonnegative radius"));
    }
    for (id, grid) in scene.query_grids() {
        let t = grid.transform;
        let scale = t.voxel_world_size;
        let radius = region.radius / scale;
        if !valid_grid(grid) || !radius.is_finite() {
            return Err(invalid("invalid terrain transform or scaled radius"));
        }
        let visit = |at: IVec3, d2: f64| {
            let distance = d2 * scale * scale;
            let request = requests.entry(Key(id, at)).or_insert_with(|| Request {
                revision: Revision {
                    scene: scene.instance(),
                    version: grid.chunk_version(at),
                    scale,
                },
                pose: pose(t.origin + t.rotation * (origin(at) * scale), t.rotation),
                distance,
                blocking,
            });
            request.blocking |= blocking;
            request.distance = request.distance.min(distance);
        };
        nearby(grid, region.center, radius, visit);
    }
    Ok(())
}

fn requests(
    sim: &rp::PhysicsWorld,
    scene: &Scene,
    anchors: &[Anchor],
    active: &crate::joint::Active,
) -> io::Result<Requests> {
    let mut result = Requests::new();
    for &anchor in anchors {
        request_region(&mut result, scene, anchor, false)?;
    }
    for region in sweeps(sim, active) {
        request_region(&mut result, scene, region, true)?;
    }
    Ok(result)
}

// Disk-backed rubble needs the same next-step guard as terrain, including
// attached bodies and high velocities beyond the last player anchor.
pub(crate) fn sweeps<'a>(
    sim: &'a rp::PhysicsWorld,
    active: &'a crate::joint::Active,
) -> impl Iterator<Item = Anchor> + 'a {
    active.iter().map(|&id| {
        let b = &sim.bodies[id];
        let center = vec(b.center_of_mass());
        // A sphere around the centre of mass covers arbitrary rotations. Include travel for this tick
        // even if the body is about to leave the last anchor.
        let extent = b
            .colliders()
            .iter()
            .map(|&h| {
                let bounds = sim.colliders[h].shape().compute_local_bounding_sphere();
                bounds.center.distance(b.local_center_of_mass()) + bounds.radius
            })
            .fold(0., f64::max);
        let radius = extent
            + DT * (b.linvel().length() + sim.gravity.length() * DT)
            + sim.integration_parameters.length_unit * 0.01;
        Anchor { center, radius }
    })
}

enum Source {
    Resident(Vxl),
    Archived(ArchivedChunk),
}

impl Source {
    fn snapshot(grid: &Grid, at: IVec3) -> Self {
        if let Some(page) = grid.archived_chunk(at) {
            Self::Archived(page.clone())
        } else {
            Self::Resident(grid.chunks[&at].clone())
        }
    }

    fn read(&self) -> io::Result<&Vxl> {
        match self {
            Self::Resident(v) => Ok(v),
            Self::Archived(page) => page.load(),
        }
    }
}

struct Job {
    key: Key,
    scale: f64,
    source: Source,
    paged: bool,
}
type Built = io::Result<Vec<(IVec3, rp::SharedShape)>>;

fn worker(input: &mpsc::Receiver<Job>, output: &mpsc::Sender<(Key, Built)>, policy: Solidity) {
    for job in input {
        let shape = job
            .source
            .read()
            .map(|v| geometry::terrain_shapes(v, policy, job.scale, job.paged));
        if output.send((job.key, shape)).is_err() {
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Patch {
    Cut,
    Deposit,
}

struct Tile {
    revision: Revision,
    pose: rp::Pose,
    handles: HashMap<IVec3, rp::ColliderHandle>,
}

pub(super) struct Terrain {
    installed: HashMap<Key, Tile>,
    pub(super) paged: bool,
    pub(super) policy: Solidity,
    owners: HashMap<rp::ColliderHandle, (Key, IVec3)>,
    // At most one build per key. A retired job still occupies its slot until drained.
    jobs: HashMap<Key, Revision>,
    limit: usize,
    submit: mpsc::Sender<Job>,
    results: mpsc::Receiver<(Key, Built)>,
}

fn disconnected() -> io::Error {
    io::Error::other("physics terrain worker disconnected")
}

fn add_shape(
    sim: &mut rp::PhysicsWorld,
    pos: rp::Pose,
    shape: rp::SharedShape,
) -> rp::ColliderHandle {
    let collider = rp::ColliderBuilder::new(shape).position(pos).friction(0.7);
    let handle = sim.insert_collider(collider, None);
    wake_near(sim, handle);
    handle
}

impl Terrain {
    // Additional player steps must not cross a still-streaming page, even
    // when the ordinary single-tick sweep was safe.
    pub(super) fn ready_for(&self, scene: &Scene, region: Anchor) -> io::Result<bool> {
        let mut wanted = Requests::new();
        request_region(&mut wanted, scene, region, true)?;
        Ok(wanted.iter().all(|(key, request)| {
            self.installed
                .get(key)
                .is_some_and(|tile| tile.revision == request.revision && tile.pose == request.pose)
        }))
    }

    pub(super) fn owner(
        &self,
        handle: rp::ColliderHandle,
    ) -> Option<(GridId, IVec3, IVec3, IVec3, u64)> {
        let &(key, at) = self.owners.get(&handle)?;
        let size = if self.paged {
            IVec3::splat(geometry::PAGE)
        } else {
            origin(IVec3::ONE).as_ivec3()
        };
        let lo = origin(key.1).as_ivec3() + at;
        Some((
            key.0,
            key.1,
            lo,
            lo + size - IVec3::ONE,
            self.installed[&key].revision.version,
        ))
    }

    // Only advance the installed revision if every edit since its bake is ours.
    pub(super) fn patch(
        &mut self,
        sim: &mut rp::PhysicsWorld,
        scene: &Scene,
        id: GridId,
        changes: &crate::chips::Changes,
        edit: Patch,
    ) -> usize {
        if !self.paged {
            return 0;
        }
        let grid = scene.grid(id).unwrap();
        let t = grid.transform;
        let mut count = 0;
        for (&coords, (before, pages)) in changes {
            let chunk = IVec3::from_array(coords);
            let key = Key(id, chunk);
            let Some(tile) = self.installed.get_mut(&key) else {
                continue;
            };
            if tile.revision
                != (Revision {
                    scene: scene.instance(),
                    version: *before,
                    scale: t.voxel_world_size,
                })
            {
                continue;
            }
            let pos = pose(
                t.origin + t.rotation * (origin(chunk) * t.voxel_world_size),
                t.rotation,
            );
            for &page in pages {
                let at = IVec3::from_array(page);
                let shape = geometry::page(
                    grid.chunk(chunk).unwrap(),
                    self.policy,
                    t.voxel_world_size,
                    at,
                );
                let old = tile.handles.get(&at).copied();
                // An additive edit preserves all existing support faces. Keep
                // the handle tracked by Rest. Cuts must invalidate it instead.
                if let (Patch::Deposit, Some(handle), Some(new)) = (edit, old, &shape) {
                    sim.colliders[handle].set_shape(new.clone());
                } else {
                    if let Some(handle) = old {
                        wake_near(sim, handle);
                        self.owners.remove(&handle);
                        tile.handles.remove(&at);
                        sim.remove_collider(handle);
                    }
                    if let Some(new) = shape {
                        let handle = add_shape(sim, pos, new);
                        self.owners.insert(handle, (key, at));
                        tile.handles.insert(at, handle);
                    }
                }
                count += 1;
            }
            tile.revision.version = grid.chunk_version(chunk);
        }
        count
    }

    pub(super) fn new(config: Config) -> io::Result<Self> {
        let (submit, input) = mpsc::channel();
        let (output, results) = mpsc::channel();
        thread::Builder::new()
            .name("roxlap-terrain".into())
            .spawn(move || worker(&input, &output, config.solidity))?;
        Ok(Self {
            installed: HashMap::new(),
            owners: HashMap::new(),
            paged: false,
            policy: config.solidity,
            jobs: HashMap::new(),
            limit: config.max_in_flight,
            submit,
            results,
        })
    }

    fn retire(&mut self, sim: &mut rp::PhysicsWorld, wanted: &Requests) {
        self.installed.retain(|key, tile| {
            let Some(req) = wanted.get(key).filter(|r| r.revision == tile.revision) else {
                for &handle in tile.handles.values() {
                    wake_near(sim, handle);
                    self.owners.remove(&handle);
                    sim.remove_collider(handle);
                }
                return false;
            };
            // A stationary chunk pays one pose comparison regardless of page count.
            if tile.pose != req.pose {
                for &handle in tile.handles.values() {
                    wake_near(sim, handle);
                    sim.colliders[handle].set_position(req.pose);
                    wake_near(sim, handle);
                }
                tile.pose = req.pose;
            }
            true
        });
    }

    fn install(&mut self, sim: &mut rp::PhysicsWorld, wanted: &Requests) -> io::Result<()> {
        loop {
            let (key, result) = match self.results.try_recv() {
                Ok(msg) => msg,
                Err(mpsc::TryRecvError::Empty) => return Ok(()),
                Err(mpsc::TryRecvError::Disconnected) => return Err(disconnected()),
            };
            let revision = self.jobs.remove(&key).expect("one completion per job");
            let Some(req) = wanted.get(&key).filter(|r| r.revision == revision) else {
                continue;
            };
            let mut tile = Tile {
                revision,
                pose: req.pose,
                handles: HashMap::new(),
            };
            for (at, shape) in
                result.map_err(|e| io::Error::new(e.kind(), format!("terrain {key:?}: {e}")))?
            {
                let handle = add_shape(sim, req.pose, shape);
                self.owners.insert(handle, (key, at));
                tile.handles.insert(at, handle);
            }
            self.installed.insert(key, tile);
        }
    }

    fn dispatch(&mut self, scene: &Scene, wanted: &Requests) -> io::Result<()> {
        let mut missing: Vec<_> = wanted
            .iter()
            .filter(|(k, _)| !self.installed.contains_key(k) && !self.jobs.contains_key(k))
            .collect();
        missing.sort_unstable_by(|(ka, a), (kb, b)| {
            b.blocking
                .cmp(&a.blocking)
                .then_with(|| a.distance.total_cmp(&b.distance))
                .then_with(|| (ka.0, ka.1.to_array()).cmp(&(kb.0, kb.1.to_array())))
        });
        for (&key, req) in missing.into_iter().take(self.limit - self.jobs.len()) {
            let grid = scene.grid(key.0).expect("requested from this scene");
            let source = Source::snapshot(grid, key.1);
            self.submit
                .send(Job {
                    key,
                    scale: req.revision.scale,
                    source,
                    paged: self.paged,
                })
                .map_err(|_| disconnected())?;
            self.jobs.insert(key, req.revision);
        }
        Ok(())
    }

    pub(super) fn pump(
        &mut self,
        sim: &mut rp::PhysicsWorld,
        scene: &Scene,
        anchors: &[Anchor],
        active: &crate::joint::Active,
    ) -> io::Result<TerrainStatus> {
        let wanted = requests(sim, scene, anchors, active)?;
        self.retire(sim, &wanted);
        self.install(sim, &wanted)?;
        self.dispatch(scene, &wanted)?;
        Ok(TerrainStatus {
            chunks: wanted.len(),
            in_flight: self.jobs.len(),
            colliders: self.installed.values().map(|t| t.handles.len()).sum(),
            pending: wanted.len() - self.installed.len(),
            blocking: wanted
                .iter()
                .filter(|(k, r)| r.blocking && !self.installed.contains_key(k))
                .count(),
        })
    }
}

// A fixed collider can disappear without another body hitting its sleeping neighbours.
pub(super) fn wake_near(sim: &mut rp::PhysicsWorld, handle: rp::ColliderHandle) {
    use rapier3d_f64::parry::bounding_volume::BoundingVolume;
    let bounds = sim.colliders[handle]
        .compute_aabb()
        .loosened(0.01 * sim.integration_parameters.length_unit);
    let affected: Vec<_> = sim
        .bodies
        .iter()
        .filter(|(_, body)| {
            body.is_dynamic()
                && body.is_sleeping()
                && body
                    .colliders()
                    .iter()
                    .any(|&h| bounds.intersects(&sim.colliders[h].compute_aabb()))
        })
        .map(|(id, _)| id)
        .collect();
    for id in affected {
        sim.wake_up(id, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::{GridTransform, VoxColor};

    #[test]
    fn local_carve_keeps_unedited_collision_pages_installed() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let points = [
            IVec3::new(-1, 0, 3),
            IVec3::new(0, 0, 3),
            IVec3::new(34, 0, 3),
        ];
        for p in points {
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(p, Some(VoxColor::rgb(125, 44, 99)));
        }
        let mut world = crate::PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
        let anchors = [Anchor {
            center: DVec3::ZERO,
            radius: 64.,
        }];
        let start = std::time::Instant::now();
        while !world.pump(&scene, &anchors).unwrap().is_ready() {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let far = (Key(id, IVec3::ZERO), IVec3::X * 32);
        let handle = world.terrain.installed[&far.0].handles[&far.1];
        world.carve_cells(&mut scene, id, &points[..2], |_| VoxColor::rgb(1, 2, 3));
        let next = world.pump(&scene, &anchors).unwrap();
        assert!(next.is_ready());
        assert_eq!(next.colliders, 1);
        assert_eq!(world.terrain.installed[&far.0].handles[&far.1], handle);
        assert!(!scene.grid(id).unwrap().voxel_solid(points[0]));
        assert!(!scene.grid(id).unwrap().voxel_solid(points[1]));
        // A prior external write must still force a complete rebuild.
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(points[0], Some(VoxColor::rgb(5, 6, 7)));
        world.carve_cells(&mut scene, id, &[points[0]], |_| VoxColor::rgb(1, 2, 3));
        assert_eq!(world.pump(&scene, &anchors).unwrap().pending, 1);
    }

    #[test]
    fn large_maps_keep_local_requests_on_the_neighbourhood_path() {
        assert!(!prefer_sparse_index(128., 1_000_000));
        assert!(!prefer_sparse_index(2048., 4096));
        assert!(prefer_sparse_index(4096., 4096));
    }

    #[test]
    fn terrain_changes_only_wake_nearby_sleepers_with_a_scaled_skin() {
        let mut sim = rp::PhysicsWorld::new();
        sim.integration_parameters.length_unit = 10.;
        let floor = sim.insert_collider(rp::ColliderBuilder::cuboid(1., 1., 1.), None);
        let mut sleeper = |x| {
            let (id, _) = sim.insert(
                rp::RigidBodyBuilder::dynamic().translation(rp::Vector::X * x),
                rp::ColliderBuilder::ball(1.),
            );
            sim.bodies[id].sleep();
            id
        };
        let near = sleeper(2.05);
        let far = sleeper(5.);
        wake_near(&mut sim, floor);
        assert!(sim.bodies[far].is_sleeping());
        assert!(!sim.bodies[near].is_sleeping());
        assert_eq!(sim.bodies[near].activation().time_since_can_sleep, 0.);
    }

    #[test]
    fn priorities_use_world_distance_across_grids() {
        let mut scene = Scene::new();
        for (x, scale) in [(12., 0.5), (7., 4.)] {
            let id = scene.add_grid(GridTransform::at_scale(DVec3::X * x, scale));
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(IVec3::ZERO, Some(VoxColor(0x8012_3456)));
        }
        let mut wanted = Requests::new();
        request_region(
            &mut wanted,
            &scene,
            Anchor {
                center: DVec3::ZERO,
                radius: 20.,
            },
            false,
        )
        .unwrap();
        let mut distances: Vec<_> = wanted.values().map(|r| r.distance).collect();
        distances.sort_by(f64::total_cmp);
        assert_eq!(distances, [49., 144.]);
    }

    #[test]
    fn obsolete_jobs_count_towards_the_limit_until_drained() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        for i in 0..4 {
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(IVec3::X * 128 * i, Some(VoxColor(0x8012_3456)));
        }
        let mut terrain = Terrain::new(Config {
            max_in_flight: 1,
            ..Config::default()
        })
        .unwrap();
        let anchors = [Anchor {
            center: DVec3::ZERO,
            radius: 500.,
        }];
        let wanted = requests(
            &rp::PhysicsWorld::new(),
            &scene,
            &anchors,
            &crate::joint::Active::new(),
        )
        .unwrap();
        terrain.dispatch(&scene, &wanted).unwrap();
        terrain.dispatch(&scene, &wanted).unwrap();
        assert_eq!(terrain.jobs.len(), 1);
        assert!(terrain.jobs.contains_key(&Key(id, IVec3::ZERO)));
    }
}
