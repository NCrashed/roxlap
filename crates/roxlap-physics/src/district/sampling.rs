//! Capture one native chunk at a time. Indexed data is opened by the worker.
//! The barrier before solving keeps an unloaded neighbouring pier from becoming air.
use super::{
    Grid, GridId, IVec3, Masonry, MasonryMaterial, StructureConfig, Tick, io, voxel_split,
};
use crate::{chips::plan::blocks, worker::Task};
use roxlap_core::GridView;
use roxlap_scene::{GridTransform, Solidity, archive::ArchivedChunk, voxel_global};

type Cells = Vec<(IVec3, MasonryMaterial)>;
pub(super) type Versions = Vec<(IVec3, u64)>;

pub(super) fn clip(at: IVec3, bounds: [IVec3; 2]) -> [IVec3; 2] {
    let base = voxel_global(at, glam::UVec3::ZERO);
    let extent = glam::UVec3::new(
        roxlap_scene::CHUNK_SIZE_XY,
        roxlap_scene::CHUNK_SIZE_XY,
        roxlap_scene::CHUNK_SIZE_Z,
    );
    let last = voxel_global(at, extent - glam::UVec3::ONE);
    [bounds[0].max(base), bounds[1].min(last)]
}

struct Sample {
    cells: Cells,
    exits: Vec<IVec3>,
}

impl Sample {
    fn new(cells: Cells, at: IVec3, floor: i32) -> Self {
        // Only a load path can extend the working set. A continuous fixed
        // floor must not pull the entire district into a single calculation.
        let mut exits = std::collections::BTreeSet::new();
        let [lo, hi] = clip(at, [IVec3::MIN, IVec3::MAX]);
        for &(p, _) in &cells {
            if p.z > floor {
                continue;
            }
            for axis in 0..3 {
                let d = IVec3::AXES[axis];
                if p[axis] == lo[axis] && (p.z < floor || axis == 2) {
                    exits.insert((at - d).to_array());
                }
                if p[axis] == hi[axis] && p.z < floor {
                    exits.insert((at + d).to_array());
                }
            }
        }
        Self {
            cells,
            exits: exits.into_iter().map(IVec3::from_array).collect(),
        }
    }
}

#[derive(Default)]
pub(super) struct Scan {
    pub(super) keys: Vec<IVec3>,
    next: usize,
    cells: Cells,
    charged: usize,
    wait: Option<usize>,
    page: Option<Task<Option<Sample>>>,
    solve: Option<Task<Masonry>>,
}

pub(super) fn versions(g: &Grid, [lo, hi]: [IVec3; 2]) -> Versions {
    let a = voxel_split(lo).0;
    let b = voxel_split(hi).0;
    // A cut on one grid increments its global mutation counter. For small
    // buildings only probe their own addresses, even on city-sized grids.
    let extent = (b - a + IVec3::ONE).as_uvec3().to_array().map(u64::from);
    let volume = extent.into_iter().fold(1, u64::saturating_mul);
    if volume <= g.chunk_count() as u64 {
        return local_versions(g, a, b);
    }
    let mut keys: Vec<_> = g
        .chunk_indices()
        .copied()
        .filter(|p| p.cmpge(a).all() && p.cmple(b).all())
        .map(|p| (p, g.chunk_version(p)))
        .collect();
    keys.sort_unstable_by_key(|(p, _)| p.to_array());
    keys
}

fn local_versions(g: &Grid, a: IVec3, b: IVec3) -> Versions {
    let mut out = Vec::new();
    for x in a.x..=b.x {
        for y in a.y..=b.y {
            for z in a.z..=b.z {
                let key = IVec3::new(x, y, z);
                if g.has_chunk(key) {
                    out.push((key, g.chunk_version(key)));
                }
            }
        }
    }
    out
}

struct Page {
    at: IVec3,
    data: Grid,
    disk: Option<ArchivedChunk>,
    policy: Solidity,
    limits: [IVec3; 2],
}

impl Page {
    fn new(g: &Grid, at: IVec3, bounds: [IVec3; 2], policy: Solidity) -> Self {
        let mut data = Grid::new(GridTransform::identity());
        if let Some(chunk) = g.chunks.get(&at) {
            data.chunks.insert(at, chunk.packed_base());
        }
        Self {
            at,
            data,
            disk: g.archived_chunk(at).cloned(),
            policy,
            limits: clip(at, bounds),
        }
    }

    fn capacity(&self) -> usize {
        (self.limits[1] - self.limits[0] + IVec3::ONE).element_product() as usize
    }

    fn sample(
        mut self,
        id: GridId,
        paint: &crate::TerrainMaterials,
        config: &StructureConfig,
        limit: usize,
    ) -> io::Result<Option<Sample>> {
        if let Some(disk) = self.disk {
            self.data.chunks.insert(self.at, disk.load()?.packed_base());
        }
        let mut cells = Vec::new();
        let base = voxel_global(self.at, glam::UVec3::ZERO);
        let Some(vxl) = self.data.chunks.get(&self.at) else {
            return Ok(Some(Sample::new(cells, self.at, config.foundation_z)));
        };
        let view = GridView::from_single_vxl(vxl);
        let [lo, hi] = self.limits;
        let mut full = false;
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                view.for_each_run((x - base.x) as u32, (y - base.y) as u32, |a, b| {
                    for z in a.max(lo.z - base.z)..b.min(hi.z - base.z + 1) {
                        let p = IVec3::new(x, y, z + base.z);
                        if !blocks(&self.data, p, self.policy) {
                            continue;
                        }
                        if cells.len() == limit {
                            full = true;
                            break;
                        }
                        cells.push((p, config.material(paint.at(id, p))));
                    }
                });
                if full {
                    return Ok(None);
                }
            }
        }
        Ok(Some(Sample::new(cells, self.at, config.foundation_z)))
    }
}

impl Scan {
    pub(super) fn charge(&self) -> usize {
        self.charged
    }
    pub(super) fn active(&self) -> bool {
        !self.keys.is_empty()
    }
    pub(super) fn blocked(&self) -> bool {
        self.wait.is_some()
    }

    fn read(
        &mut self,
        cx: &mut Tick,
        id: GridId,
        at: IVec3,
        bounds: [IVec3; 2],
        config: &StructureConfig,
        available: usize,
    ) {
        let page = Page::new(
            cx.scene.grid(id).unwrap(),
            at,
            bounds,
            cx.world.terrain.policy,
        );
        self.charged = available
            .max(self.cells.len())
            .min(self.cells.len() + page.capacity());
        let limit = self.charged - self.cells.len();
        let paint = cx.paint.subset(id, std::iter::once(at));
        let config = config.clone();
        self.page = Some(Task::new(move || page.sample(id, &paint, &config, limit)));
    }

    fn receive(&mut self, world: &mut crate::PhysicsWorld, catalog: &Versions) -> io::Result<()> {
        let Some(result) = self.page.as_mut().unwrap().poll(&mut world.demolition)? else {
            return Ok(());
        };
        self.page = None;
        if let Some(mut page) = result {
            self.cells.append(&mut page.cells);
            for at in page.exits {
                if catalog.iter().any(|&(p, _)| p == at) && !self.keys.contains(&at) {
                    self.keys.push(at);
                }
            }
            self.next += 1;
        } else {
            // Release partial reservations so two large structures cannot
            // permanently hold one another's last page.
            self.wait = Some(self.charged);
            self.next = 0;
            self.cells = Vec::new();
        }
        self.charged = self.cells.len();
        Ok(())
    }

    pub(super) fn poll(
        &mut self,
        cx: &mut Tick,
        source: (&Versions, GridId, [IVec3; 2], &StructureConfig),
        available: usize,
    ) -> io::Result<Option<Masonry>> {
        if self.wait.is_some_and(|n| available <= n) {
            return Ok(None);
        }
        self.wait = None;
        let (catalog, id, bounds, config) = source;
        if let Some(&at) = self.keys.get(self.next) {
            if self.page.is_none() {
                self.read(cx, id, at, bounds, config, available);
            }
            self.receive(cx.world, catalog)?;
            return Ok(None);
        }
        let task = self.solve.get_or_insert_with(|| {
            let input = std::mem::take(&mut self.cells);
            let floor = config.foundation_z;
            let arch = config.arch;
            Task::new(move || {
                let fixed = |p: IVec3| p.z >= floor;
                match arch {
                    Some(a) => Masonry::solve_with_arch(input, fixed, a),
                    None => Masonry::solve(input, fixed),
                }
            })
        });
        task.poll(&mut cx.world.demolition)
    }
}
