//! Face connectivity shared by speculative cut plans and the synchronous brush.
mod brush;
mod demolition;
use super::{
    ChipLimits, ChipMaterial, FractureAction, Pending, Reads, TerrainFragments, TerrainMaterials,
    TerrainPiece, TerrainVoxel,
};
use crate::{TerrainImpact, damage::face_offset};
pub use brush::TerrainBrush;
pub use demolition::{AsyncDemolition, TerrainDemolition};
use glam::IVec3;
use roxlap_scene::{
    CHUNK_SIZE_Z, Grid, GridId, Solidity, VoxColor, archive::ArchivedChunk, voxel_split,
};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

const FACES: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];
pub(super) fn neighbors(p: IVec3) -> impl Iterator<Item = IVec3> {
    FACES.into_iter().filter_map(move |d| p.checked_add(d))
}
type Read<T> = Result<T, ArchivedChunk>;

struct Probe<'a> {
    reads: &'a mut Reads,
    id: GridId,
    face: Option<IVec3>,
    grid: &'a Grid,
    materials: &'a TerrainMaterials,
    solidity: Solidity,
    support: fn(IVec3) -> bool,
}

/// Match collision baking, including the implicit floor and passable surfaces.
/// Callers are responsible for making archived cells resident first.
pub(crate) fn blocks(grid: &Grid, p: IVec3, solidity: Solidity) -> bool {
    if !solidity.bedrock_blocks && voxel_split(p).1.z == CHUNK_SIZE_Z - 1 {
        return false;
    }
    grid.voxel_solid(p)
        && !solidity
            .passable
            .is_some_and(|pass| grid.voxel_color(p).is_some_and(pass))
}

impl Probe<'_> {
    fn solid(&mut self, p: IVec3) -> Read<bool> {
        let (chunk, _) = voxel_split(p);
        let grid = self.grid;
        if let Some(page) = self.reads.observe(grid, chunk)
            && !page.is_loaded()
        {
            return Err(page.clone());
        }
        Ok(blocks(grid, p, self.solidity))
    }

    fn voxel(&self, at: IVec3) -> TerrainVoxel {
        self.materials
            .resolve(self.id, at, self.grid.voxel_color(at), || {
                self.face
                    .and_then(|p| self.grid.voxel_color(p))
                    .unwrap_or(VoxColor::BEDROCK_FALLBACK)
            })
    }

    fn mask(
        &mut self,
        hit: TerrainImpact,
        rule: ChipMaterial<'_>,
        limit: usize,
    ) -> Read<Vec<(IVec3, FractureAction)>> {
        let id = self.materials.at(hit.grid, hit.cell);
        let mut queue = VecDeque::from([hit.cell]);
        let mut seen = HashSet::from([hit.cell]);
        let mut cells = Vec::new();
        while let Some(p) = queue.pop_front() {
            let d = face_offset(hit.normal, p - hit.cell);
            if d.abs().max_element() > i32::from(rule.radius)
                || self.materials.at(hit.grid, p) != id
            {
                continue;
            }
            let action = (rule.pattern)(&hit, d);
            if action == FractureAction::Keep || !self.solid(p)? {
                continue;
            }
            cells.push((p, action));
            if cells.len() >= limit {
                break;
            }
            queue.extend(neighbors(p).filter(|q| seen.insert(*q)));
        }
        Ok(cells)
    }

    // The mask is connected. If all of its surviving face neighbours
    // can still reach each other, no path through the cut was essential.
    fn boundary(&mut self, removed: &HashSet<IVec3>) -> Read<BTreeSet<[i32; 3]>> {
        let mut rim = BTreeSet::new();
        for p in removed.iter().flat_map(|&p| neighbors(p)) {
            if !removed.contains(&p) && self.solid(p)? {
                rim.insert(p.to_array());
            }
        }
        Ok(rim)
    }

    fn plan(&mut self, removed: &[(IVec3, FractureAction)], limits: ChipLimits) -> Read<Plan> {
        let cells = removed.iter().map(|(p, _)| *p).collect();
        let rim = if limits.loose == 0 || limits.search == 0 {
            BTreeSet::new()
        } else {
            self.boundary(&cells)?
        };
        Ok(Plan {
            fragments: partition(removed, |p| self.voxel(p)),
            links: HashMap::new(),
            rim,
            removed: cells,
            visited: HashSet::new(),
            budget: limits.search,
            max: limits.loose,
            flood: Flood::default(),
        })
    }
}

// One component can span several ticks. The frontier and full read set
// survive both a slice boundary and a cold page in the middle of a face.
#[derive(Default)]
struct Flood {
    queue: Vec<IVec3>,
    cursor: usize,
    seen: HashSet<IVec3>,
}

enum Expansion {
    Growing,
    Fixed,
    Loose,
}

impl Flood {
    fn start(&mut self, seed: IVec3) {
        self.seen.insert(seed);
        self.queue.push(seed);
    }

    fn reset(&mut self) {
        self.queue.clear();
        self.cursor = 0;
        self.seen.clear();
    }

    // Only mark a neighbour after a successful read. A staged cut can
    // suspend mid-face and resume the same cell after a page arrives.
    fn expand<E>(
        &mut self,
        support: impl Fn(IVec3) -> bool,
        mut solid: impl FnMut(IVec3) -> Result<bool, E>,
        mut admit: impl FnMut(IVec3, usize) -> bool,
    ) -> Result<Expansion, E> {
        let p = self.queue[self.cursor];
        if support(p) {
            return Ok(Expansion::Fixed);
        }
        for q in neighbors(p) {
            if self.seen.contains(&q) {
                continue;
            }
            let occupied = solid(q)?;
            self.seen.insert(q);
            if occupied {
                if !admit(q, self.queue.len()) {
                    return Ok(Expansion::Fixed);
                }
                self.queue.push(q);
            }
        }
        self.cursor += 1;
        Ok(if self.cursor == self.queue.len() {
            Expansion::Loose
        } else {
            Expansion::Growing
        })
    }
}

struct Plan {
    fragments: TerrainFragments,
    links: HashMap<IVec3, Vec<IVec3>>,
    rim: BTreeSet<[i32; 3]>,
    removed: HashSet<IVec3>,
    visited: HashSet<IVec3>,
    budget: usize,
    max: usize,
    flood: Flood,
}

impl Plan {
    fn seed(&mut self) -> bool {
        if self.budget == 0 {
            return false;
        }
        let Some(at) = self.rim.pop_first() else {
            return false;
        };
        let p = IVec3::from_array(at);
        self.flood.start(p);
        self.budget -= 1;
        true
    }

    // A contact mask is connected. For a batch, a cut must actually
    // separate two sides of the same original solid before either falls.
    fn severed(&self) -> bool {
        self.links.is_empty()
            || self.flood.queue.iter().any(|p| {
                self.links
                    .get(p)
                    .is_some_and(|others| others.iter().any(|q| !self.flood.seen.contains(q)))
            })
    }

    fn finish(&mut self, probe: &Probe<'_>, loose: bool) {
        let loose = loose && self.severed();
        let queue = &mut self.flood.queue;
        if loose {
            let cells = queue.iter().map(|&p| probe.voxel(p)).collect();
            self.fragments
                .pieces
                .push(TerrainPiece { cells, loose: true });
        }
        self.visited.extend(queue.iter().copied());
        self.flood.reset();
    }

    fn expand(&mut self, probe: &mut Probe<'_>) -> Read<()> {
        let state = self.flood.expand(
            probe.support,
            |q| {
                if self.removed.contains(&q) {
                    Ok(false)
                } else {
                    probe.solid(q)
                }
            },
            |q, count| {
                if self.visited.contains(&q) || count == self.max || self.budget == 0 {
                    return false;
                }
                self.rim.remove(&q.to_array());
                self.budget -= 1;
                true
            },
        )?;
        match state {
            Expansion::Growing => {}
            Expansion::Fixed => self.finish(probe, false),
            Expansion::Loose => self.finish(probe, true),
        }
        Ok(())
    }

    fn advance(&mut self, probe: &mut Probe<'_>, visits: usize) -> Read<bool> {
        for _ in 0..visits {
            if self.flood.queue.is_empty() && !self.seed() {
                return Ok(true);
            }
            // All surviving faces still connect without crossing the cut.
            if self.visited.is_empty() && self.rim.is_empty() {
                return Ok(true);
            }
            self.expand(probe)?;
        }
        Ok(self.flood.queue.is_empty() && (self.rim.is_empty() || self.budget == 0))
    }
}

pub(super) fn partition(
    removed: &[(IVec3, FractureAction)],
    voxel: impl Fn(IVec3) -> TerrainVoxel,
) -> TerrainFragments {
    let mut dust = Vec::new();
    let mut labels = HashMap::new();
    for &(p, action) in removed {
        if let FractureAction::Detach(label) = action {
            labels.insert(p, label);
        } else {
            dust.push(voxel(p));
        }
    }
    let mut pieces = Vec::new();
    for &(seed, _) in removed {
        let Some(label) = labels.remove(&seed) else {
            continue;
        };
        let mut cells = vec![voxel(seed)];
        let mut cursor = 0;
        while cursor < cells.len() {
            for p in neighbors(cells[cursor].at) {
                if labels.get(&p) == Some(&label) {
                    labels.remove(&p);
                    cells.push(voxel(p));
                }
            }
            cursor += 1;
        }
        pieces.push(TerrainPiece {
            cells,
            loose: false,
        });
    }
    TerrainFragments {
        dust,
        pieces,
        rebuilt_pages: 0,
    }
}

pub(super) fn cut(
    pending: &mut Pending,
    grid: &Grid,
    materials: &TerrainMaterials,
    solidity: Solidity,
    limits: ChipLimits,
    rule: ChipMaterial<'_>,
) -> Read<Option<TerrainFragments>> {
    let limit = rule.allowance(&pending.hit, limits.cells);
    if limit == 0 {
        return Ok(None);
    }
    let mut probe = Probe {
        id: pending.hit.grid,
        face: Some(pending.hit.cell),
        reads: &mut pending.reads,
        grid,
        materials,
        solidity,
        support: |_| false,
    };
    let removed = probe.mask(pending.hit, rule, limit)?;
    if removed.is_empty() {
        return Ok(None);
    }
    let mut plan = probe.plan(&removed, limits)?;
    plan.advance(&mut probe, usize::MAX)?;
    Ok(Some(plan.fragments))
}
