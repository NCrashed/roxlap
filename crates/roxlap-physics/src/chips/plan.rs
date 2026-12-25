//! Speculative cut in grid coordinates. No writes or synchronous page faults.
use super::{
    ChipLimits, ChipMaterial, FractureAction, Pending, TerrainCut, TerrainMaterials, TerrainPiece,
    TerrainVoxel,
};
use crate::damage::face_offset;
use glam::IVec3;
use roxlap_scene::{CHUNK_SIZE_Z, Grid, Solidity, VoxColor, archive::ArchivedChunk, voxel_split};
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
    pending: &'a mut Pending,
    grid: &'a Grid,
    materials: &'a TerrainMaterials,
    solidity: Solidity,
}

impl Probe<'_> {
    fn solid(&mut self, p: IVec3) -> Read<bool> {
        let (chunk, local) = voxel_split(p);
        let grid = self.grid;
        let (_, disk) = self.pending.reads.entry(chunk).or_insert_with(|| {
            (
                grid.chunk_version(chunk),
                grid.archived_chunk(chunk).cloned(),
            )
        });
        if let Some(page) = disk
            && !page.is_loaded()
        {
            return Err(page.clone());
        }
        if local.z == CHUNK_SIZE_Z - 1 && !self.solidity.bedrock_blocks {
            return Ok(false);
        }
        if !grid.voxel_solid(p) {
            return Ok(false);
        }
        Ok(!self
            .solidity
            .passable
            .is_some_and(|pass| grid.voxel_color(p).is_some_and(pass)))
    }

    fn voxel(&self, at: IVec3) -> TerrainVoxel {
        let hit = self.pending.hit;
        let material = self.materials.at(hit.grid, at);
        let color = self.grid.voxel_color(at).unwrap_or_else(|| {
            let face = self
                .grid
                .voxel_color(hit.cell)
                .unwrap_or(VoxColor::BEDROCK_FALLBACK);
            self.materials.interior(material, face)
        });
        TerrainVoxel {
            at,
            color,
            material,
        }
    }

    fn mask(&mut self, rule: ChipMaterial<'_>, limit: usize) -> Read<Vec<(IVec3, FractureAction)>> {
        let hit = self.pending.hit;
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

    fn collapse(
        &mut self,
        cut: &mut TerrainCut,
        removed: &[(IVec3, FractureAction)],
        limits: ChipLimits,
    ) -> Read<()> {
        if limits.search == 0 {
            return Ok(());
        }
        let removed = removed.iter().map(|(p, _)| *p).collect();
        let mut search = Search {
            rim: self.boundary(&removed)?,
            removed,
            visited: HashSet::new(),
            budget: limits.search,
            max: limits.loose,
        };
        while let Some(seed) = search.next_seed() {
            if let Some(cells) = search.island(self, seed)? {
                cut.pieces.push(TerrainPiece { cells, loose: true });
            }
        }
        Ok(())
    }
}

struct Search {
    rim: BTreeSet<[i32; 3]>,
    removed: HashSet<IVec3>,
    visited: HashSet<IVec3>,
    budget: usize,
    max: usize,
}

impl Search {
    fn next_seed(&mut self) -> Option<IVec3> {
        if self.budget == 0 {
            return None;
        }
        self.rim.pop_first().map(IVec3::from_array)
    }

    fn intact(&self) -> bool {
        self.visited.is_empty() && self.rim.is_empty()
    }

    fn blocked(&self, next: IVec3, len: usize) -> bool {
        self.visited.contains(&next) || len == self.max || self.budget == 0
    }

    fn island(&mut self, probe: &mut Probe<'_>, seed: IVec3) -> Read<Option<Vec<TerrainVoxel>>> {
        let mut queue = vec![seed];
        let mut cursor = 0;
        let mut local = HashSet::from([seed]);
        self.budget -= 1;
        while cursor < queue.len() {
            if self.intact() {
                return Ok(None);
            }
            let p = queue[cursor];
            cursor += 1;
            for q in neighbors(p) {
                if self.removed.contains(&q) || !local.insert(q) || !probe.solid(q)? {
                    continue;
                }
                if self.blocked(q, queue.len()) {
                    self.visited.extend(queue);
                    return Ok(None);
                }
                self.rim.remove(&q.to_array());
                self.budget -= 1;
                queue.push(q);
            }
        }
        self.visited.extend(queue.iter().copied());
        Ok(Some(queue.into_iter().map(|p| probe.voxel(p)).collect()))
    }
}

fn partition(probe: &Probe<'_>, removed: &[(IVec3, FractureAction)]) -> TerrainCut {
    let mut dust = Vec::new();
    let mut labels = HashMap::new();
    for &(p, action) in removed {
        if let FractureAction::Detach(label) = action {
            labels.insert(p, label);
        } else {
            dust.push(probe.voxel(p));
        }
    }
    let mut pieces = Vec::new();
    for &(seed, _) in removed {
        let Some(label) = labels.remove(&seed) else {
            continue;
        };
        let mut cells = vec![probe.voxel(seed)];
        let mut cursor = 0;
        while cursor < cells.len() {
            for p in neighbors(cells[cursor].at) {
                if labels.get(&p) == Some(&label) {
                    labels.remove(&p);
                    cells.push(probe.voxel(p));
                }
            }
            cursor += 1;
        }
        pieces.push(TerrainPiece {
            cells,
            loose: false,
        });
    }
    TerrainCut {
        hit: probe.pending.hit,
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
) -> Read<Option<TerrainCut>> {
    let limit = rule.allowance(&pending.hit, limits.cells);
    if limit == 0 {
        return Ok(None);
    }
    let mut probe = Probe {
        pending,
        grid,
        materials,
        solidity,
    };
    let removed = probe.mask(rule, limit)?;
    if removed.is_empty() {
        return Ok(None);
    }
    let mut cut = partition(&probe, &removed);
    if limits.loose > 0 {
        probe.collapse(&mut cut, &removed, limits)?;
    }
    Ok(Some(cut))
}
