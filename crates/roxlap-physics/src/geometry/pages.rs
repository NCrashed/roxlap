//! Bake only changed 16³ pages. A page may contain several separate solids.
//! Join those solids across matching face bits before assigning rigid bodies.
use super::{Block, Solid, VoxelShape, fracture::components};
use glam::{DVec3, IVec3};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

type Key = [i32; 3];
const SIDE: i32 = 16;
type Face = [u16; 256];
const AIR: u16 = u16::MAX;

#[derive(Clone, Default, Debug)]
pub(super) struct Pages(BTreeMap<Key, Page>);

#[derive(Default, Debug)]
struct Page {
    // One 16-bit vertical occupancy mask per nonempty column.
    columns: BTreeMap<u8, u16>,
    cache: Mutex<Option<Cooked>>,
}

#[derive(Clone, Debug)]
struct Cooked {
    pivot: DVec3,
    scale: f64,
    data: Arc<PageData>,
}

#[derive(Debug)]
struct PageData {
    solids: Vec<Arc<Solid>>,
    faces: [[Vec<Strip>; 2]; 3],
}

// An inclusive range in row-major face coordinates. A solid wall needs
// one strip. Even a checkerboard needs at most 256 comparisons per seam.
#[derive(Debug)]
struct Strip {
    start: u8,
    end: u8,
    owner: u16,
}

fn strips(face: &Face) -> Vec<Strip> {
    let mut out = Vec::new();
    let mut start = 0;
    for run in face.chunk_by(|a, b| a == b) {
        let end = start + run.len();
        if run[0] != AIR {
            out.push(Strip {
                start: start as u8,
                end: (end - 1) as u8,
                owner: run[0],
            });
        }
        start = end;
    }
    out
}

impl Clone for Page {
    fn clone(&self) -> Self {
        Self {
            columns: self.columns.clone(),
            cache: Mutex::new(self.cache.lock().unwrap().clone()),
        }
    }
}

impl Page {
    fn set(&mut self, local: IVec3, add: bool) {
        let column = (local.y * SIDE + local.x) as u8;
        let mask = 1u16 << local.z;
        let bits = self.columns.entry(column).or_default();
        if add {
            *bits |= mask;
        } else {
            *bits &= !mask;
            if *bits == 0 {
                self.columns.remove(&column);
            }
        }
        *self.cache.get_mut().unwrap() = None;
    }

    fn runs(&self, origin: IVec3) -> Vec<Block> {
        let mut blocks = Vec::with_capacity(self.columns.len());
        for (&column, &bits) in &self.columns {
            let i = i32::from(column);
            let mut left = u32::from(bits);
            while left != 0 {
                let z = left.trailing_zeros();
                let len = (left >> z).trailing_ones();
                let lo = origin + IVec3::new(i % SIDE, i / SIDE, z as i32);
                blocks.push(Block {
                    lo,
                    hi: lo + IVec3::new(1, 1, len as i32),
                });
                left &= u32::MAX << (z + len);
            }
        }
        blocks
    }

    fn bake(&self, key: Key, pivot: DVec3, scale: f64) -> Arc<PageData> {
        let mut slot = self.cache.lock().unwrap();
        if let Some(old) = &*slot
            && old.pivot == pivot
            && old.scale == scale
        {
            return old.data.clone();
        }
        let origin = IVec3::from_array(key) * SIDE;
        let solids = components(&self.runs(origin))
            .into_iter()
            .map(|runs| Solid::new(runs, pivot, scale))
            .collect();
        let data = Arc::new(PageData::new(origin, solids));
        *slot = Some(Cooked {
            pivot,
            scale,
            data: data.clone(),
        });
        data
    }
}

impl PageData {
    fn new(origin: IVec3, solids: Vec<Arc<Solid>>) -> Self {
        let mut labels = [[[AIR; 256]; 2]; 3];
        for (index, solid) in solids.iter().enumerate() {
            for p in solid.runs.iter().flat_map(|b| b.cells()) {
                mark(
                    &mut labels,
                    (p - origin).as_uvec3().to_array(),
                    index as u16,
                );
            }
        }
        Self {
            solids,
            faces: labels.each_ref().map(|pair| pair.each_ref().map(strips)),
        }
    }
}

fn mark(labels: &mut [[Face; 2]; 3], local: [u32; 3], index: u16) {
    for axis in 0..3 {
        let side = match local[axis] {
            0 => 0,
            15 => 1,
            _ => continue,
        };
        let row = local[(axis + 1) % 3];
        let column = local[(axis + 2) % 3];
        labels[axis][side][(row * 16 + column) as usize] = index;
    }
}

struct Node {
    base: usize,
    data: Arc<PageData>,
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while i != parent[i] {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn join(a: &Node, b: &Node, axis: usize, parent: &mut [usize]) {
    let mut left = a.data.faces[axis][1].as_slice();
    let mut right = b.data.faces[axis][0].as_slice();
    while let ([x, xs @ ..], [y, ys @ ..]) = (left, right) {
        if x.start <= y.end && y.start <= x.end {
            let u = root(parent, a.base + usize::from(x.owner));
            let v = root(parent, b.base + usize::from(y.owner));
            parent[v] = u;
        }
        if x.end <= y.end {
            left = xs;
        }
        if y.end <= x.end {
            right = ys;
        }
    }
}

fn connect(nodes: &BTreeMap<Key, Node>, parent: &mut [usize]) {
    for (&key, node) in nodes {
        for axis in 0..3 {
            let mut next = key;
            next[axis] += 1;
            if let Some(other) = nodes.get(&next) {
                join(node, other, axis, parent);
            }
        }
    }
}

impl Pages {
    pub(super) fn set(&mut self, p: IVec3, add: bool) {
        let key = p.div_euclid(IVec3::splat(SIDE)).to_array();
        let page = self.0.entry(key).or_default();
        page.set(p.rem_euclid(IVec3::splat(SIDE)), add);
        if page.columns.is_empty() {
            self.0.remove(&key);
        }
    }

    pub(super) fn rigid(&self, pivot: DVec3, scale: f64) -> Option<VoxelShape> {
        let mut parts = Vec::new();
        for (&key, page) in &self.0 {
            parts.extend_from_slice(&page.bake(key, pivot, scale).solids);
        }
        (!parts.is_empty()).then(|| VoxelShape::assembled(parts, pivot, scale))
    }

    pub(super) fn inherit(&mut self, source: &Self) {
        for (key, page) in &mut self.0 {
            if let Some(old) = source.0.get(key)
                && old.columns == page.columns
            {
                page.cache
                    .get_mut()
                    .unwrap()
                    .clone_from(&old.cache.lock().unwrap());
            }
        }
    }

    pub(super) fn shapes(&self, pivot: DVec3, scale: f64) -> Vec<VoxelShape> {
        let mut nodes = BTreeMap::new();
        let mut count = 0;
        for (&key, page) in &self.0 {
            let data = page.bake(key, pivot, scale);
            let base = count;
            count += data.solids.len();
            nodes.insert(key, Node { base, data });
        }
        let mut parent: Vec<_> = (0..count).collect();
        connect(&nodes, &mut parent);
        let mut groups = BTreeMap::<usize, Vec<_>>::new();
        for node in nodes.values() {
            for (i, solid) in node.data.solids.iter().enumerate() {
                groups
                    .entry(root(&mut parent, node.base + i))
                    .or_default()
                    .push(solid.clone());
            }
        }
        groups
            .into_values()
            .map(|parts| VoxelShape::assembled(parts, pivot, scale))
            .collect()
    }
}
