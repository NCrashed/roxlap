//! Strict deposits sample destination centres. Packing instead places every
//! source cell exactly once, growing a connected surface from a stable seed.
use super::{Debris, IVec3, Placement, TerrainVoxel, plan};
use crate::BodyState;
use glam::{DMat3, DVec3};
use roxlap_scene::GridTransform;
use std::collections::HashMap;

const MAX_SAMPLES: u32 = 65_536;

struct Projection {
    origin: DVec3,
    axes: DMat3,
    pivot: DVec3,
}

// All 24 proper signed permutations. The trace of the relative
// rotation is 1 + 2 cos(angle), including rotations around a tilted axis.
fn aligned(axes: DMat3, degrees: f64) -> Option<DMat3> {
    let directions = || plan::neighbors(IVec3::ZERO).map(IVec3::as_dvec3);
    let mut best = None;
    let mut score = f64::NEG_INFINITY;
    for x in directions() {
        for y in directions().filter(|y| x.dot(*y) == 0.) {
            let z = x.cross(y);
            let trace = axes.x_axis.dot(x) + axes.y_axis.dot(y) + axes.z_axis.dot(z);
            if trace > score {
                score = trace;
                best = Some(DMat3::from_cols(x, y, z));
            }
        }
    }
    best.filter(|_| score + 1e-12 >= 1. + 2. * degrees.to_radians().cos())
}

impl Projection {
    fn bounds<T>(
        &mut self,
        fragment: &Debris<'_, T>,
        angle: Option<f64>,
    ) -> Option<(IVec3, IVec3)> {
        let (lo, hi) = fragment
            .volume
            .cells()
            .fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (p, _)| {
                (lo.min(p), hi.max(p))
            });
        let lo = lo.as_dvec3();
        let hi = hi.as_dvec3() + 1.;
        let mid = (lo + hi) * 0.5;
        let mut center = self.origin + self.axes * (mid - self.pivot);
        if let Some(angle) = angle {
            self.axes = aligned(self.axes, angle)?;
            // Snap once, even when the sprite pivot is far outside its cells.
            self.origin = (center - self.axes * mid).round();
            self.pivot = DVec3::ZERO;
            center = self.origin + self.axes * mid;
        }
        let half = self.axes.abs() * ((hi - lo) * 0.5);
        let start = (center - half).floor();
        let end = (center + half).ceil();
        let size = end - start;
        // Leave room for adjacent support cells and signed chunk arithmetic.
        if size.x * size.y * size.z > f64::from(MAX_SAMPLES)
            || (center.abs() + half).max_element() > 2_000_000_000.
        {
            return None;
        }
        Some((start.as_ivec3(), end.as_ivec3()))
    }

    fn source(&self, at: IVec3) -> IVec3 {
        let local = self.axes.transpose() * (at.as_dvec3() + 0.5 - self.origin);
        (self.pivot + local).floor().as_ivec3()
    }
}

pub(super) fn project<T>(
    fragment: &Debris<'_, T>,
    pose: BodyState,
    t: GridTransform,
    mode: Placement,
    angle: Option<f64>,
) -> Option<Vec<TerrainVoxel>> {
    if fragment.shape.scale != t.voxel_world_size {
        return None;
    }
    let mut map = Projection {
        origin: t.world_to_local(pose.position),
        axes: DMat3::from_quat(t.rotation.inverse() * pose.rotation),
        pivot: fragment.shape.pivot,
    };
    let (lo, hi) = map.bounds(fragment, angle)?;
    if mode != Placement::Exact {
        return map.pack(fragment, lo, hi);
    }
    let count = fragment.shape.count() as usize;
    let mut cells = Vec::with_capacity(count);
    for y in lo.y..hi.y {
        for x in lo.x..hi.x {
            for z in lo.z..hi.z {
                let at = IVec3::new(x, y, z);
                let from = map.source(at);
                if let Some(color) = fragment.volume.voxel_color(from) {
                    cells.push(TerrainVoxel {
                        at,
                        color,
                        material: fragment.volume.material(from)?,
                    });
                }
            }
        }
    }
    // A very thin diagonal can disappear or nearly double in volume.
    // Leave those bodies editable at their original orientation.
    (cells.len().abs_diff(count) * 20 <= count).then_some(cells)
}

impl Projection {
    fn pack<T>(&self, fragment: &Debris<'_, T>, lo: IVec3, hi: IVec3) -> Option<Vec<TerrainVoxel>> {
        let volume = &fragment.volume;
        let (first, color) = volume.cells().next()?;
        let mut todo: HashMap<_, _> = volume.cells().skip(1).collect();
        let mut front = Frontier::new(lo, hi);
        let mut queue = Vec::with_capacity(volume.cells().len());
        queue.push((first, color));
        let mut cells = Vec::with_capacity(queue.capacity());
        // Traverse the source by faces too. A disconnected input must not
        // get welded together just because it happened to round that way.
        let mut next = 0;
        while next < queue.len() {
            let (from, color) = queue[next];
            let center = self.origin + self.axes * (from.as_dvec3() + 0.5 - self.pivot);
            let at = front.place(center, next == 0)?;
            cells.push(TerrainVoxel {
                at,
                color,
                material: volume.material(from)?,
            });
            queue.extend(plan::neighbors(from).filter_map(|p| todo.remove(&p).map(|c| (p, c))));
            next += 1;
        }
        todo.is_empty().then_some(cells)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Site {
    Empty,
    Border,
    Taken,
}

struct Frontier {
    start: IVec3,
    size: IVec3,
    sites: Vec<Site>,
}

impl Frontier {
    fn new(lo: IVec3, hi: IVec3) -> Self {
        // bounds() already limits the sampling box. Allow two extra rings
        // for oblique edges and keep all indexing local to this fragment.
        let size = hi - lo + 4;
        Self {
            start: lo - 2,
            size,
            sites: vec![Site::Empty; size.element_product() as usize],
        }
    }

    fn index(&self, at: IVec3) -> usize {
        let p = at - self.start;
        ((p.y * self.size.x + p.x) * self.size.z + p.z) as usize
    }

    fn nearest(&self, center: DVec3, at: IVec3) -> Option<IVec3> {
        let mut best = None;
        // Don't stretch long diagonals indefinitely to manufacture a fit.
        let mut distance = 2.0 * 2.0;
        for offset in 0..125 {
            let p = at + IVec3::new(offset % 5, offset / 5 % 5, offset / 25) - 2;
            if self.sites[self.index(p)] != Site::Border {
                continue;
            }
            let d = (p.as_dvec3() + 0.5 - center).length_squared();
            if d < distance {
                distance = d;
                best = Some(p);
            }
        }
        best
    }

    fn place(&mut self, center: DVec3, first: bool) -> Option<IVec3> {
        let mut at = center.floor().as_ivec3();
        if !first && self.sites[self.index(at)] != Site::Border {
            at = self.nearest(center, at)?;
        }
        let i = self.index(at);
        self.sites[i] = Site::Taken;
        for p in plan::neighbors(at) {
            let local = p - self.start;
            if local.cmpge(IVec3::ZERO).all() && local.cmplt(self.size).all() {
                let i = self.index(p);
                if self.sites[i] == Site::Empty {
                    self.sites[i] = Site::Border;
                }
            }
        }
        Some(at)
    }
}
