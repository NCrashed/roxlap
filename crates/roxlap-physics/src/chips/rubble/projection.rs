//! Inverse rasterization samples the centre of each destination cell once.
//! Forward splatting leaves cracks and double-writes on oblique surfaces.
use super::{Debris, IVec3, TerrainVoxel};
use crate::BodyState;
use glam::{DMat3, DVec3};
use roxlap_scene::GridTransform;

const MAX_SAMPLES: u32 = 65_536;

struct Projection {
    origin: DVec3,
    axes: DMat3,
    pivot: DVec3,
}

impl Projection {
    fn bounds<T>(&self, fragment: &Debris<'_, T>) -> Option<(IVec3, IVec3)> {
        let (lo, hi) = fragment
            .volume
            .cells()
            .fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (p, _)| {
                (lo.min(p), hi.max(p))
            });
        let lo = lo.as_dvec3();
        let hi = hi.as_dvec3() + 1.;
        let center = self.origin + self.axes * ((lo + hi) * 0.5 - self.pivot);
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
) -> Option<Vec<TerrainVoxel>> {
    if fragment.shape.scale != t.voxel_world_size {
        return None;
    }
    let map = Projection {
        origin: t.world_to_local(pose.position),
        axes: DMat3::from_quat(t.rotation.inverse() * pose.rotation),
        pivot: fragment.shape.pivot,
    };
    let (lo, hi) = map.bounds(fragment)?;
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
