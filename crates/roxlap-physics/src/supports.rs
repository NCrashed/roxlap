//! One-way contacts for Verlet particles or joints against moving voxel
//! shapes and aligned terrain grids. All coordinates and radii are world units.
//! Add the moving shapes once per tick, then reuse the scratch lists for
//! each actor and all its constraint iterations.
use crate::{BodyState, VoxelShape};
use glam::DVec3;
use roxlap_scene::Grid;

/// A reusable workspace for actors with N spherical joints.
pub struct MovingSupports<const N: usize> {
    panels: Vec<Panel>,
    candidates: [Vec<Candidate>; N],
}

impl<const N: usize> Default for MovingSupports<N> {
    fn default() -> Self {
        Self {
            panels: Vec::new(),
            candidates: std::array::from_fn(|_| Vec::new()),
        }
    }
}

struct Candidate {
    panel: usize,
    start: DVec3,
    bounds: [DVec3; 2],
}

struct Panel {
    before: BodyState,
    after: BodyState,
    shape: VoxelShape,
    reach: f64,
}

/// The shortlist for a single actor during the current tick.
pub struct JointContacts<'a, const N: usize> {
    radii: [f64; N],
    base: &'a Grid,
    overlay: Option<&'a Grid>,
    panels: &'a [Panel],
    candidates: &'a [Vec<Candidate>; N],
}

fn local(body: BodyState, p: DVec3) -> DVec3 {
    body.rotation.conjugate() * (p - body.position)
}

impl Panel {
    // All five solver passes can reuse the same shortlist. Most boxes in a
    // broken stand are well outside even the entire moving skeleton.
    fn collect<const N: usize>(
        &self,
        panel: usize,
        points: &[DVec3; N],
        pads: &[f64; N],
        lists: &mut [Vec<Candidate>; N],
    ) {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        let sweeps: [_; N] = std::array::from_fn(|i| {
            let start = local(self.before, points[i]);
            let end = local(self.after, points[i]);
            // Allow extra travel for bone and gravity corrections.
            let pad = DVec3::splat(pads[i]);
            let low = start.min(end) - pad;
            let high = start.max(end) + pad;
            min = min.min(low);
            max = max.max(high);
            (start, low, high)
        });
        for [lo, hi] in self.shape.local_boxes_in(min, max) {
            for (list, &(start, low, high)) in lists.iter_mut().zip(&sweeps) {
                if low.cmple(hi).all() && high.cmpge(lo).all() {
                    list.push(Candidate {
                        panel,
                        start,
                        bounds: [lo, hi],
                    });
                }
            }
        }
    }
}

impl<const N: usize> MovingSupports<N> {
    /// Begin a fresh tick without dropping scratch capacity.
    pub fn clear(&mut self) {
        self.panels.clear();
    }

    /// Register the same baked shape at both ends of a physics tick.
    pub fn add(&mut self, shape: &VoxelShape, before: BodyState, after: BodyState) {
        let [lo, hi] = shape.local_bounds();
        let travel = before.position.distance(after.position);
        self.panels.push(Panel {
            shape: shape.clone(),
            before,
            after,
            reach: lo.abs().max(hi.abs()).length() + travel,
        });
    }

    /// Build candidates from pre-integration points. Include free flight and
    /// constraint corrections in `travel`. Supply a base grid and optionally
    /// a second solid layer, both axis-aligned at the origin with unit voxels.
    pub fn contacts<'a>(
        &'a mut self,
        points: &[DVec3; N],
        radii: [f64; N],
        travel: f64,
        base: &'a Grid,
        overlay: Option<&'a Grid>,
    ) -> JointContacts<'a, N> {
        self.candidates.iter_mut().for_each(Vec::clear);
        let pads = radii.map(|r| r + travel);
        if let Some(&root) = points.first() {
            let extent = points
                .iter()
                .zip(pads)
                .map(|(p, pad)| root.distance(*p) + pad)
                .fold(0., f64::max);
            for (i, panel) in self.panels.iter().enumerate() {
                let reach = extent + panel.reach;
                if root.distance_squared(panel.after.position) <= reach * reach {
                    panel.collect(i, points, &pads, &mut self.candidates);
                }
            }
        }
        JointContacts {
            radii,
            base,
            overlay,
            panels: &self.panels,
            candidates: &self.candidates,
        }
    }
}

impl<const N: usize> JointContacts<'_, N> {
    /// Test a point against the stationary layers.
    #[must_use]
    pub fn solid(&self, p: DVec3) -> bool {
        let cell = p.floor().as_ivec3();
        self.base.voxel_solid(cell) || self.overlay.is_some_and(|grid| grid.voxel_solid(cell))
    }

    /// A fallen joint can cross a whole voxel layer in a single tick.
    /// Check the intervening top faces as well as the final cell.
    #[must_use]
    pub fn floor_z(&self, from: DVec3, to: DVec3) -> Option<f64> {
        if to.z - from.z > 1. {
            for z in from.z.ceil() as i32..to.z.floor() as i32 {
                let height = f64::from(z);
                let t = (height - from.z) / (to.z - from.z);
                if self.solid(from.lerp(to, t).with_z(height)) {
                    return Some(height);
                }
            }
        }
        self.solid(to).then(|| to.z.floor())
    }

    /// True if any candidate changed position or orientation.
    #[must_use]
    pub fn moving(&self) -> bool {
        self.candidates.iter().flatten().any(|c| {
            let s = &self.panels[c.panel];
            s.before.position != s.after.position || s.before.rotation != s.after.rotation
        })
    }

    /// Test a point against terrain and this joint's nearby moving solids.
    ///
    /// # Panics
    /// Panics if the joint index is outside the actor.
    #[must_use]
    pub fn supports(&self, joint: usize, p: DVec3) -> bool {
        self.solid(p)
            || self.candidates[joint].iter().any(|c| {
                let q = local(self.panels[c.panel].after, p);
                let [lo, hi] = c.bounds;
                q.cmpge(lo).all() && q.cmple(hi).all()
            })
    }

    /// Correct a Verlet point and its previous position in the support's
    /// moving frame. `slide` is the fraction of tangential velocity to retain.
    ///
    /// # Panics
    /// Panics if the joint index is outside the actor.
    pub fn resolve(&self, joint: usize, p: &mut DVec3, prev: &mut DVec3, slide: f64) {
        let r = self.radii[joint];
        for c in &self.candidates[joint] {
            let s = &self.panels[c.panel];
            let b = local(s.after, *p);
            let [lo, hi] = c.bounds;
            if let Some((normal, depth)) = contact(c.start, b, r, lo, hi) {
                let point = b + normal * (depth - r);
                let surface = s.after.position - s.before.position + s.after.rotation * point
                    - s.before.rotation * point;
                let n = s.after.rotation * normal;
                let v = *p - *prev - surface;
                let normal_speed = v.dot(n);
                // Inelastic normal, friction relative to the moving seat.
                // Position correction must not become launch velocity.
                let slide = (v - normal_speed * n) * slide.clamp(0., 1.);
                *p += depth * n;
                *prev = *p - surface - slide - normal_speed.max(0.) * n;
            }
        }
    }
}

fn contact(a: DVec3, b: DVec3, r: f64, lo: DVec3, hi: DVec3) -> Option<(DVec3, f64)> {
    let pad = DVec3::splat(r);
    if a.min(b).cmpge(hi + pad).any() || a.max(b).cmple(lo - pad).any() {
        return None;
    }
    // A fast joint can cross a thin board completely. Resolve from the
    // entry side even when the centre finished nearer the opposite face.
    if a.distance_squared(b) > r * r
        && let Some(hit) = entry(a, b, r, lo, hi)
    {
        return Some(hit);
    }
    let offset = b - b.clamp(lo, hi);
    let distance = offset.length();
    if distance >= r {
        return None;
    }
    if distance > 1e-8 {
        return Some((offset / distance, r - distance));
    }
    // Initial overlap, e.g. the spectator's legs are in the riser when a
    // section separates. Use the shortest path to an exposed face.
    let depths = (b - lo).min(hi - b);
    let i = depths.min_position();
    let axis = DVec3::AXES[i];
    let n = if b[i] - lo[i] < hi[i] - b[i] {
        -axis
    } else {
        axis
    };
    Some((n, depths[i] + r))
}

fn entry(a: DVec3, b: DVec3, r: f64, lo: DVec3, hi: DVec3) -> Option<(DVec3, f64)> {
    let delta = b - a;
    let mut time = -1.;
    let mut normal = DVec3::ZERO;
    for i in 0..3 {
        if delta[i].abs() < 1e-9 {
            continue;
        }
        let sign = delta[i].signum();
        // Sweep the centre against the solid, then push out by the radius.
        // An expanded box would miss a joint already grazing this face.
        let side = if sign > 0. { lo[i] } else { hi[i] };
        let t = (side - a[i]) / delta[i];
        if t > time {
            time = t;
            normal = -sign * DVec3::AXES[i];
        }
    }
    if !(0. ..=1.).contains(&time) {
        return None;
    }
    let at = a + delta * time;
    let edge = (at - at.clamp(lo, hi)).cross(normal);
    (edge.length_squared() < 1e-8).then_some((normal, (at - b).dot(normal) + r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxelVolume;
    use glam::{DQuat, IVec3};
    use roxlap_scene::GridTransform;
    use roxlap_scene::VoxColor;

    #[test]
    fn fast_crossings_stop_on_the_entry_side_and_misses_stay_free() {
        let lo = DVec3::new(-8., -8., 0.);
        let hi = DVec3::new(8., 8., 1.);
        let hit = |a, b| contact(a, b, 1., lo, hi);
        let up = -DVec3::Z * 2.;
        let down = DVec3::Z * 3.;
        assert_eq!(hit(up, down), Some((-DVec3::Z, 4.)));
        assert_eq!(hit(-DVec3::Z * 0.9, down), Some((-DVec3::Z, 4.)));
        assert_eq!(hit(down, up), Some((DVec3::Z, 4.)));
        assert_eq!(hit(up.with_x(10.), down.with_x(10.)), None);
        assert_eq!(hit(up.with_x(8.9), down.with_x(8.9)), None);
        assert_eq!(hit(up, -DVec3::Z), None);
        let grazing = -DVec3::Z * 0.75;
        assert_eq!(hit(grazing, grazing), Some((-DVec3::Z, 0.25)));
        assert_eq!(hit(up, up), None);
        // Equal depths deterministically choose the high face.
        let center = DVec3::Z * 0.5;
        assert_eq!(hit(center, center), Some((DVec3::Z, 1.5)));
        let lo = DVec3::splat(2.);
        let hi = DVec3::splat(3.);
        let inside = DVec3::new(2.1, 2.5, 2.5);
        assert_eq!(contact(inside, inside, 1., lo, hi).unwrap().0, -DVec3::X);
        let inside = DVec3::Z * 0.125;
        assert_eq!(hit(inside, inside), Some((-DVec3::Z, 1.125)));
        assert_eq!(hit(DVec3::ZERO, DVec3::Z * 0.75), Some((DVec3::Z, 1.25)));
    }

    #[test]
    fn a_tilting_slab_carries_a_joint_but_leaves_the_cutout_open() {
        let mut grid = Grid::new(GridTransform::identity());
        for x in [-8, 8] {
            grid.set_voxel(IVec3::new(x, 0, 0), Some(VoxColor(0x80ca_bb84)));
        }
        let slab = VoxelVolume::from_grid(&grid)
            .bake(DVec3::ZERO, 1.)
            .unwrap()
            .unwrap();
        let base = Grid::new(GridTransform::identity());
        let before = BodyState {
            position: DVec3::new(50., 70., 120.),
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            sleeping: false,
            suspended: false,
        };
        let after = BodyState {
            rotation: DQuat::from_rotation_y(0.075),
            position: before.position + DVec3::Y * 0.25,
            ..before
        };
        let mut pose = [before.position + DVec3::new(0.5, 0.5, -1.); 5];
        pose[4].x += 8.;
        let mut supports = MovingSupports::default();
        supports.add(&slab, before, after);
        let contacts = supports.contacts(&pose, [1.; 5], 4., &base, None);
        assert!(contacts.moving());
        let mut last = pose[4];
        let mut p = last;
        contacts.resolve(4, &mut p, &mut last, 0.68);
        let local_p = local(after, p);
        assert!((local_p.z + 1.).abs() < 1e-6, "{local_p:?}");
        assert!(p.y > last.y && p.z < last.z);
        let mut p = pose[3] + DVec3::Z * 3.;
        let mut last = pose[3];
        let expected = p;
        contacts.resolve(3, &mut p, &mut last, 0.68);
        assert_eq!(p, expected);
        let far = [DVec3::splat(1e4); 5];
        assert!(!supports.contacts(&far, [1.; 5], 4., &base, None).moving());
        supports.clear();
        assert!(!supports.contacts(&pose, [1.; 5], 4., &base, None).moving());
    }

    #[test]
    fn baked_rubble_remains_solid_until_excavated() {
        let base = Grid::new(GridTransform::identity());
        let mut rubble = Grid::new(GridTransform::identity());
        let at = DVec3::new(31.5, 61.5, 42.);
        let mut supports = MovingSupports::default();
        let pose = [at];
        for solid in [true, false] {
            rubble.set_voxel(at.as_ivec3(), solid.then_some(VoxColor(0x80ca_bb84)));
            let c = supports.contacts(&pose, [1.], 1., &base, Some(&rubble));
            assert_eq!(c.supports(0, at), solid);
            let floor = c.floor_z(at - DVec3::Z, at + DVec3::Z * 2.5);
            assert_eq!(floor, solid.then_some(at.z));
            assert!(!c.moving());
        }
    }
}
