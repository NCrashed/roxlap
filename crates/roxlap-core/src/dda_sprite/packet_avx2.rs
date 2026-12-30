//! AVX2 version of [`super::ray::first_solid`]: casts the rays of 8 neighbouring
//! pixels at once.
//!
//! Every `__m256` holds one value per ray. Masks are all-ones for "yes"
//! and zero for "no". The float operations match the scalar code in kind
//! and order, so the results are bit-identical.

use std::arch::x86_64::*;

use glam::{Mat3, Vec3};

use super::SpriteDense;
use super::ray::LANES;
use crate::camera_math::CameraState;
use crate::grid_walk::{GridWalk, PARALLEL};
use crate::opticast::OpticastSettings;

/// One sprite draw's rays, 8 pixels at a time.
pub(super) struct Packets<'a> {
    dense: &'a SpriteDense,
    cam: &'a CameraState,
    settings: &'a OpticastSettings,
    minv: Mat3,
    origin: [f32; 3],
}

impl<'a> Packets<'a> {
    /// `origin` is the camera in sprite space. `None` means the caller has to
    /// cast one ray at a time: no AVX2, or a pose or grid the packet code
    /// can't handle.
    pub(super) fn new(
        dense: &'a SpriteDense,
        cam: &'a CameraState,
        settings: &'a OpticastSettings,
        minv: Mat3,
        origin: Vec3,
    ) -> Option<Self> {
        // Float to int conversion differs from Rust's `as` for huge values
        // and NaN, so leave those poses to the scalar code.
        let ordinary = |v: Vec3| v.abs().cmplt(Vec3::splat(1e6)).all();
        // `Rays::on_solid` loads 4 bytes at an `i32` index without a bounds
        // check, so every voxel in `dims` must have an entry in `occ`.
        let cells = dense
            .dims
            .iter()
            .try_fold(1i32, |n, &d| n.checked_mul(d).filter(|&n| n > 0));
        let indexable = cells.is_some_and(|n| n >= 4 && n as usize == dense.occ.len());
        let supported = is_x86_feature_detected!("avx2")
            && indexable
            && ordinary(origin)
            && ordinary(minv.x_axis)
            && ordinary(minv.y_axis)
            && ordinary(minv.z_axis)
            && ordinary(cam.right.into())
            && ordinary(cam.down.into())
            && ordinary(cam.forward.into())
            && ordinary(Vec3::new(settings.hx, settings.hy, settings.hz));
        supported.then(|| Self {
            dense,
            cam,
            settings,
            minv,
            origin: origin.to_array(),
        })
    }

    /// Cast pixels `px..px + 8` of row `py`. `None` if they all miss.
    pub(super) fn cast8(&self, px: u32, py: u32) -> Option<Hits> {
        // SAFETY: `new` checked for AVX2.
        unsafe { cast8(self, px, py) }
    }
}

#[target_feature(enable = "avx2")]
fn cast8(packets: &Packets, px: u32, py: u32) -> Option<Hits> {
    let &Packets {
        dense,
        cam,
        settings,
        minv,
        origin,
    } = packets;
    let dir = local_dirs(cam, settings, minv, px, py);
    let (t_enter, t_exit, mut active) = clip_to_box(origin, dir, dense.dims);
    if none(active) {
        return None;
    }

    let mut rays = Rays::start(dense, origin, dir, t_enter, t_exit);
    let mut hit = _mm256_setzero_ps();
    for _ in 0..dense.max_steps() {
        active = _mm256_and_ps(active, rays.inside(dense.dims));
        if none(active) {
            break;
        }
        let solid = rays.on_solid(dense, active);
        hit = _mm256_or_ps(hit, solid);
        active = _mm256_andnot_ps(solid, active);
        if none(active) {
            break;
        }
        rays.advance(active);
    }
    (!none(hit)).then(|| rays.hits(hit))
}

/// Ray directions in sprite space: same as `minv * pixel_ray`.
#[target_feature(enable = "avx2")]
fn local_dirs(
    cam: &CameraState,
    settings: &OpticastSettings,
    minv: Mat3,
    px: u32,
    py: u32,
) -> [__m256; 3] {
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let px = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_set1_epi32(px as i32), lanes));
    let sx = _mm256_sub_ps(px, _mm256_set1_ps(settings.hx));
    let sy = py as f32 - settings.hy;

    let mut world = [_mm256_setzero_ps(); 3];
    for a in 0..3 {
        let right = _mm256_mul_ps(sx, _mm256_set1_ps(cam.right[a]));
        let down = _mm256_set1_ps(sy * cam.down[a]);
        let forward = _mm256_set1_ps(settings.hz * cam.forward[a]);
        world[a] = _mm256_add_ps(_mm256_add_ps(right, down), forward);
    }

    let mut local = world;
    for (a, local) in local.iter_mut().enumerate() {
        let row = minv.row(a);
        let x = _mm256_mul_ps(_mm256_set1_ps(row.x), world[0]);
        let y = _mm256_mul_ps(_mm256_set1_ps(row.y), world[1]);
        let z = _mm256_mul_ps(_mm256_set1_ps(row.z), world[2]);
        *local = _mm256_add_ps(_mm256_add_ps(x, y), z);
    }
    local
}

/// Same as `intersect_aabb` with the sprite's box: `(t_enter, t_exit, touches)`.
#[target_feature(enable = "avx2")]
fn clip_to_box(origin: [f32; 3], dir: [__m256; 3], dims: [i32; 3]) -> (__m256, __m256, __m256) {
    let mut t_enter = _mm256_setzero_ps();
    let mut t_exit = _mm256_set1_ps(f32::INFINITY);
    let mut misses = _mm256_setzero_ps();
    for a in 0..3 {
        let size = dims[a] as f32;
        let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), dir[a]);
        let parallel = _mm256_cmp_ps::<_CMP_LT_OQ>(abs, _mm256_set1_ps(PARALLEL));
        // A parallel ray that starts outside never gets in.
        if origin[a] < 0.0 || origin[a] >= size {
            misses = _mm256_or_ps(misses, parallel);
        }
        let inv = _mm256_div_ps(_mm256_set1_ps(1.0), dir[a]);
        let ta = _mm256_mul_ps(_mm256_set1_ps(0.0 - origin[a]), inv);
        let tb = _mm256_mul_ps(_mm256_set1_ps(size - origin[a]), inv);
        let near = _mm256_max_ps(t_enter, _mm256_min_ps(ta, tb));
        let far = _mm256_min_ps(t_exit, _mm256_max_ps(ta, tb));
        t_enter = select(parallel, t_enter, near);
        t_exit = select(parallel, t_exit, far);
    }
    let ordered = _mm256_cmp_ps::<_CMP_LE_OQ>(t_enter, t_exit);
    (t_enter, t_exit, _mm256_andnot_ps(misses, ordered))
}

/// State of 8 rays walking the voxel grid; `[_; 3]` is per axis.
struct Rays {
    /// Current voxel, and its index into the dense arrays.
    cell: [__m256i; 3],
    index: __m256i,
    /// What one step along an axis adds to `cell` and `index`.
    step: [__m256i; 3],
    index_step: [__m256i; 3],
    /// Ray parameter now, at the grid's far side, at the next boundary, and
    /// between boundaries.
    t: __m256,
    t_exit: __m256,
    t_max: [__m256; 3],
    t_delta: [__m256; 3],
    /// Axis of the face crossed into the current voxel, or `NO_AXIS`.
    last_axis: __m256i,
}

impl Rays {
    /// Same as `GridWalk::enter_box`.
    #[target_feature(enable = "avx2")]
    fn start(
        dense: &SpriteDense,
        origin: [f32; 3],
        dir: [__m256; 3],
        t: __m256,
        t_exit: __m256,
    ) -> Self {
        let inf = _mm256_set1_ps(f32::INFINITY);
        let zero = _mm256_setzero_si256();
        let mut rays = Self {
            cell: [zero; 3],
            index: zero,
            step: [zero; 3],
            index_step: [zero; 3],
            t,
            t_exit,
            t_max: [inf; 3],
            t_delta: [inf; 3],
            last_axis: _mm256_set1_epi32(GridWalk::NO_AXIS as i32),
        };

        // Entry face: the near plane crossed last.
        let mut entry_t = _mm256_setzero_ps();
        for a in 0..3 {
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), dir[a]);
            let moves = _mm256_cmp_ps::<_CMP_GT_OQ>(abs, _mm256_set1_ps(PARALLEL));
            let down = _mm256_cmp_ps::<_CMP_LT_OQ>(dir[a], _mm256_setzero_ps());
            // Near plane: 0 going up, `dims` going down.
            let near = _mm256_and_ps(down, _mm256_set1_ps(dense.dims[a] as f32));
            let near_t = _mm256_div_ps(_mm256_sub_ps(near, _mm256_set1_ps(origin[a])), dir[a]);
            let later = _mm256_and_ps(moves, _mm256_cmp_ps::<_CMP_GE_OQ>(near_t, entry_t));
            entry_t = select(later, near_t, entry_t);
            rays.last_axis = _mm256_blendv_epi8(
                rays.last_axis,
                _mm256_set1_epi32(a as i32),
                _mm256_castps_si256(later),
            );
        }

        let stride = [dense.dims[1] * dense.dims[2], dense.dims[2], 1];
        for a in 0..3 {
            let start = _mm256_set1_ps(origin[a]);
            let stride = _mm256_set1_epi32(stride[a]);
            let last = _mm256_set1_epi32(dense.dims[a] - 1);

            let up = _mm256_cmp_ps::<_CMP_GT_OQ>(dir[a], _mm256_set1_ps(PARALLEL));
            let down = _mm256_cmp_ps::<_CMP_LT_OQ>(dir[a], _mm256_set1_ps(-PARALLEL));

            let point = _mm256_add_ps(start, _mm256_mul_ps(dir[a], t));
            // On a boundary, a ray going down starts in the lower cell.
            let below = _mm256_sub_ps(_mm256_ceil_ps(point), _mm256_set1_ps(1.0));
            let cell = _mm256_cvttps_epi32(select(down, below, _mm256_floor_ps(point)));
            let cell = _mm256_min_epi32(_mm256_max_epi32(cell, zero), last);
            // On the entry axis `point` is on the boundary: take the edge cell.
            let edge = _mm256_and_si256(_mm256_castps_si256(down), last);
            let entered = _mm256_cmpeq_epi32(rays.last_axis, _mm256_set1_epi32(a as i32));
            let cell = _mm256_blendv_epi8(cell, edge, entered);
            rays.cell[a] = cell;
            rays.index = _mm256_add_epi32(rays.index, _mm256_mullo_epi32(cell, stride));

            // A set mask is -1 as an integer, so `down - up` is the sign.
            let moves = _mm256_or_ps(up, down);
            let up_int = _mm256_castps_si256(up);
            rays.step[a] = _mm256_sub_epi32(_mm256_castps_si256(down), up_int);
            rays.index_step[a] = _mm256_mullo_epi32(rays.step[a], stride);

            // Next boundary: `cell + 1` going up, `cell` going down.
            let boundary = _mm256_cvtepi32_ps(_mm256_sub_epi32(cell, up_int));
            let t_max = _mm256_div_ps(_mm256_sub_ps(boundary, start), dir[a]);
            let sign = select(down, _mm256_set1_ps(-1.0), _mm256_set1_ps(1.0));
            rays.t_max[a] = select(moves, t_max, inf);
            rays.t_delta[a] = select(moves, _mm256_div_ps(sign, dir[a]), inf);
        }
        rays
    }

    /// Same as `GridWalk::inside`.
    #[target_feature(enable = "avx2")]
    fn inside(&self, dims: [i32; 3]) -> __m256 {
        let past_exit = _mm256_cmp_ps::<_CMP_GT_OQ>(self.t, self.t_exit);
        let mut outside = _mm256_castps_si256(past_exit);
        for a in 0..3 {
            let below = _mm256_cmpgt_epi32(_mm256_setzero_si256(), self.cell[a]);
            let above = _mm256_cmpgt_epi32(self.cell[a], _mm256_set1_epi32(dims[a] - 1));
            outside = _mm256_or_si256(outside, _mm256_or_si256(below, above));
        }
        let all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        _mm256_andnot_ps(_mm256_castsi256_ps(outside), all)
    }

    /// Active rays whose current voxel is solid. Needs the
    /// `occ` size that [`Packets::new`] checks.
    #[target_feature(enable = "avx2")]
    fn on_solid(&self, dense: &SpriteDense, active: __m256) -> __m256 {
        // AVX2 can only load 4 bytes per ray, so near the end of the array
        // load a little earlier and shift the wanted byte down.
        let last_load = _mm256_set1_epi32(dense.occ.len() as i32 - 4);
        let at = _mm256_min_epi32(self.index, last_load);
        // SAFETY: active rays are inside the grid, so `at` is in
        // `0..=len - 4`; inactive rays are not loaded.
        let four = unsafe {
            _mm256_mask_i32gather_epi32::<1>(
                _mm256_setzero_si256(),
                dense.occ.as_ptr().cast(),
                at,
                _mm256_castps_si256(active),
            )
        };
        let shift = _mm256_slli_epi32::<3>(_mm256_sub_epi32(self.index, at));
        let byte = _mm256_and_si256(_mm256_srlv_epi32(four, shift), _mm256_set1_epi32(0xff));
        _mm256_castsi256_ps(_mm256_cmpgt_epi32(byte, _mm256_setzero_si256()))
    }

    /// Move each active ray into the next voxel; the others stay put.
    #[target_feature(enable = "avx2")]
    fn advance(&mut self, active: __m256) {
        let nearest = nearest_axis(self.t_max);
        for a in 0..3 {
            let moves = _mm256_and_ps(nearest[a], active);
            let moves_int = _mm256_castps_si256(moves);
            let after = _mm256_add_ps(self.t_max[a], self.t_delta[a]);
            self.t = select(moves, self.t_max[a], self.t);
            self.t_max[a] = select(moves, after, self.t_max[a]);
            let cell_step = _mm256_and_si256(self.step[a], moves_int);
            let index_step = _mm256_and_si256(self.index_step[a], moves_int);
            self.cell[a] = _mm256_add_epi32(self.cell[a], cell_step);
            self.index = _mm256_add_epi32(self.index, index_step);
            self.last_axis =
                _mm256_blendv_epi8(self.last_axis, _mm256_set1_epi32(a as i32), moves_int);
        }
    }

    /// Store the state per ray, for the scalar code to pick up.
    #[target_feature(enable = "avx2")]
    fn hits(&self, hit: __m256) -> Hits {
        Hits {
            mask: _mm256_movemask_ps(hit),
            cell: self.cell.map(ints),
            step: self.step.map(ints),
            t: floats(self.t),
            t_exit: floats(self.t_exit),
            t_max: self.t_max.map(floats),
            t_delta: self.t_delta.map(floats),
            last_axis: ints(self.last_axis),
        }
    }
}

/// Where 8 rays stopped: `[per axis][per ray]`.
pub(super) struct Hits {
    /// Bit `i` is set if ray `i` hit a voxel.
    mask: i32,
    cell: [[i32; LANES]; 3],
    step: [[i32; LANES]; 3],
    t: [f32; LANES],
    t_exit: [f32; LANES],
    t_max: [[f32; LANES]; 3],
    t_delta: [[f32; LANES]; 3],
    last_axis: [i32; LANES],
}

impl Hits {
    /// What [`super::ray::first_solid`] returns for ray `i`.
    #[inline]
    pub(super) fn get(&self, i: usize) -> Option<GridWalk> {
        if (self.mask >> i) & 1 == 0 {
            return None;
        }
        // `each_ref`: pick from the arrays instead of copying them first.
        Some(GridWalk {
            cell: self.cell.each_ref().map(|v| v[i]),
            step: self.step.each_ref().map(|v| v[i]),
            t: self.t[i],
            t_exit: self.t_exit[i],
            t_max: self.t_max.each_ref().map(|v| v[i]),
            t_delta: self.t_delta.each_ref().map(|v| v[i]),
            last_axis: self.last_axis[i] as usize,
        })
    }
}

/// Same as `min_axis`, as one mask per axis; exactly one is set for each ray.
#[target_feature(enable = "avx2")]
fn nearest_axis(t: [__m256; 3]) -> [__m256; 3] {
    let x_le_y = _mm256_cmp_ps::<_CMP_LE_OQ>(t[0], t[1]);
    let x_le_z = _mm256_cmp_ps::<_CMP_LE_OQ>(t[0], t[2]);
    let y_le_z = _mm256_cmp_ps::<_CMP_LE_OQ>(t[1], t[2]);
    let x = _mm256_and_ps(x_le_y, x_le_z);
    let y = _mm256_andnot_ps(x, y_le_z);
    let all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    [x, y, _mm256_andnot_ps(_mm256_or_ps(x, y), all)]
}

/// Per ray: `mask ? yes : no`.
#[target_feature(enable = "avx2")]
fn select(mask: __m256, yes: __m256, no: __m256) -> __m256 {
    _mm256_blendv_ps(no, yes, mask)
}

#[target_feature(enable = "avx2")]
fn none(mask: __m256) -> bool {
    _mm256_movemask_ps(mask) == 0
}

fn ints(v: __m256i) -> [i32; LANES] {
    // SAFETY: same size, and every bit pattern is a valid `i32`.
    unsafe { std::mem::transmute(v) }
}

fn floats(v: __m256) -> [f32; LANES] {
    // SAFETY: same size, and every bit pattern is a valid `f32`.
    unsafe { std::mem::transmute(v) }
}

#[cfg(test)]
mod tests {
    use super::super::ray::{first_solid, invert_basis};
    use super::*;
    use crate::dda::pixel_ray;
    use crate::{Camera, camera_math};
    use glam::{EulerRot, Quat};
    use roxlap_formats::VoxColor;
    use roxlap_formats::kv6::Kv6;

    /// Every packet ray must return exactly what [`first_solid`] returns.
    #[test]
    fn packets_match_single_rays() {
        const SIZE: u32 = 48;
        let solid = |x: u32, y: u32, z: u32| (x * 7 + y * 13 + z * 29) % 11;
        let sprites = [
            ([9, 7, 12], 11),
            ([9, 7, 12], 1),
            ([1, 2, 2], 11),
            ([20, 1, 3], 5),
        ]
        .map(|([x, y, z], fill)| {
            SpriteDense::from_kv6(&Kv6::from_fn(x, y, z, |x, y, z| {
                (solid(x, y, z) < fill).then_some(VoxColor(0x8000_0000 | (x << 16 | y << 8 | z)))
            }))
        });
        let half = SIZE as f32 / 2.0;
        let mut settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
        (settings.hx, settings.hy, settings.hz) = (half, half, half);
        let mut hit_count = 0;
        for dense in &sprites {
            // Axis-aligned (rays parallel to faces), tilted, and scaled poses,
            // seen from outside and from inside the sprite.
            for (turn, scale) in [(0.0, 1.0), (0.4, 1.0), (2.5, 0.6), (-1.3, 2.0)] {
                for distance in [0.0, 14.0, 40.0] {
                    let camera = Camera {
                        pos: [0.0; 3],
                        right: [1.0, 0.0, 0.0],
                        down: [0.0, 0.0, 1.0],
                        forward: [0.0, 1.0, 0.0],
                    };
                    let cam = camera_math::derive(&camera, SIZE, SIZE, half, half, half);
                    let turn = Quat::from_euler(EulerRot::ZYX, turn, turn * 0.7, turn * 0.3);
                    let minv = invert_basis(Mat3::from_quat(turn) * scale).unwrap();
                    let origin = minv * Vec3::new(0.0, -distance, 0.0) + Vec3::from(dense.pivot);
                    let Some(packets) = Packets::new(dense, &cam, &settings, minv, origin) else {
                        assert!(!is_x86_feature_detected!("avx2"), "packets must be used");
                        return;
                    };
                    for py in 0..SIZE {
                        for px in (0..SIZE).step_by(8) {
                            let hits = packets.cast8(px, py);
                            for ray in 0..8 {
                                let got = hits.as_ref().and_then(|h| h.get(ray));
                                let (_, dir) = pixel_ray(&cam, &settings, px + ray as u32, py);
                                let dir = (minv * Vec3::from(dir)).to_array();
                                let want = first_solid(dense, origin.to_array(), dir);
                                assert_eq!(got, want, "pixel ({}, {py})", px + ray as u32);
                                hit_count += u32::from(got.is_some());
                            }
                        }
                    }
                }
            }
        }
        assert!(
            hit_count > 1000,
            "too few hits to mean anything: {hit_count}"
        );
    }

    #[test]
    fn parallel_packet_and_scalar_rays_own_only_the_lower_face() {
        let dense = SpriteDense::from_kv6(&Kv6::solid_box(1, 4, 1, VoxColor(0x8011_2233)));
        let mut settings = OpticastSettings::for_oracle_framebuffer(8, 8);
        (settings.hx, settings.hy, settings.hz) = (4., 4., 4.);
        let camera = Camera {
            pos: [0.; 3],
            right: [1., 0., 0.],
            down: [0., 0., 1.],
            forward: [0., 1., 0.],
        };
        let cam = camera_math::derive(&camera, 8, 8, 4., 4., 4.);
        for (x, expected) in [(-0.5, false), (0., true), (1., false), (1.5, false)] {
            let origin = Vec3::new(x, -2., 0.5);
            let (_, dir) = pixel_ray(&cam, &settings, 4, 4);
            let hit = first_solid(&dense, origin.to_array(), dir);
            assert_eq!(hit.is_some(), expected, "scalar x={x}");
            if let Some(packets) = Packets::new(&dense, &cam, &settings, Mat3::IDENTITY, origin) {
                let hits = packets.cast8(0, 4);
                assert_eq!(hits.as_ref().and_then(|h| h.get(4)), hit, "packet x={x}");
            } else {
                assert!(!is_x86_feature_detected!("avx2"));
            }
        }
    }

    /// Same, for a camera exactly on voxel boundaries inside the sprite.
    #[test]
    fn packets_match_single_rays_on_a_boundary() {
        // Solid below z = 4 only, so rays going up from there see nothing.
        let dense = SpriteDense::from_kv6(&Kv6::from_fn_keep_interior(
            8,
            8,
            8,
            |_, _, z| (z >= 4).then_some(VoxColor(0x8011_2233)),
            |_| true,
        ));
        let mut settings = OpticastSettings::for_oracle_framebuffer(8, 8);
        (settings.hx, settings.hy, settings.hz) = (4.0, 4.0, 4.0);
        let origin = Vec3::splat(4.0);
        for (down, forward) in [
            ([0.0, -1.0, 0.0], [0.0, 0.0, -1.0]),
            ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            // Almost parallel to the boundary.
            ([0.0, 0.0, 1e-6], [0.0, 1.0, 0.0]),
        ] {
            let camera = Camera {
                pos: [0.0; 3],
                right: [1.0, 0.0, 0.0],
                down,
                forward,
            };
            let cam = camera_math::derive(&camera, 8, 8, 4.0, 4.0, 4.0);
            let Some(packets) = Packets::new(&dense, &cam, &settings, Mat3::IDENTITY, origin)
            else {
                assert!(!is_x86_feature_detected!("avx2"), "packets must be used");
                return;
            };
            for py in 0..8 {
                let hits = packets.cast8(0, py);
                for px in 0..8 {
                    let got = hits.as_ref().and_then(|h| h.get(px));
                    let (_, dir) = pixel_ray(&cam, &settings, px as u32, py);
                    assert_eq!(got, first_solid(&dense, origin.to_array(), dir));
                    assert_eq!(got.is_some(), dir[2] >= 0.0, "pixel ({px}, {py})");
                }
            }
        }
    }

    /// The gather has no bounds check, so sizes that don't match the voxel
    /// array must not reach it.
    #[test]
    fn mismatched_sizes_use_single_rays() {
        let cam = camera_math::derive(&Camera::default(), 8, 8, 4.0, 4.0, 4.0);
        let settings = OpticastSettings::for_oracle_framebuffer(8, 8);
        for dims in [
            [4, 4, 5],
            [4, 4, 3],
            [-4, -4, 4],
            // 2^32 + 64 cells, which is 64 in 32 bits.
            [64, 1, 67_108_865],
        ] {
            let mut dense =
                SpriteDense::from_kv6(&Kv6::from_fn(4, 4, 4, |_, _, _| Some(VoxColor(0))));
            dense.dims = dims;
            let packets = Packets::new(&dense, &cam, &settings, Mat3::IDENTITY, Vec3::ZERO);
            assert!(packets.is_none(), "{dims:?}");
        }
    }

    #[test]
    fn unusual_poses_use_single_rays() {
        let dense = SpriteDense::from_kv6(&Kv6::from_fn(4, 4, 4, |_, _, _| Some(VoxColor(0))));
        let cam = camera_math::derive(&Camera::default(), 8, 8, 4.0, 4.0, 4.0);
        let settings = OpticastSettings::for_oracle_framebuffer(8, 8);
        for x in [f32::NAN, f32::INFINITY, 1e30] {
            let origin = Vec3::new(x, 0.0, 0.0);
            assert!(Packets::new(&dense, &cam, &settings, Mat3::IDENTITY, origin).is_none());
        }
    }
}
