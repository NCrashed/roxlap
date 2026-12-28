use glam::{DQuat, DVec3, IVec3};

use super::voxel_dda;
use crate::{GridId, GridTransform, Scene, VoxColor};

fn local_walk(
    origin: DVec3,
    dir: DVec3,
    size: f64,
    bounds: (DVec3, DVec3),
    limit: f64,
) -> Option<super::Walk> {
    super::Walk::new((origin, DVec3::ZERO), dir, size, bounds, limit)
}

fn scene_with(voxels: &[IVec3]) -> Scene {
    scene_with_grid(GridTransform::identity(), voxels).0
}

fn scene_with_grid(transform: GridTransform, voxels: &[IVec3]) -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(transform);
    let grid = scene.grid_mut(id).unwrap();
    for &voxel in voxels {
        grid.set_voxel(voxel, Some(VoxColor(0x80_ab_cd_ef)));
    }
    (scene, id)
}

#[test]
fn a_distant_ray_enters_the_grid_without_revisiting_empty_chunks() {
    let start = DVec3::new(-3_903_119_677_054_435.0, -4_503_599_627_370_502.0, 0.5);
    let dir = DVec3::new(13.0, 15.0, 0.0);
    for size in [1.0, 0.125] {
        let scene = scaled_scene(IVec3::ZERO, size);
        let origin = start * size;
        let grid = scene.grids().next().unwrap().1;
        let bounds = grid.voxel_bounds().unwrap();
        // At y = 0, x is 1/15 of a voxel. The projection puts it at -0.5.
        // Check the first cell before running a walk that could loop forever.
        let walk = local_walk(origin, dir, size, bounds, 1e16 / dir.length()).unwrap();
        assert_eq!(walk.cell, IVec3::ZERO);
        let hit = scene.raycast(origin, dir, 1e16).unwrap();
        assert_eq!(hit.voxel, IVec3::ZERO);
        assert_eq!(hit.world, DVec3::new(size / 15.0, 0.0, 0.5 * size));
    }
}

#[test]
fn empty_chunks_preserve_the_inclusive_distance_limit() {
    // The off-ray voxel keeps the gap inside the populated bounding box.
    for (x, start, dir, face) in [
        (256, 127.5, DVec3::X, 256.0),
        (-129, 0.5, DVec3::NEG_X, -128.0),
    ] {
        let target = IVec3::new(x, 4, 10);
        let scene = scene_with(&[IVec3::new(0, 12, 10), target]);
        let origin = DVec3::new(start, 4.5, 10.5);
        let limit = 128.5_f64;
        assert!(scene.raycast(origin, dir, limit.next_down()).is_none());
        for range in [limit, 200.0] {
            let hit = scene.raycast(origin, dir, range).unwrap();
            assert_eq!(hit.voxel, target);
            assert_eq!(hit.t, limit);
            assert_eq!(hit.world, DVec3::new(face, 4.5, 10.5));
        }
    }
}

#[test]
fn a_gap_cannot_make_a_farther_grid_win() {
    let mut scene = Scene::new();
    let near = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
    let far = scene.add_grid(GridTransform::at(DVec3::new(512.000_05, 0.0, 0.0)));
    let color = Some(VoxColor(0x80_ab_cd_ef));
    let grid = scene.grid_mut(near).unwrap();
    grid.set_voxel(IVec3::new(0, 12, 10), color);
    grid.set_voxel(IVec3::new(256, 4, 10), color);
    scene
        .grid_mut(far)
        .unwrap()
        .set_voxel(IVec3::new(0, 9, 21), color);

    let origin = DVec3::new(255.0, 9.0, 21.0);
    assert!(
        scene
            .raycast(origin, DVec3::X, 257.0_f64.next_down())
            .is_none()
    );
    let hit = scene.raycast(origin, DVec3::X, 300.0).unwrap();
    assert_eq!(hit.grid, near);
    assert_eq!(hit.t, 257.0);
}

#[test]
fn entering_from_the_upper_face_hits_at_the_face() {
    for last_x in [127, i32::MAX] {
        let target = IVec3::new(last_x, 4, 10);
        let scene = scene_with(&[target]);
        let face = f64::from(last_x) + 1.0;
        for distance in [0.0, 2.5] {
            let origin = DVec3::new(face + distance, 4.5, 10.5);
            let hit = scene.raycast(origin, DVec3::NEG_X, 2.5).unwrap();
            assert_eq!(hit.voxel, target);
            assert_eq!(hit.t, distance);
            assert!(scene.raycast(origin, DVec3::X, 20.0).is_none());
        }
        // Approaching from inside must also work in the last i32 chunk.
        let inside = DVec3::new(face - 2.5, 4.5, 10.5);
        assert_eq!(scene.raycast(inside, DVec3::X, 1.5).unwrap().voxel, target);
    }
}

#[test]
fn a_grazing_ray_visits_the_sliver_just_after_a_gap() {
    let target = IVec3::new(256, 4, 10);
    let scene = scene_with(&[IVec3::new(0, 12, 10), target]);
    // At x = 256 the ray is just 1e-7 below y = 5.
    let hit = scene
        .raycast(
            DVec3::new(127.5, 3.714_999_9, 10.5),
            DVec3::new(1.0, 0.01, 0.0),
            150.0,
        )
        .unwrap();
    assert_eq!(hit.voxel, target);
    assert!(hit.world.y < 5.0);
}

#[test]
fn diagonal_chunk_exit_visits_x_before_y() {
    let target = IVec3::new(256, 127, 10);
    let scene = scene_with(&[IVec3::new(0, 12, 10), target, target + IVec3::Y]);
    let hit = scene
        .raycast(
            DVec3::new(128.5, 0.5, 10.5),
            DVec3::new(1.0, 1.0, 0.0),
            200.0,
        )
        .unwrap();
    assert_eq!(hit.voxel, target);
}

#[test]
fn distant_chunk_exits_keep_x_before_y_in_both_directions() {
    // The first chunk is empty. Crossing its corner visits the last row
    // of the next chunk even when the projected point rounds to the origin.
    for sign in [1, -1] {
        let cell = |x, y| {
            let mirror = |n| if sign > 0 { n } else { -1 - n };
            IVec3::new(mirror(x), mirror(y), 0)
        };
        let target = cell(128, 127);
        let scene = scene_with(&[cell(0, 128), cell(128, 0), target]);
        let dir = DVec3::new(f64::from(sign), f64::from(sign), 0.0);
        let origin = (-dir * 2.0_f64.powi(61)).with_z(0.5);
        let hit = scene.raycast(origin, dir, f64::INFINITY).unwrap();
        assert_eq!(hit.voxel, target);
        assert_eq!(hit.world, (dir * 128.0).with_z(0.5));
    }
}

#[test]
fn distant_rays_stop_at_the_last_chunk_even_when_exit_times_round_together() {
    // Limit the walk to the first chunk. The next one would give a hit
    // at exactly the same rounded time as the start of the first one.
    let bounds = (DVec3::ZERO, crate::addr::CHUNK_SIZE.as_dvec3());
    for sign in [1.0, -1.0] {
        let dir = DVec3::new(sign, sign, 0.0);
        let origin = (-dir * 2.0_f64.powi(74)).with_z(0.5);
        let next = if sign > 0.0 { 128 } else { -1 };
        let scene = scene_with(&[IVec3::new(next, next, 0)]);
        let grid = scene.grids().next().unwrap().1;
        let walk = local_walk(origin, dir, 1.0, bounds, f64::INFINITY).unwrap();
        assert!(super::walk_grid(grid, walk, i32::MIN).is_none());
    }
}

#[test]
fn distant_grids_are_ordered_by_their_entry_faces() {
    let dir = DVec3::new(1.0, 1.0, 0.0);
    let origin = (-dir * 2.0_f64.powi(61)).with_z(0.5);
    let near = IVec3::ZERO;
    let far = IVec3::new(128, 128, 0);
    for order in [[far, near], [near, far]] {
        let mut scene = Scene::new();
        for cell in order {
            let id = scene.add_grid(GridTransform::identity());
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(cell, Some(VoxColor(0x80_ab_cd_ef)));
        }
        let hit = scene.raycast(origin, dir, 4e18).unwrap();
        assert_eq!(hit.voxel, near);
        assert_eq!(hit.world, DVec3::new(0.0, 0.0, 0.5));
        assert_eq!(scene.raycast_clipped(origin, dir, hit.t), Some(hit));
    }
}

#[test]
fn distant_rays_preserve_the_grid_translation() {
    let dir = DVec3::new(1.0, 1.0, 0.0);
    let origin = (-dir * 2.0_f64.powi(61)).with_z(0.5);
    let mut scene = Scene::new();
    let mut add = |offset, voxel| {
        let id = scene.add_grid(GridTransform::at(offset));
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(voxel, Some(VoxColor(0x80_ab_cd_ef)));
        id
    };
    add(DVec3::new(2.0, 0.0, 0.0), IVec3::ZERO); // Off the ray.
    add(dir * 128.0, IVec3::ZERO);
    let near = add(dir * 3.0, IVec3::new(3, 3, 0));
    let hit = scene.raycast(origin, dir, 4e18).unwrap();
    assert_eq!(hit.grid, near);
    assert_eq!(hit.world, DVec3::new(6.0, 6.0, 0.5));
}

#[test]
fn distant_rays_enter_a_rotated_scaled_grid_through_the_upper_face() {
    let dir = DVec3::new(1.0, 1.0, 0.0);
    let origin = (-dir * 2.0_f64.powi(61)).with_z(0.5);
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform {
        rotation: DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0),
        ..GridTransform::at_scale(dir * 9.0, 2.0)
    });
    let target = IVec3::new(1, 1, 0);
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(target, Some(VoxColor(0x80_ab_cd_ef)));
    let hit = scene.raycast(origin, dir, 4e18).unwrap();
    assert_eq!(hit.voxel, target);
    assert_eq!(hit.world, DVec3::new(5.0, 5.0, 0.5));
}

#[test]
fn infinite_range_is_bounded_by_the_grid() {
    let target = IVec3::new(30, 4, 10);
    let scene = scene_with(&[target]);
    let origin = DVec3::new(0.5, 4.5, 10.5);
    assert!(scene.raycast(origin, DVec3::ZERO, f64::INFINITY).is_none());
    let hit = scene.raycast(origin, DVec3::X, f64::INFINITY).unwrap();
    assert_eq!(hit.voxel, target);
    assert_eq!(hit.t, 29.5);
    assert!(scene.raycast(origin, DVec3::Y, f64::INFINITY).is_none());
}

#[test]
fn chunk_jumps_match_individual_steps_on_edges_and_corners() {
    // Dyadic velocities keep the reference walk's repeated additions exact.
    // Include non-unit velocities so axes also tie at interior voxel planes.
    let size = crate::addr::CHUNK_SIZE;
    let base = IVec3::new(-size.x, 0, -size.z);
    let bounds = (base.as_dvec3(), (base + size).as_dvec3());
    for x in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        for y in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            for z in [-1.0, 0.0, 1.0] {
                let dir = DVec3::new(x, y, z);
                if dir == DVec3::ZERO {
                    continue;
                }
                let origin = bounds.0 + DVec3::new(64.0, 64.0, 128.0);
                let start = || local_walk(origin, dir, 1.0, bounds, f64::INFINITY).unwrap();
                let mut reference = start();
                while (reference.cell - base)
                    .as_uvec3()
                    .cmplt(size.as_uvec3())
                    .all()
                {
                    reference.advance().unwrap();
                }
                let mut jump = start();
                jump.skip_chunk(base).unwrap();
                assert_eq!(jump.cell, reference.cell, "{dir}");
                assert_eq!(jump.t, reference.t, "{dir}");
                assert_eq!(jump.next, reference.next, "{dir}");
            }
        }
    }
}

#[test]
fn parallel_rays_include_only_the_lower_face() {
    let bounds = (DVec3::ZERO, DVec3::splat(4.0));
    let segment = |x| {
        local_walk(DVec3::new(x, -1.0, 2.0), DVec3::Y, 1.0, bounds, 8.0)
            .map(|w| (w.cell, w.t, w.end))
    };
    assert_eq!(
        segment(0.0),
        Some((IVec3::new(0, 0, 2), 1.0, 5.0 * super::SLACK))
    );
    assert_eq!(segment(-1.0), None);
    assert_eq!(segment(4.0), None);
}

#[test]
fn invalid_local_rays_cannot_start_a_walk() {
    let bounds = (DVec3::ZERO, DVec3::ONE);
    let start = |o, d, limit| local_walk(o, d, 1.0, bounds, limit);
    assert!(start(DVec3::ZERO, DVec3::ZERO, 1.0).is_none());
    assert!(start(DVec3::NAN, DVec3::X, 1.0).is_none());
    assert!(start(DVec3::ZERO, DVec3::NAN, 1.0).is_none());
    assert!(start(DVec3::ZERO, DVec3::X, f64::NAN).is_none());
}

#[test]
fn raycast_hits_axis_aligned_voxel() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(5, 5, 10), Some(VoxColor(0x80_aa_bb_cc)));

    // Straight down the +z column through (5,5): hits z=10 at t≈10.
    let hit = scene
        .raycast(DVec3::new(5.5, 5.5, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
        .expect("ray hits the voxel");
    assert_eq!(hit.grid, id);
    assert_eq!(hit.voxel, IVec3::new(5, 5, 10));
    assert!((hit.t - 10.0).abs() < 1e-6, "t≈10, got {}", hit.t);
    assert!(hit.color.is_some(), "textured voxel has a colour");

    // A column with no voxel misses.
    assert!(
        scene
            .raycast(DVec3::new(0.5, 0.5, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
            .is_none(),
        "empty column → no hit",
    );
}

#[test]
fn raycast_respects_grid_transform() {
    // A translated grid: the hit voxel is reported in GRID-LOCAL
    // coords, and the world hit point is back in world space — so a
    // host gets the true voxel regardless of where the grid sits.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(100.0, 0.0, 0.0)));
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(5, 5, 10), Some(VoxColor(0x80_11_22_33)));

    let hit = scene
        .raycast(DVec3::new(105.5, 5.5, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
        .expect("ray hits the translated voxel");
    assert_eq!(hit.voxel, IVec3::new(5, 5, 10), "grid-local voxel");
    assert!((hit.world.x - 105.5).abs() < 1e-6, "world x preserved");
    assert!((hit.t - 10.0).abs() < 1e-6, "t≈10, got {}", hit.t);
}

#[test]
fn raycast_picks_nearest_grid() {
    // Two grids with a voxel each along the same world column; the
    // raycast must return the closer one.
    let mut scene = Scene::new();
    let near = scene.add_grid(GridTransform::identity());
    let far = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(near)
        .unwrap()
        .set_voxel(IVec3::new(1, 1, 20), Some(VoxColor(0x80_00_ff_00)));
    scene
        .grid_mut(far)
        .unwrap()
        .set_voxel(IVec3::new(1, 1, 40), Some(VoxColor(0x80_ff_00_00)));

    let hit = scene
        .raycast(DVec3::new(1.5, 1.5, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
        .expect("hits the nearer voxel");
    assert_eq!(hit.grid, near);
    assert_eq!(hit.voxel, IVec3::new(1, 1, 20));
}

#[test]
fn raycast_into_scaled_grid_returns_world_t() {
    // SC — a grid at voxel_world_size 2.0: the voxel at grid-local
    // (5,5,10) sits at WORLD z = 20 (10 voxels × 2 units). The ray
    // must hit at world t ≈ 20 and report the grid-local voxel.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(5, 5, 10), Some(VoxColor(0x80_aa_bb_cc)));
    // World column through grid-local (5,5): world x/y = 11 (5.5 vox × 2).
    let hit = scene
        .raycast(DVec3::new(11.0, 11.0, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
        .expect("ray hits the scaled voxel");
    assert_eq!(hit.voxel, IVec3::new(5, 5, 10), "grid-local voxel");
    assert!((hit.t - 20.0).abs() < 1e-4, "world t≈20, got {}", hit.t);
    assert!((hit.world.z - 20.0).abs() < 1e-4, "world hit z≈20");
}

#[test]
fn raycast_nearest_is_by_world_distance_across_scales() {
    // SC — the two metrics DISAGREE, so a missing `* vws` on `t`
    // flips the winner. Both voxels on the world column at xy = 1.0:
    //  - grid A (vws 2.0): voxel (0,0,6) → WORLD z 12, voxel-LOCAL 6.
    //  - grid B (vws 0.5): voxel (2,2,20) → WORLD z 10, voxel-LOCAL 20.
    // Correct (world t): B(10) < A(12) → hit B.
    // Broken (voxel-local t, no `* vws`): A(6) < B(20) → hit A.
    // So `hit.grid == B` bites iff the conversion is applied.
    let mut scene = Scene::new();
    let a = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
    let b = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 0.5));
    scene
        .grid_mut(a)
        .unwrap()
        .set_voxel(IVec3::new(0, 0, 6), Some(VoxColor(0x80_ff_00_00)));
    scene
        .grid_mut(b)
        .unwrap()
        .set_voxel(IVec3::new(2, 2, 20), Some(VoxColor(0x80_00_ff_00)));
    let hit = scene
        .raycast(DVec3::new(1.0, 1.0, 0.0), DVec3::new(0.0, 0.0, 1.0), 64.0)
        .expect("hits the world-nearer voxel");
    assert_eq!(
        hit.grid, b,
        "grid B is nearer in WORLD units (10 < 12) though FARTHER in \
         voxel-local units (20 > 6) — the t-conversion must decide by world"
    );
    assert!((hit.t - 10.0).abs() < 1e-4, "world t≈10, got {}", hit.t);
}

/// A one-voxel floor at z = 10 in a grid of the given scale.
fn thin_floor(scene: &mut Scene, origin: DVec3, voxel_world_size: f64) -> GridId {
    let id = scene.add_grid(GridTransform::at_scale(origin, voxel_world_size));
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::new(0, 0, 10),
        IVec3::new(15, 15, 10),
        Some(VoxColor(0x80ff_ffff)),
    );
    id
}

#[test]
fn resolve_voxel_finds_the_voxel_under_the_point_at_any_scale() {
    for scale in [0.0625, 0.25, 1.0, 4.0] {
        let mut scene = Scene::new();
        let id = thin_floor(&mut scene, DVec3::ZERO, scale);
        // The last ray is nearly level with the floor.
        for dir in [
            DVec3::Z,
            DVec3::new(1.0, 0.0, 1.0),
            DVec3::new(3.0, -1.0, 0.1),
        ] {
            // A renderer's depth is not exact: try both sides of the surface.
            for error in [-1e-3, 0.0, 1e-3] {
                let surface = DVec3::new(5.75, 5.25, 10.0) + dir.normalize() * error;
                let hit = scene.resolve_voxel(surface * scale, dir);
                let want = Some((id, IVec3::new(5, 5, 10)));
                assert_eq!(hit, want, "scale {scale}, ray {dir}, error {error}");
            }
        }
        let above = DVec3::new(5.5, 5.5, 9.0) * scale;
        assert_eq!(scene.resolve_voxel(above, DVec3::Z), None, "scale {scale}");
        assert_eq!(scene.resolve_voxel(above, DVec3::ZERO), None);
        assert_eq!(scene.resolve_voxel(above, DVec3::NAN), None);
        // Voxel 0 is solid, and a bad point must not be taken for it.
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::ZERO, Some(VoxColor(0x80ff_ffff)));
        for bad in [f64::NAN, f64::INFINITY, -1e300] {
            assert_eq!(scene.resolve_voxel(DVec3::splat(bad), DVec3::Z), None);
        }
    }
}

#[test]
fn resolve_voxel_prefers_the_grid_at_the_point() {
    let mut scene = Scene::new();
    // The coarse floor starts 0.3 units below the fine one.
    thin_floor(&mut scene, DVec3::new(0.0, 0.0, -37.2), 4.0);
    let fine = thin_floor(&mut scene, DVec3::ZERO, 0.25);
    let hit = scene.resolve_voxel(DVec3::new(1.1, 1.1, 2.5), DVec3::Z);
    assert_eq!(hit, Some((fine, IVec3::new(4, 4, 10))));
}

#[test]
fn resolve_voxel_starts_at_the_point_itself() {
    // The fine floor starts 0.01 below the coarse one.
    let mut scene = Scene::new();
    let near = thin_floor(&mut scene, DVec3::ZERO, 1.0);
    thin_floor(&mut scene, DVec3::new(0.0, 0.0, 8.76), 0.125);
    let hit = scene.resolve_voxel(DVec3::new(0.5, 0.5, 10.0), DVec3::Z);
    assert_eq!(hit, Some((near, IVec3::new(0, 0, 10))));

    // The ray leaves the voxel it hit almost at once, whichever way it goes.
    let floor = scene_with(&[
        IVec3::new(4, 4, 10),
        IVec3::new(5, 4, 10),
        IVec3::new(3, 4, 10),
    ]);
    for (x, dir) in [(4.995, 1.0), (4.005, -1.0)] {
        for z in [(10.0, 1.0), (11.0, -1.0)] {
            let hit = floor.resolve_voxel(DVec3::new(x, 4.5, z.0), DVec3::new(dir, 0.0, z.1));
            assert_eq!(hit.map(|h| h.1), Some(IVec3::new(4, 4, 10)), "{x} {z:?}");
        }
    }
}

/// The depth a renderer gives can lie just in front of a cut face, inside a
/// voxel that is cut away.
#[test]
fn resolve_voxel_prefers_the_face_a_cutaway_shows() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect(
        IVec3::ZERO,
        IVec3::new(7, 7, 20),
        Some(VoxColor(0x80ff_ffff)),
    );
    grid.z_clip = Some(10);
    for error in [-1e-3, 0.0, 1e-3] {
        let hit = scene.resolve_voxel(DVec3::new(4.5, 4.5, 10.0 + error), DVec3::Z);
        assert_eq!(hit, Some((id, IVec3::new(4, 4, 10))), "error {error}");
    }
    // Hidden voxels still count when nothing visible is near.
    let hit = scene.resolve_voxel(DVec3::new(4.5, 4.5, 5.0), DVec3::Z);
    assert_eq!(hit, Some((id, IVec3::new(4, 4, 5))));
}

#[test]
fn resolve_voxel_ignores_points_outside_the_voxel_range() {
    let (first, last) = (IVec3::splat(i32::MIN), IVec3::splat(i32::MAX));
    let scene = scene_with(&[first, last]);
    let at = |voxel: IVec3, offset| scene.resolve_voxel(voxel.as_dvec3() + offset, DVec3::Z);
    for axis in [DVec3::X, DVec3::Y] {
        for far in [1.0, 0.8e9] {
            assert_eq!(at(last, 0.5 + axis * far), None, "{axis} {far}");
            assert_eq!(at(first, 0.5 - axis * far), None, "{axis} {far}");
        }
    }
    // A path may still enter the range.
    let hit = |point: DVec3, dir| scene.resolve_voxel(point, dir).map(|h| h.1);
    assert_eq!(
        hit(first.as_dvec3() + DVec3::new(0.5, 0.5, -0.25), DVec3::Z),
        Some(first)
    );
    assert_eq!(
        hit(last.as_dvec3() + DVec3::new(0.5, 0.5, 1.25), DVec3::NEG_Z),
        Some(last)
    );
}

/// On a border the ray starts on the side it goes to.
#[test]
fn a_ray_leaving_a_surface_does_not_hit_it() {
    let scene = scene_with(&[IVec3::splat(10)]);
    for axis in 0..3 {
        let mut dir = DVec3::ZERO;
        for (face, sign) in [(10.0, 1.0), (11.0, -1.0)] {
            let mut origin = DVec3::splat(10.5);
            origin[axis] = face;
            dir[axis] = sign;
            assert_eq!(scene.raycast(origin, dir, 5.0).map(|h| h.t), Some(0.0));
            assert!(scene.raycast(origin, -dir, 5.0).is_none(), "{axis} {sign}");
            assert_eq!(scene.resolve_voxel(origin, -dir), None);
        }
    }
}

/// Short rays walk without the grid's bounds. That must not change the hit.
#[test]
fn a_walk_does_not_need_the_bounds_of_the_grid() {
    let mut numbers = random_numbers(1);
    let mut random = |n| numbers(n) as i32;
    let size = crate::addr::CHUNK_SIZE;
    // Boxes on chunk corners, some of them without a chunk between them.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let mut corner = || (IVec3::new(random(6), random(6), random(4)) - 2) * size;
    let corners: Vec<_> = (0..40).map(|_| corner()).collect();
    for &corner in &corners {
        grid.set_rect(corner - 9, corner + 9, Some(VoxColor(0x80ff_ffff)));
    }
    let (mut hits, mut short) = (0, 0);
    for _ in 0..20_000 {
        let origin = IVec3::new(random(3000), random(3000), random(4000)).as_dvec3() * 0.5
            - DVec3::new(600.0, 600.0, 800.0);
        // Aimed near a box, often at a voxel border.
        let aim =
            corners[random(40) as usize] + IVec3::new(random(24), random(24), random(24)) - 12;
        let dir = (aim.as_dvec3() - origin).normalize();
        let limit = f64::from(random(2000));
        let hit = |bounds| {
            let walk = local_walk(origin, dir, 1.0, bounds, limit)?;
            super::walk_grid(grid, walk, i32::MIN).map(|w| (w.cell, w.t))
        };
        let expected = hit(grid.voxel_bounds().unwrap());
        assert_eq!(hit(super::cell_range()), expected, "{origin} {dir} {limit}");
        let walk = voxel_dda(grid, origin, dir, limit, i32::MIN);
        assert_eq!(walk.map(|w| (w.cell, w.t)), expected);
        hits += u32::from(expected.is_some());
        short += u32::from(super::walk_bounds(grid, dir, limit) == Some(super::cell_range()));
    }
    assert!(hits > 500 && short > 500, "{hits} hits, {short} short rays");
}

/// With and without the bounds, a ray crosses X before Y before Z when it
/// reaches several faces at once.
#[test]
fn bounds_do_not_change_the_order_of_crossings() {
    let scene = scene_with(&[IVec3::new(0, 0, 10)]);
    for max_dist in [5.0, 6.0, 1e3, f64::INFINITY] {
        let hit = scene.raycast(
            DVec3::new(-0.5, 0.5, 10.5),
            DVec3::new(1.0, 1.0, 0.0),
            max_dist,
        );
        assert_eq!(
            hit.map(|h| h.voxel),
            Some(IVec3::new(0, 0, 10)),
            "{max_dist}"
        );
    }

    // Voxels around both corners of the bounds, rays through their edges.
    let mut numbers = random_numbers(1);
    let mut random = |n| numbers(n) as i32;
    let mut hits = 0;
    for _ in 0..40 {
        let far = crate::addr::CHUNK_SIZE;
        let voxels: Vec<_> = (0..60)
            .map(|i| {
                let near = IVec3::new(random(4), random(4), random(4));
                if i % 2 == 0 { near } else { far - 1 - near }
            })
            .collect();
        let scene = scene_with(&voxels);
        let (_, grid) = scene.grids().next().unwrap();
        for i in 0..2_000 {
            let corner = if i % 2 == 0 { IVec3::ZERO } else { far };
            let through = corner + IVec3::new(random(9), random(9), random(9)) - 4;
            let step = IVec3::new(random(9), random(9), random(9)) - 4;
            if step == IVec3::ZERO {
                continue;
            }
            // Halves keep the ray on many edges at once.
            let origin = through.as_dvec3() - step.as_dvec3() * f64::from(random(9)) * 0.5;
            let dir = step.as_dvec3().normalize();
            let hit = |bounds| {
                let walk = local_walk(origin, dir, 1.0, bounds, 200.0)?;
                super::walk_grid(grid, walk, i32::MIN).map(|w| (w.cell, w.t))
            };
            let expected = hit(super::cell_range());
            assert_eq!(
                hit(grid.voxel_bounds().unwrap()),
                expected,
                "{origin} {dir}"
            );
            hits += u32::from(expected.is_some());
        }
    }
    assert!(hits > 5_000, "{hits} hits");
}

/// The same ray in exact integer arithmetic. Times are scaled by the product
/// of the direction's components.
#[test]
fn crossings_match_exact_arithmetic() {
    let mut random = random_numbers(7);
    for _ in 0..5_000 {
        // Powers of two, so `f64` is exact as well.
        let mut dir = [0_i64; 3];
        for d in &mut dir {
            *d = [0, 1, 2, 4][random(4) as usize] * (random(2) * 2 - 1);
        }
        if dir == [0; 3] {
            continue;
        }
        // In quarters of a voxel.
        let start: [i64; 3] = std::array::from_fn(|_| random(1200) - 600);
        let to_f64 = |v: [i64; 3]| DVec3::from_array(v.map(|v| v as f64));
        let mut walk = local_walk(
            to_f64(start) / 4.0,
            to_f64(dir),
            1.0,
            super::cell_range(),
            60.0,
        )
        .unwrap();
        // On a border the ray starts on the side it goes to.
        let mut cell: [i64; 3] = std::array::from_fn(|a| {
            if dir[a] < 0 {
                (start[a] - 1).div_euclid(4)
            } else {
                start[a].div_euclid(4)
            }
        });
        for _ in 0..300 {
            assert_eq!(
                walk.cell.to_array().map(i64::from),
                cell,
                "{start:?} {dir:?}"
            );
            // Time to the next face in sixteenths, X before Y before Z.
            let (time, axis) = (0..3)
                .filter(|&a| dir[a] != 0)
                .map(|a| {
                    let plane = 4 * (cell[a] + i64::from(dir[a] > 0));
                    ((plane - start[a]) * 4 / dir[a], a)
                })
                .min()
                .unwrap();
            if time > 60 * 16 {
                assert!(walk.advance().is_none());
                break;
            }
            walk.advance().unwrap();
            assert_eq!(walk.t, time as f64 / 16.0);
            cell[axis] += dir[axis].signum();
        }
    }
}

#[test]
fn a_nearly_still_axis_does_not_break_the_walk() {
    let scene = scene_with(&[IVec3::new(0, 0, 10)]);
    for tiny in [1e-308, 1e-310, 5e-324] {
        for x in [tiny, -tiny] {
            // Along the border at `x = 0` and through the middle.
            for origin in [DVec3::new(0.0, 0.5, 0.0), DVec3::new(0.5, 0.5, 0.0)] {
                let hit = scene.raycast(origin, DVec3::new(x, 0.0, 1.0), 20.0);
                let expected = (origin.x > 0.0 || x > 0.0).then_some(10.0);
                assert_eq!(hit.map(|h| h.t), expected, "{x} {origin}");
            }
        }
    }
}

#[test]
fn a_direction_too_long_to_measure_hits_nothing() {
    let scene = scene_with(&[IVec3::ZERO]);
    for dir in [DVec3::splat(1e200), DVec3::X * f64::INFINITY, DVec3::NAN] {
        let origin = DVec3::splat(0.5);
        assert!(scene.raycast(origin, dir, 5.0).is_none(), "{dir}");
        assert!(scene.resolve_voxel(origin, dir).is_none(), "{dir}");
    }
}

/// The first solid voxel on the way from `start` to `start + dir`, in exact
/// fractions. `start` is in quarters of a voxel. The end is inclusive.
fn exact_hit(solid: &[IVec3], start: [i64; 3], dir: [i64; 3]) -> Option<IVec3> {
    // On a border the ray starts on the side it goes to.
    let mut cell: [i64; 3] =
        std::array::from_fn(|a| (start[a] - i64::from(dir[a] < 0)).div_euclid(4));
    loop {
        let voxel = IVec3::from_array(cell.map(|c| c as i32));
        if solid.contains(&voxel) {
            return Some(voxel);
        }
        // `min_by` keeps the first of equal times: X before Y before Z.
        let (distance, speed, axis) = (0..3)
            .filter(|&a| dir[a] != 0)
            .map(|a| {
                let plane = 4 * (cell[a] + i64::from(dir[a] > 0));
                ((plane - start[a]).abs(), 4 * dir[a].abs(), a)
            })
            .min_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)))?;
        if distance > speed {
            return None;
        }
        cell[axis] += dir[axis].signum();
    }
}

#[test]
fn rays_in_any_direction_match_exact_fractions() {
    let voxels = [IVec3::new(0, 1, 10), IVec3::new(0, 2, 10)];
    let origin = DVec3::new(-3.0, 0.0, 10.5);
    let hit = scene_with(&voxels).raycast(origin, DVec3::new(3.0, 2.0, 0.0), 5.0);
    assert_eq!(hit.map(|h| h.voxel), Some(voxels[0]));
    let origin = DVec3::new(-40.0, 0.5, 10.5);
    let dir = DVec3::new(40.0, 9.0, 0.0);
    let hit = scene_with(&[IVec3::new(0, 9, 10)]).raycast(origin, dir, 41.0);
    assert_eq!(hit.map(|h| h.t), Some(41.0));

    let mut random = random_numbers(3);
    let (mut hits, mut misses) = (0, 0);
    for _ in 0..60 {
        let voxels: Vec<_> = (0..150)
            .map(|_| IVec3::new(random(12) as i32, random(12) as i32, random(12) as i32) - 6)
            .collect();
        let scene = scene_with(&voxels);
        for _ in 0..500 {
            let mut dir: [i64; 3] = std::array::from_fn(|_| random(41) - 20);
            dir[random(3) as usize] *= random(2);
            if dir == [0; 3] {
                continue;
            }
            // Halfway or at the end it is on a corner or in the middle of a
            // face, so faces are often reached together.
            let through: [i64; 3] = std::array::from_fn(|_| 2 * (random(25) - 12));
            let halves = 2 * (1 + random(2));
            let start = std::array::from_fn(|a| through[a] - halves * dir[a]);
            let expected = exact_hit(&voxels, start, dir);
            let to_f64 = |v: [i64; 3]| DVec3::from_array(v.map(|v| v as f64));
            let (origin, dir) = (to_f64(start) / 4.0, to_f64(dir));
            let hit = scene.raycast(origin, dir, dir.length());
            assert_eq!(hit.map(|h| h.voxel), expected, "{origin} {dir}");
            hits += u32::from(expected.is_some());
            misses += u32::from(expected.is_none());

            // Picking looks half a voxel ahead.
            let near = scene.resolve_voxel(origin, dir).map(|h| h.1);
            let same = scene.raycast(origin, dir, 0.5).map(|h| h.voxel);
            assert_eq!(near, same, "{origin} {dir}");
        }
    }
    assert!(
        hits > 5_000 && misses > 5_000,
        "{hits} hits, {misses} misses"
    );
}

/// Whole numbers from 0 to `n - 1`, the same on every run (xorshift).
fn random_numbers(mut state: u64) -> impl FnMut(u64) -> i64 {
    move |n| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n) as i64
    }
}

/// A scene with voxels of `size` world units.
fn scaled_scene(voxel: IVec3, size: f64) -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform {
        voxel_world_size: size,
        ..GridTransform::identity()
    });
    let grid = scene.grid_mut(id).unwrap();
    grid.set_voxel(voxel, Some(VoxColor(0x8011_2233)));
    scene
}

#[test]
fn short_fractional_directions_reach_their_world_limit() {
    let dir = DVec3::new(0.1, 0.3, 0.0);
    let origin = DVec3::new(-1.0, 0.5, 0.5);
    let scene = scene_with(&[IVec3::new(0, 3, 0)]);
    let hit = scene.raycast(origin, dir, 4.0).unwrap();
    assert_eq!(hit.world.x, 0.0);
    assert_eq!(scene.raycast(origin, dir, hit.t), Some(hit));
    assert!(scene.raycast(origin, dir, hit.t.next_down()).is_none());
}

#[test]
fn the_length_of_the_direction_does_not_move_the_limit() {
    let scene = scaled_scene(IVec3::Z, 0.6);
    let origin = DVec3::splat(0.3);
    for dir in [DVec3::Z, DVec3::Z * 5.0] {
        assert!(scene.raycast(origin, dir, 0.3).is_some(), "{dir}");
        assert!(scene.resolve_voxel(origin, dir).is_some(), "{dir}");
    }
    let scene = scene_with(&[IVec3::Z]);
    let (origin, dir) = (DVec3::new(0.5, 0.5, 0.0), DVec3::Z * 3.0);
    assert!(scene.raycast(origin, dir, 1.0_f64.next_down()).is_none());

    let scene = scene_with(&[IVec3::new(0, 1, 10)]);
    let (origin, limit) = (DVec3::new(-1.0, 0.5, 9.5), DVec3::ONE.length());
    for dir in [DVec3::ONE, DVec3::splat(3.0)] {
        assert!(scene.raycast(origin, dir, limit).is_some(), "{dir}");
        let nearer = scene.raycast(origin, dir, limit.next_down());
        assert!(nearer.is_none(), "{dir}");
    }
}

#[test]
fn a_longer_direction_gives_the_same_hit() {
    let mut random = random_numbers(7);
    let mut hits = 0;
    for (size, turn) in [(1.0, 0.0), (0.6, 0.0), (1.0, 0.7), (0.1, 2.0)] {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform {
            voxel_world_size: size,
            rotation: DQuat::from_rotation_z(turn),
            ..GridTransform::identity()
        });
        let grid = scene.grid_mut(id).unwrap();
        for _ in 0..200 {
            let voxel = IVec3::from_array(std::array::from_fn(|_| random(12) as i32 - 6));
            grid.set_voxel(voxel, Some(VoxColor(0x8011_2233)));
        }
        for _ in 0..4000 {
            let dir = DVec3::from_array(std::array::from_fn(|_| random(9) as f64 - 4.0));
            if dir == DVec3::ZERO {
                continue;
            }
            // Rays through corners and edges, from points that are rounded.
            let mut aim = DVec3::from_array(std::array::from_fn(|_| random(13) as f64 - 6.0));
            aim[random(3) as usize] += 0.3 * random(2) as f64;
            let origin = (aim - dir * 0.1 * (1 + random(60)) as f64) * size;
            let hit = scene.raycast(origin, dir, f64::INFINITY);
            let close = (aim - dir * 0.01 * (1 + random(9)) as f64) * size;
            let picked = scene.resolve_voxel(close, dir);
            for length in [3.0, 0.625, 49.0, 1_000_001.0] {
                let dir = dir * length;
                assert_eq!(scene.raycast(origin, dir, f64::INFINITY), hit);
                assert_eq!(scene.resolve_voxel(close, dir), picked, "{close} {dir}");
                if let Some(h) = hit
                    && h.t > 0.0
                {
                    assert_eq!(scene.raycast(origin, dir, h.t), hit, "{origin} {dir}");
                    assert_eq!(scene.raycast(origin, dir, h.t.next_down()), None);
                    hits += 1;
                }
            }
        }
    }
    assert!(hits > 10_000, "{hits}");
}

#[test]
fn the_length_of_a_known_way_is_the_limit() {
    let scene = scene_with(&[IVec3::ZERO]);
    let mut random = random_numbers(5);
    for _ in 0..20_000 {
        // To the corner of the voxel.
        let way = DVec3::from_array(std::array::from_fn(|_| (1 + random(4000)) as f64)) / 64.0;
        let (dir, limit) = (way * (1 + random(2000)) as f64, way.length());
        let at = |limit| scene.raycast(-way, dir, limit).map(|h| h.t);
        assert_eq!(at(limit), Some(limit), "{way} {dir}");
        assert_eq!(at(limit.next_down()), None, "{way} {dir}");
    }
}

/// `dir` is in whole numbers and has the length `len`. The ray enters voxel 0
/// through the face on `axis`, `gap` away, or a fraction of it for long gaps.
fn check_whole_distance(scene: &Scene, dir: [i64; 3], len: i64, axis: usize, gap: i64) {
    let size = scene.grids().next().unwrap().1.transform.voxel_world_size;
    let speed = dir[axis].abs();
    let distance = i128::from(gap) * i128::from(len);
    if speed == 0 || distance % i128::from(speed) != 0 {
        return;
    }
    let distance = distance / i128::from(speed);
    if distance >= 1 << 53 {
        return;
    }
    let unit = if gap < 1 << 20 { 1.0 } else { 0.5_f64.powi(36) };
    let (gap, distance) = (gap as f64 * unit, distance as f64 * unit);
    let dir = DVec3::from_array(dir.map(|d| d as f64));
    let t = gap / speed as f64;
    // Off the middle, so that rounding `origin` cannot reach an edge.
    let mut face = DVec3::splat(size * 0.5);
    let mut origin = face - dir * t;
    face[axis] = if dir[axis] > 0.0 { 0.0 } else { size };
    origin[axis] = face[axis] - gap.copysign(dir[axis]);
    let at = |limit| scene.raycast(origin, dir, limit).map(|h| (h.voxel, h.t));
    let hit = Some((IVec3::ZERO, distance));
    assert_eq!(at(distance), hit, "{origin} {dir}");
    assert_eq!(at(distance.next_down()), None, "{origin} {dir}");
}

#[test]
fn a_fractional_distance_matches_the_length_of_the_travelled_ray() {
    let dir = DVec3::new(3.0, 4.0, 0.0);
    let origin = DVec3::new(-7.0, 0.0, 0.5);
    let scene = scene_with(&[IVec3::new(0, 9, 0)]);
    // The true distance 35/3 cannot be represented. Use the same limit
    // as a caller measuring the displacement to the face.
    let limit = (dir * (7.0 / 3.0)).length();
    let hit = scene.raycast(origin, dir, limit).unwrap();
    assert_eq!(hit.t, limit);
    assert_eq!(hit.world, DVec3::new(0.0, 28.0 / 3.0, 0.5));
}

#[test]
fn a_distance_without_rounding_is_reported_as_it_is() {
    let scene = scene_with(&[IVec3::new(0, 3, 10)]);
    let (origin, dir) = (DVec3::new(-1.0, 0.5, 10.5), DVec3::new(5.0, 14.0, 2.0));
    assert_eq!(scene.raycast(origin, dir, 3.0).map(|h| h.t), Some(3.0));
    let scene = scene_with(&[IVec3::new(0, 5, 26)]);
    let (origin, dir) = (DVec3::new(-3.0, 0.25, 0.25), DVec3::new(5.0, 8.0, 44.0));
    assert!(scene.raycast(origin, dir, 27.0_f64.next_down()).is_none());

    let scenes = [1.0, 3.0, 5.0, 7.0, 10.0].map(|size| scaled_scene(IVec3::ZERO, size));
    let mut random = random_numbers(11);
    for (a, b, c) in (0..5832).map(|i| (i % 18, i / 18 % 18, i / 324)) {
        // Every whole-number box with a whole diagonal has this form.
        let len = a * a + b * b + c * c;
        let sides = [a * a - b * b - c * c, 2 * a * b, 2 * a * c];
        if len == 0 {
            continue;
        }
        for axis in 0..3 {
            let flip = [random(2), random(2), random(2)].map(|side| 2 * side - 1);
            let dir = std::array::from_fn(|i| sides[(i + axis) % 3] * flip[i]);
            // The last one needs almost all digits of an `f64`.
            let long = (1 << 42) / len * dir[axis].abs() + dir[axis].abs() * random(1 << 30);
            for gap in [1, 2, 3, 7, 30, 1 + random(100_000), long] {
                let scene = &scenes[random(5) as usize];
                if gap > 0 {
                    check_whole_distance(scene, dir, len, axis, gap);
                }
            }
        }
    }
    // Triangles with squares that no longer fit an `f64`.
    for _ in 0..2_000 {
        let (m, n) = (1 + random(30_000_000), 1 + random(30_000_000));
        let dir = [m * m - n * n, 2 * m * n, 0];
        if m != n {
            check_whole_distance(&scenes[0], dir, m * m + n * n, 1, dir[1]);
        }
    }
}

fn check_line_of_sight(scene: &Scene, eye: DVec3, way: DVec3) {
    for dir in [way, way * 0.25] {
        let at = |limit| scene.raycast(eye, dir, limit).map(|h| h.t);
        assert_eq!(at(way.length()), Some(way.length()), "{eye} {way}");
        assert_eq!(at(way.length().next_down()), None, "{eye} {way}");
    }
}

#[test]
fn the_length_of_a_line_of_sight_is_the_limit() {
    let scene = scene_with(&[IVec3::new(0, 0, 10)]);
    let mut random = random_numbers(13);
    let mut part = || random(1 << 53) as f64 / (1_u64 << 53) as f64;
    let mut long = 0;
    for _ in 0..20_000 {
        let target = DVec3::new(0.0, 0.1 + 0.8 * part(), 10.1 + 0.8 * part());
        let eye = DVec3::new(-20.0 * part() - 1.0, 9.0 * part(), 9.0 * part());
        let way = target - eye;
        check_line_of_sight(&scene, eye, way);
        // Its true length, 5 parts, can need one digit more than an `f64` has.
        // Without that, the true length counts and not the rounded one.
        let part = (part() * 2.0_f64.powi(51)).trunc() * 2.0_f64.powi(-49);
        let way = DVec3::new(part * 4.0, 0.0, part * 3.0);
        let eye = DVec3::new(-way.x, 0.5, 10.0 - way.z);
        if part.mul_add(5.0, -(part * 5.0)) != 0.0 {
            assert_eq!(10.0 - eye.z, way.z);
            long += 1;
            check_line_of_sight(&scene, eye, way);
        }
    }
    assert!(long > 1000, "{long}");
}

/// The way from the eye to the face needs more digits than an `f64` has. The
/// caller sees it rounded, and so does the ray.
#[test]
fn a_line_of_sight_from_a_finer_point_reaches_its_limit() {
    let scene = scene_with(&[IVec3::new(200, 0, 0)]);
    let mut random = random_numbers(19);
    let mut rounded = 0;
    for _ in 0..5_000 {
        // About (200, 150, 0), with a length of 5 parts.
        let part = 50.0 - random(1 << 20) as f64 * 2.0_f64.powi(-45);
        let eye = DVec3::new(200.0 - part * 4.0 + 1e-18, 0.5 - part * 3.0, 0.5);
        let way = DVec3::new(200.0, 0.5, 0.5) - eye;
        if way == DVec3::new(part * 4.0, part * 3.0, 0.0) && eye.x != 200.0 - part * 4.0 {
            check_line_of_sight(&scene, eye, way);
            // Here the exact length of the rounded way would be wrong.
            let exact = part.mul_add(5.0, -(part * 5.0)) == 0.0;
            rounded += u32::from(exact && way.length() != part * 5.0);
        }
    }
    assert!(rounded > 100, "{rounded}");
}

/// The ray leaves the largest `y` just before it reaches the smallest `x`.
#[test]
fn a_ray_past_the_corner_of_all_cells_hits_nothing() {
    let scene = scene_with(&[IVec3::new(i32::MIN, i32::MAX, 0)]);
    let (edge, way) = (2.0_f64.powi(31), 2.0_f64.powi(30));
    let hit = |y| {
        scene.raycast(
            DVec3::new(-edge - way, y, 0.5),
            DVec3::ONE.with_z(0.0),
            1e12,
        )
    };
    let inside = edge - way;
    assert!(hit(inside).is_some());
    assert!(hit(inside.next_down()).is_some());
    assert_eq!(hit(edge.next_up() - way), None);
}

#[test]
fn distant_rays_do_not_clamp_to_the_last_cell() {
    let size = 0.5;
    let far = 2.0_f64.powi(52);
    let edge = 2.0_f64.powi(31);
    for (sign, y) in [(1.0, i32::MAX), (-1.0, i32::MIN)] {
        let target = IVec3::new(0, y, 0);
        let scene = scaled_scene(target, size);
        let hit = |offset| {
            let origin = DVec3::new(-far, sign * (edge + offset - far), 0.5) * size;
            scene.raycast(origin, DVec3::new(1.0, sign, 0.0), 1e16)
        };
        // X crosses first on the edge. One cell farther out, Y has already left.
        assert_eq!(hit(0.0).unwrap().voxel, target);
        assert_eq!(hit(1.0), None);
    }
}

#[test]
fn a_direction_becomes_the_shortest_whole_one() {
    let check = |dir: [f64; 3], expected: [f64; 3]| {
        assert_eq!(super::shortest(dir.into()), expected.into());
    };
    check([15.0, -10.0, 0.0], [3.0, -2.0, 0.0]);
    check([0.0, 0.0, -12.0], [0.0, 0.0, -1.0]);
    check([0.75, 1.5, 3.0], [1.0, 2.0, 4.0]);
    // Too long for whole numbers, then only the odd factor goes.
    check([0.1, 0.7, 0.3], [0.1, 0.7, 0.3]);
    let tiny = f64::from_bits(1);
    check([3.0, tiny * 9.0, 0.0], [1.0, tiny * 3.0, 0.0]);
    check([tiny * 9.0, tiny * 3.0, 0.0], [3.0, 1.0, 0.0]);
}

#[test]
fn whole_distances_are_exact_at_the_limit() {
    let voxel = IVec3::new(0, 0, 10);
    let scene = scene_with(&[voxel]);
    for (a, b, c) in [
        (3, 4, 5),
        (12, 5, 13),
        (40, 9, 41),
        (15, 8, 17),
        (21, 20, 29),
    ] {
        for multiple in 1..60 {
            for quarters in 1..12 {
                let along = DVec3::new(f64::from(a), f64::from(b), 0.0);
                let part = f64::from(quarters) / 4.0;
                // It enters through the X face, in the middle of it.
                let origin = DVec3::new(0.0, 0.5, 10.5) - along * part;
                let distance = f64::from(c) * part;
                let dir = along * f64::from(multiple);
                let at = |limit| scene.raycast(origin, dir, limit).map(|h| h.t);
                assert_eq!(at(distance), Some(distance), "{origin} {dir}");
                assert_eq!(at(distance.next_down()), None, "{origin} {dir}");
            }
        }
    }
}

/// The first voxel on a ray in exact whole numbers, found without a walk: a ray
/// is in a voxel between its last way in and its first way out. Faces are
/// `size` apart. A time is a fraction, X before Y before Z when equal.
fn first_voxel(voxels: &[IVec3], size: i64, start: [i64; 3], dir: [i64; 3]) -> Option<IVec3> {
    type Crossing = (i128, i128, usize);
    let earlier = |a: &Crossing, b: &Crossing| {
        let order = (a.0 * b.1).cmp(&(b.0 * a.1));
        order.then(a.2.cmp(&b.2))
    };
    let crossing = |axis: usize, face: i64| -> Crossing {
        let gap = i128::from(face - start[axis]) * i128::from(dir[axis].signum());
        (gap, i128::from(dir[axis].abs()), axis)
    };
    let entry = |voxel: IVec3| -> Option<Crossing> {
        let (mut ins, mut outs) = (vec![(0, 1, 0)], vec![]);
        for (axis, cell) in voxel.to_array().into_iter().enumerate() {
            let (low, high) = (i64::from(cell) * size, i64::from(cell + 1) * size);
            match dir[axis] {
                0 if (low..high).contains(&start[axis]) => {}
                0 => return None,
                d => {
                    let (near, far) = if d > 0 { (low, high) } else { (high, low) };
                    let way_in = crossing(axis, near);
                    ins.extend((way_in.0 > 0).then_some(way_in));
                    outs.push(crossing(axis, far));
                }
            }
        }
        let last_in = ins.into_iter().max_by(earlier)?;
        let first_out = outs.into_iter().min_by(earlier)?;
        (first_out.0 > 0 && earlier(&last_in, &first_out).is_lt()).then_some(last_in)
    };
    let entries = voxels.iter().filter_map(|&v| Some((entry(v)?, v)));
    entries.min_by(|a, b| earlier(&a.0, &b.0)).map(|(_, v)| v)
}

/// Rays that pass edges and corners as closely as `f64` can tell.
#[test]
fn rays_next_to_edges_match_exact_whole_numbers() {
    let mut random = random_numbers(17);
    let (mut hits, mut misses) = (0, 0);
    for size in [1, 3, 5, 7, 10] {
        for _ in 0..8 {
            // On both sides of a chunk corner and of the origin.
            let voxels: Vec<_> = (0..60)
                .map(|i| {
                    let corner = crate::addr::CHUNK_SIZE * (i % 2);
                    corner + IVec3::from_array(std::array::from_fn(|_| random(6) as i32 - 3))
                })
                .collect();
            let mut scene = Scene::new();
            let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, size as f64));
            for &voxel in &voxels {
                let grid = scene.grid_mut(id).unwrap();
                grid.set_voxel(voxel, Some(VoxColor(0x8011_2233)));
            }
            for _ in 0..1000 {
                let corner = voxels[random(60) as usize].to_array().map(i64::from);
                // Whole numbers of a unit that use all digits of an `f64`. Far
                // away from anywhere, or close to 0 with much finer digits
                // than the way to the voxel has.
                let near = random(2) == 0;
                let (digits, dir, back) = if near {
                    let dir = corner.map(|c| c + random(5) - 2);
                    (50, dir, size * (995 + random(10)))
                } else {
                    let dir = std::array::from_fn(|_| random(2001) - 1000);
                    (43, dir, 1 + random(100))
                };
                if dir == [0; 3] {
                    continue;
                }
                // Rounding this leaves the edge by less than a unit.
                let start: [i64; 3] = std::array::from_fn(|a| {
                    let way = (i128::from(dir[a] * back) << digits) / 1000;
                    ((corner[a] * size) << digits) - i64::try_from(way).unwrap()
                });
                let unit = 0.5_f64.powi(digits);
                let expected = first_voxel(&voxels, size << digits, start, dir);
                let to_f64 = |v: [i64; 3]| DVec3::from_array(v.map(|v| v as f64));
                let (origin, dir) = (to_f64(start) * unit, to_f64(dir));
                if (0..3).any(|a| (origin[a] / unit) as i64 != start[a]) {
                    continue;
                }
                let hit = scene.raycast(origin, dir, f64::INFINITY);
                assert_eq!(hit.map(|h| h.voxel), expected, "{size} {origin} {dir}");
                hits += u32::from(expected.is_some());
                misses += u32::from(expected.is_none());
            }
        }
    }
    assert!(hits > 5_000 && misses > 1_000, "{hits} {misses}");
}

#[test]
fn the_sign_of_a_sum_survives_cancellation() {
    let x = 1.0 + f64::EPSILON;
    assert_eq!(super::sum_products([(x, x), (-x, x)]), 0.0);
    assert_eq!(
        super::sum_products([(x, x), (-1.0, 1.0 + 2.0 * f64::EPSILON)]),
        f64::EPSILON.powi(2)
    );
    let sign = |terms: [f64; 8]| {
        super::sum_products(terms.map(|x| (x, 1.0)))
            .partial_cmp(&0.0)
            .unwrap()
    };
    use std::cmp::Ordering::{Equal, Greater, Less};
    let (big, tiny) = (1e100, 1e-100);
    assert_eq!(sign([big, 1.0, -tiny, 0.0, -big, 0.0, -1.0, 0.0]), Less);
    assert_eq!(sign([tiny, big, 1.0, -big, -1.0, 0.0, 0.0, 0.0]), Greater);
    assert_eq!(sign([0.1, 0.2, 0.3, -0.3, -0.2, -0.1, big, -big]), Equal);
}

#[test]
fn translated_faces_obey_the_inclusive_world_range() {
    // All three grids place the same voxel at world (0, 0, 0).
    for x in [0, 2, 1024] {
        let grid = GridTransform::at(-DVec3::X * f64::from(x));
        let (scene, _) = scene_with_grid(grid, &[IVec3::new(x, 0, 0)]);
        for distance in [0.1_f64, 0.3] {
            let from = DVec3::new(-distance, 0.5, 0.5);
            let cast = |limit| scene.raycast(from, DVec3::X, limit);
            assert_eq!(cast(distance).map(|h| h.t), Some(distance), "offset {}", -x);
            assert!(cast(distance.next_down()).is_none());
        }
    }
}

#[test]
fn shortening_a_ray_cannot_replace_the_nearest_hit_with_a_farther_one() {
    let grid = GridTransform::at(-DVec3::X * 1024.0);
    let (mut scene, near) = scene_with_grid(grid, &[IVec3::new(1024, 0, 0)]);
    let far = scene.add_grid(GridTransform::at(DVec3::X * 1.0e-14));
    scene
        .grid_mut(far)
        .unwrap()
        .set_voxel(IVec3::ZERO, Some(VoxColor(0x80_ab_cd_ef)));
    let from = DVec3::new(-0.1, 0.5, 0.5);
    let cast = |limit| scene.raycast(from, DVec3::X, limit).unwrap();
    let hit = cast(1.0);
    assert_eq!(hit.grid, near);
    assert_eq!(cast(0.100_000_000_000_015), hit);
}

#[test]
fn translating_grid_coordinates_preserves_x_before_y() {
    for shift in [0, 1024] {
        let grid = GridTransform::at(-DVec3::X * f64::from(shift));
        let x_first = IVec3::new(shift, -1, 0);
        let y_first = IVec3::new(shift - 1, 0, 0);
        let (scene, id) = scene_with_grid(grid, &[x_first, y_first]);
        let from = DVec3::new(-0.1, -0.1, 0.5);
        let dir = DVec3::new(1.0, 1.0, 0.0);
        let hit = scene.raycast(from, dir, 2.0).unwrap();
        assert_eq!(hit.voxel, x_first);
        assert_eq!(scene.resolve_voxel(from, dir), Some((id, x_first)));
    }
}

#[test]
fn translated_distance_rounds_once_when_both_subtractions_lose_precision() {
    // Translating the start and subtracting it from the face each round.
    let (scene, _) = scene_with_grid(GridTransform::at(-DVec3::X), &[IVec3::new(2, 0, 0)]);
    for x in [-0.09, -0.16] {
        let from = DVec3::new(x, 0.5, 0.5);
        let distance = 1.0 - x;
        let cast = |limit| scene.raycast(from, DVec3::X, limit);
        assert_eq!(cast(distance).map(|h| h.t), Some(distance));
        assert!(cast(distance.next_down()).is_none());
    }
}

#[test]
fn translated_diagonal_keeps_an_exact_distance() {
    // The direction has length 3. Translation rounds the starting X, but
    // the exact gap and the distance both fit in an f64.
    let grid = GridTransform::at(-DVec3::X * 1024.0);
    let (scene, _) = scene_with_grid(grid, &[IVec3::new(1024, 0, 0)]);
    let from = DVec3::new(-0.001, 0.5, 0.5);
    let dir = DVec3::new(2.0, 1.0, 2.0);
    let cast = |limit| scene.raycast(from, dir, limit).map(|h| h.t);
    assert_eq!(cast(0.0015), Some(0.0015));
    assert!(cast(0.0015_f64.next_down()).is_none());
}

#[test]
fn translated_starts_stay_on_the_right_side_of_both_faces() {
    // At this shift both sides of the face round to the same local origin.
    let tiny = 1.0e-14_f64;
    for shift in [1024, 1025, -1024, -1025] {
        for sign in [1, -1] {
            let grid = GridTransform::at(-DVec3::X * f64::from(shift));
            let cell = IVec3::new(shift - i32::from(sign < 0), 0, 0);
            let (scene, _) = scene_with_grid(grid, &[cell]);
            let inward = DVec3::X * f64::from(sign);
            let face = DVec3::new(0.0, 0.5, 0.5);
            let inside = face + tiny * inward;
            let outside = face - tiny * inward;
            let cast = |pos, dir, limit| scene.raycast(pos, dir, limit).map(|h| (h.voxel, h.t));
            assert_eq!(cast(inside, DVec3::Y, 100.0), Some((cell, 0.0)));
            assert_eq!(cast(inside, -inward, 100.0), Some((cell, 0.0)));
            assert_eq!(cast(outside, DVec3::Y, 100.0), None);
            assert_eq!(cast(outside, -inward, 100.0), None);
            assert_eq!(cast(outside, inward, tiny.next_down()), None);
            assert_eq!(cast(outside, inward, tiny), Some((cell, tiny)));
        }
    }
}

#[test]
fn translated_distant_ray_keeps_its_height_on_a_rotated_grid() {
    // Half a turn about (1, 1, sqrt(2)) keeps the ray parallel to local XY.
    // The grid shift contributes all of local Z. 3 * sqrt(2) is in cell 4.
    let grid = GridTransform {
        rotation: DQuat::from_xyzw(0.5, 0.5, std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ..GridTransform::at(DVec3::new(-3.0, -3.0, 0.0))
    };
    let target = IVec3::new(0, -1, 4);
    let (scene, _) = scene_with_grid(grid, &[target]);
    let dir = DVec3::new(-1.0, 1.0, 0.0);
    for distance in [128.0, 2.0_f64.powi(60)] {
        let hit = scene.raycast(-dir * distance, dir, f64::INFINITY);
        assert_eq!(hit.map(|h| h.voxel), Some(target), "{distance}");
    }
}
