use super::{first_solid_near, voxel_dda};
use crate::{GridTransform, Scene, VoxColor};
use glam::{DVec3, IVec3};

fn scene_with(voxels: &[IVec3]) -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    for &voxel in voxels {
        grid.set_voxel(voxel, Some(VoxColor(0x80_ab_cd_ef)));
    }
    scene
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
                let start = || super::Walk::new(origin, dir, bounds, f64::INFINITY).unwrap();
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
        super::Walk::new(DVec3::new(x, -1.0, 2.0), DVec3::Y, bounds, 8.0)
            .map(|w| (w.cell, w.t, w.end))
    };
    assert_eq!(segment(0.0), Some((IVec3::new(0, 0, 2), 1.0, 5.0)));
    assert_eq!(segment(-1.0), None);
    assert_eq!(segment(4.0), None);
}

#[test]
fn invalid_local_rays_cannot_start_a_walk() {
    let bounds = (DVec3::ZERO, DVec3::ONE);
    let start = |o, d, limit| super::Walk::new(o, d, bounds, limit);
    assert!(start(DVec3::ZERO, DVec3::ZERO, 1.0).is_none());
    assert!(start(DVec3::NAN, DVec3::X, 1.0).is_none());
    assert!(start(DVec3::ZERO, DVec3::NAN, 1.0).is_none());
    assert!(start(DVec3::ZERO, DVec3::X, f64::NAN).is_none());
}

/// The short walk agrees with the full one, also on voxel borders, exact
/// diagonals and chunk borders.
#[test]
fn first_solid_near_agrees_with_the_full_walk() {
    let mut state = 1_u64;
    let mut random = |n: u64| {
        // Xorshift.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n) as i32
    };
    let mut voxel = || IVec3::new(random(8), random(8), random(8)) + IVec3::new(124, -4, 252);
    let solid: Vec<_> = (0..200).map(|_| voxel()).collect();
    let scene = scene_with(&solid);
    let (_, grid) = scene.grids().next().unwrap();
    let mut hits = 0;
    for i in 0..20_000 {
        // Every other start lies on quarters, so on borders too.
        let steps = if i % 2 == 0 { 32 } else { 1 << 20 };
        let mut coordinate = || f64::from(random(steps)) * 8.0 / steps as f64;
        let start = DVec3::new(coordinate(), coordinate(), coordinate());
        let origin = start + DVec3::new(124.0, -4.0, 252.0);
        let dir = IVec3::new(random(5), random(5), random(5)) - 2;
        if dir == IVec3::ZERO {
            continue;
        }
        let dir = dir.as_dvec3().normalize();
        let limit = f64::from(random(16)) / 32.0;
        let near = first_solid_near(grid, origin, dir, limit);
        let full = voxel_dda(grid, origin, dir, limit, i32::MIN);
        assert_eq!(
            near.map(|(voxel, _)| voxel),
            full.map(|(voxel, _)| voxel),
            "from {origin} along {dir}, limit {limit}"
        );
        if let (Some((_, a)), Some((_, b))) = (near, full) {
            assert!((a - b).abs() < 1e-9);
            hits += 1;
        }
    }
    assert!(hits > 5_000, "{hits} hits");
}
