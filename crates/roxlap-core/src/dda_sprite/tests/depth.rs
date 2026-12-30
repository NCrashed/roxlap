use glam::DVec3;

use super::*;
use crate::dda::{CpuPointLight, WorldOccluder};

#[test]
fn terrain_rejects_opaque_hits_before_shadow_queries() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Queries(AtomicUsize);
    impl WorldOccluder for Queries {
        fn occluded_world(&self, _: DVec3, _: Vec3, _: f32) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    let queries = Queries(AtomicUsize::new(0));
    let table = MaterialTable::new();
    let shade = SpriteShade {
        lights: sun([0.0, -1.0, 0.0]),
        shadow: Some(&queries),
        ..shade_with(&table, 0)
    };
    let dense = cube(8, COPPER);
    let mut frame = Frame::new(GREY, 10.0);
    assert_eq!(frame.draw(&dense, 40.0, shade), 0);
    assert_eq!(queries.0.load(Ordering::Relaxed), 0);

    let written = frame.draw_posed(&dense, 40.0, IDENTITY, SPRITE_FLAG_NO_Z, Some(shade));
    assert!(written > 0);
    assert!(queries.0.load(Ordering::Relaxed) > 0);
    assert_eq!(frame.zb[CENTRE], 36.0);
}

#[test]
fn a_surface_at_the_near_plane_draws_once_and_loses_depth_ties() {
    // A single voxel also exercises the scalar path on AVX2 hosts.
    let dense = cube(1, COPPER);
    let mut frame = Frame::new(GREY, f32::INFINITY);
    assert_eq!(frame.draw_posed(&dense, 1.25, IDENTITY, 0, None), 0);
    // The ray enters the glass before the near plane and exits without
    // reaching a visible layer. It must not count as a written pixel.
    let glass = palette(Material::alpha_blend(128));
    assert_eq!(frame.draw(&dense, 1.25, shade_with(&glass, 1)), 0);
    assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
    let mut at_plane = frame.clone();
    assert!(at_plane.draw(&dense, 1.5, shade_with(&glass, 1)) > 0);
    assert_ne!(at_plane.fb[CENTRE], GREY);
    let written = frame.draw_posed(&dense, 1.5, IDENTITY, 0, None);
    assert_eq!(frame.zb[CENTRE], 1.0);
    assert_eq!(
        written as usize,
        frame.zb.iter().filter(|z| z.is_finite()).count()
    );
    assert_eq!(frame.draw_posed(&dense, 1.5, IDENTITY, 0, None), 0);
}

#[test]
fn glass_needs_a_forward_ray_to_measure_visible_depth() {
    let glass = palette(Material::volumetric(128));
    let dense = cube(1, COPPER);
    let [s, h, f] = IDENTITY;
    let mut frame = Frame::new(GREY, 50.0);
    // Only the centre ray intersects at these focal lengths.
    for (hz, expected) in [(1e-6, 0), (2e-6, 1)] {
        let projection = OpticastSettings { hz, ..settings() };
        let written = draw_sprite_dense_shaded(
            &mut frame.fb,
            &mut frame.zb,
            SIZE as usize,
            SIZE,
            SIZE,
            &cam_looking_y(),
            &projection,
            &dense,
            [0.0, 4.0, 0.0],
            s,
            h,
            f,
            0,
            Some(shade_with(&glass, 1)),
        );
        assert_eq!(written, expected);
    }
}

#[test]
fn clipped_glass_counts_only_visible_pixels_and_preserves_row_padding() {
    let (width, height, pitch) = (29, 17, 35usize);
    let projection = OpticastSettings::for_oracle_framebuffer(width, height);
    let glass = palette(Material::alpha_blend(128));
    let [s, h, f] = IDENTITY;
    let mut fb = vec![GREY; pitch * height as usize];
    let mut zb = vec![50.0; fb.len()];
    let written = draw_sprite_dense_shaded(
        &mut fb,
        &mut zb,
        pitch,
        width,
        height,
        &cam_looking_y(),
        &projection,
        &pane(COPPER),
        [0.0, 5.0, 0.0],
        s,
        h,
        f,
        0,
        Some(shade_with(&glass, 1)),
    );
    assert_eq!(written, width * height);
    for row in fb.chunks_exact(pitch) {
        let (image, padding) = row.split_at(width as usize);
        assert!(image.iter().all(|&p| p != GREY));
        assert!(padding.iter().all(|&p| p == GREY));
    }
    assert!(zb.iter().all(|&z| z == 50.0));
}

#[test]
fn sprite_respects_the_zbuffer_unless_told_not_to() {
    let dense = cube(8, COPPER);
    let glass = palette(Material::alpha_blend(128));
    let near = Frame::new(GREY, 10.0);
    // The sprite starts at depth 36.
    for shade in [None, Some(shade_with(&glass, 1))] {
        let mut frame = near.clone();
        assert_eq!(frame.draw_posed(&dense, 40.0, IDENTITY, 0, shade), 0);
        assert_eq!(frame, near, "hidden behind nearer terrain");

        let mut frame = Frame::new(GREY, 100.0);
        frame.draw_posed(&dense, 40.0, IDENTITY, 0, shade);
        assert_ne!(frame.fb[CENTRE], GREY, "in front of farther terrain");

        let mut frame = near.clone();
        frame.draw_posed(&dense, 40.0, IDENTITY, SPRITE_FLAG_NO_Z, shade);
        assert_ne!(frame.fb[CENTRE], GREY, "NO_Z ignores the terrain");
    }
}

/// Rows of a big sprite are drawn in parallel; how they are split must
/// not show, neither in the colours nor through the face cache.
#[test]
fn thread_count_does_not_change_the_image() {
    let speckled = SpriteDense::from_kv6(&Kv6::from_fn(16, 16, 16, |x, y, z| {
        ((x * 7 + y * 13 + z * 29) % 5 < 3).then_some(VoxColor(x << 20 | y << 12 | z << 4 | 15))
    }));
    let light = CpuPointLight {
        pos: [3.0, 2.0, -4.0],
        color: [1.0; 3],
        intensity: 2.0,
        radius: 40.0,
        casts_shadow: false,
        spot_dir: [0.0; 3],
        cos_inner: -1.0,
        cos_outer: -1.0,
    };
    let glass = palette(Material::alpha_blend(128));
    for material in [0, 1] {
        let draw = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            pool.build().unwrap().install(|| {
                let mut shade = shade_with(&glass, material);
                shade.lights = CpuLights {
                    enabled: true,
                    points: std::slice::from_ref(&light),
                    ambient: [0.2; 3],
                    ..CpuLights::default()
                };
                let mut frame = Frame::new(GREY, f32::INFINITY);
                // Close enough to fill the screen.
                frame.draw(&speckled, 14.0, shade);
                frame
            })
        };
        assert!(draw(1) == draw(4), "material {material}");
    }
}
