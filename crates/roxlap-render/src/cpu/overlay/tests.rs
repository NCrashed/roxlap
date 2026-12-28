//! Exercise the world-space overlays on a real in-memory CPU frame.
use super::{ClipVert, CpuBackend, NEAR_Z, blend_rgb, clip_near, clip_segment};
use crate::{FrameParams, Line3, OverlayColor, RenderOptions, SceneState, images::QuadDraw};
use glam::{Vec2, Vec3};
use roxlap_core::{Camera, opticast::OpticastSettings};
use roxlap_scene::Scene;

const CAMERA: Camera = Camera {
    pos: [0.; 3],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
};
const WIDTH: usize = 16;
// Top row red/green, bottom row blue/white.
const CORNERS: [u8; 16] = [
    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
];
const BG: u32 = 0x0010_2030;
const RED: u32 = 0x00ff_0000;

fn backend() -> CpuBackend {
    CpuBackend::assemble(
        Box::new(crate::cpu::Shown::default()),
        (16, 12),
        &RenderOptions::default(),
    )
}

fn frame() -> CpuBackend {
    let mut cpu = backend();
    let mut settings = OpticastSettings::for_oracle_framebuffer(16, 12);
    settings.hz = 8.;
    cpu.render(
        &mut Scene::new(),
        &CAMERA,
        &FrameParams::new(&settings),
        &SceneState::default(),
    );
    cpu.framebuffer.fill(BG);
    cpu
}

fn line(a: [f64; 3], b: [f64; 3]) -> Line3 {
    Line3 {
        a,
        b,
        color: OverlayColor(0xffff_0000),
        width_px: 1.,
        depth_test: true,
    }
}

fn quad(image: usize) -> QuadDraw {
    QuadDraw {
        corners: [[-4., -4., 8.], [4., -4., 8.], [-4., 4., 8.], [4., 4., 8.]],
        image,
        tint: OverlayColor(0xffff_ffff),
        depth_test: true,
        alpha_cutoff: 0.,
    }
}

fn changed(cpu: &CpuBackend) -> Vec<(usize, usize)> {
    cpu.framebuffer
        .iter()
        .enumerate()
        .filter(|(_, c)| **c != BG)
        .map(|(i, _)| (i % WIDTH, i / WIDTH))
        .collect()
}

#[test]
fn no_projection_or_truncated_buffers_leave_the_frame_untouched() {
    let mut cpu = backend();
    assert_eq!(cpu.project_point(&CAMERA, [1., 0., 5.]), None);
    let tex = cpu.upload_image(&[255; 4], 1, 1);
    for (dims, hz, pixels, depths) in [
        ((16, 12), 0., 192, 192),
        ((0, 12), 8., 192, 192),
        ((16, 0), 8., 192, 192),
        ((16, 12), 8., 191, 192),
        ((16, 12), 8., 192, 191),
    ] {
        cpu.last_dims = dims;
        cpu.last_hxyz = (8., 6., hz);
        if dims.0 == 0 || dims.1 == 0 || hz == 0. {
            assert_eq!(cpu.project_point(&CAMERA, [0., 0., 1.]), None);
        }
        cpu.framebuffer = vec![BG; pixels];
        cpu.zbuffer = vec![f32::INFINITY; depths];
        cpu.draw_lines(&CAMERA, &[line([-2., 0., 8.], [2., 0., 8.])]);
        cpu.draw_images(&CAMERA, &[quad(tex)]);
        assert!(changed(&cpu).is_empty());
    }
}

#[test]
fn projection_uses_the_camera_and_returns_window_coordinates() {
    let mut cpu = frame();
    cpu.current_dims = (48, 24);
    let camera = Camera {
        pos: [1., 2., 3.],
        ..CAMERA
    };
    assert_eq!(cpu.project_point(&camera, [3., 1., 7.]), Some((36., 8.)));
    assert_eq!(
        cpu.project_point(&camera, [1., 2., 3.0625]),
        Some((24., 12.))
    );
    assert_eq!(cpu.project_point(&camera, [1., 2., 3.05]), None);
}

#[test]
fn lines_interpolate_reciprocal_depth_and_keep_the_world_depth() {
    let mut cpu = frame();
    let mut l = line([-2., 0., 4.], [4., 0., 8.]);
    cpu.zbuffer.fill(5.);
    cpu.zbuffer[6 * WIDTH + 4] = 3.5; // exactly on the bias boundary
    let depths = cpu.zbuffer.clone();
    cpu.draw_lines(&CAMERA, &[l]);
    // The projected midpoint has depth 16/3, not the arithmetic mean 6.
    assert_eq!(changed(&cpu), (4..=8).map(|x| (x, 6)).collect::<Vec<_>>());
    assert_eq!(cpu.zbuffer, depths);
    l.depth_test = false;
    cpu.draw_lines(&CAMERA, &[l]);
    assert_eq!(changed(&cpu), (4..=12).map(|x| (x, 6)).collect::<Vec<_>>());
}

#[test]
fn clipping_the_start_or_end_of_a_line_keeps_the_same_visible_span() {
    let a = [0., 0., -1.];
    let b = [4., 0., 8.];
    for l in [line(a, b), line(b, a)] {
        let mut cpu = frame();
        cpu.draw_lines(&CAMERA, &[line(a, [1., 0., 0.01]), l]);
        assert_eq!(changed(&cpu), vec![(12, 6), (13, 6), (14, 6), (15, 6)]);
    }
}

#[test]
fn line_width_blend_and_viewport_edges() {
    let mut cpu = frame();
    let mut stroke = line([-8., -8., 8.], [-8., 8., 8.]);
    stroke.width_px = 2.;
    stroke.color = OverlayColor(0x80e0_4020);
    let mut invisible = line([-3., 0., 8.], [3., 0., 8.]);
    invisible.color = OverlayColor(0x00ff_ffff);
    cpu.draw_lines(&CAMERA, &[stroke, invisible]);
    for row in cpu.framebuffer.as_chunks::<WIDTH>().0 {
        assert_eq!(&row[..2], &[0x0078_3027; 2]);
        assert!(row[2..].iter().all(|&c| c == BG));
    }
}

#[test]
fn quads_respect_texture_orientation_depth_and_dropped_images() {
    let mut cpu = frame();
    let tex = cpu.upload_image(&CORNERS, 2, 2);
    let mut q = quad(tex);
    cpu.zbuffer[3 * WIDTH + 5] = 7.5;
    cpu.zbuffer[8 * WIDTH + 10] = 7.4;
    cpu.draw_images(&CAMERA, &[quad(100), q]);
    let at = |x: usize, y: usize| cpu.framebuffer[y * WIDTH + x];
    assert_eq!(
        [at(5, 3), at(10, 3), at(5, 8), at(10, 8)],
        [RED, 0xff00, 0xff, BG]
    );
    q.depth_test = false;
    q.tint = OverlayColor(0xff12_3456);
    cpu.draw_images(&CAMERA, &[q]);
    assert_eq!(cpu.framebuffer[8 * WIDTH + 10], 0x0012_3456);
    cpu.drop_image(tex);
    cpu.framebuffer.fill(BG);
    cpu.draw_images(&CAMERA, &[q]);
    assert!(changed(&cpu).is_empty());
}

#[test]
fn a_quad_crossing_the_near_plane_is_clipped_before_projection() {
    let mut cpu = frame();
    let mut q = quad(cpu.upload_image(&[255, 0, 0, 255], 1, 1));
    for v in &mut q.corners {
        v[2] = -1.;
    }
    cpu.draw_images(&CAMERA, &[q]);
    assert!(changed(&cpu).is_empty());
    for i in [1, 3] {
        q.corners[i][2] = 8.;
    }
    cpu.draw_images(&CAMERA, &[q]);
    let row = &cpu.framebuffer[6 * WIDTH..7 * WIDTH];
    assert_eq!(row[..12], [RED; 12]);
    assert_eq!(row[12..], [BG; 4]);
}

fn render_quad(texels: &[u8], z: f32, cutoff: f32) -> Vec<u32> {
    let mut cpu = frame();
    let side = if texels.len() == 4 { 1 } else { 2 };
    let mut q = quad(cpu.upload_image(texels, side, side));
    q.alpha_cutoff = cutoff;
    cpu.zbuffer.fill(z);
    cpu.draw_images(&CAMERA, &[q]);
    cpu.framebuffer
}

#[test]
fn textured_quad_maps_uv_corners() {
    let fb = render_quad(&CORNERS, f32::INFINITY, 0.);
    let at = |x: usize, y: usize| fb[y * WIDTH + x];
    assert_eq!(
        [at(5, 3), at(10, 3), at(5, 8), at(10, 8)],
        [RED, 0xff00, 0xff, 0xff_ffff]
    );
}

#[test]
fn depth_test_occludes_quad_behind_geometry() {
    assert!(render_quad(&[255; 4], 5., 0.).iter().all(|&p| p == BG));
}

#[test]
fn depth_test_passes_when_in_front() {
    assert_eq!(render_quad(&[255; 4], 100., 0.)[6 * WIDTH + 8], 0xff_ffff);
}

#[test]
fn alpha_cutoff_discards_below_threshold() {
    let draw = |cutoff| render_quad(&[255, 255, 255, 100], f32::INFINITY, cutoff);
    assert_ne!(draw(100. / 255.)[6 * WIDTH + 8], BG);
    assert!(draw(0.5).iter().all(|&p| p == BG));
}

#[test]
fn transparent_overlays_preserve_the_brightness_byte() {
    let mut cpu = frame();
    cpu.framebuffer.fill(0x8010_2030);
    let mut l = line([-4., 0., 8.], [4., 0., 8.]);
    l.color = OverlayColor(0x00ff_ffff);
    let mut q = quad(cpu.upload_image(&[255; 4], 1, 1));
    q.tint = OverlayColor(0x00ff_ffff);
    cpu.draw_lines(&CAMERA, &[l]);
    cpu.draw_images(&CAMERA, &[q]);
    assert!(cpu.framebuffer.iter().all(|&p| p == 0x8010_2030));
}

#[test]
fn a_single_pixel_target_accepts_a_point_on_the_near_plane() {
    let mut cpu = frame();
    cpu.last_dims = (1, 1);
    cpu.last_hxyz = (0., 0., 1.);
    let pt = [0., 0., 0.0625];
    cpu.draw_lines(&CAMERA, &[line(pt, pt)]);
    assert_eq!(cpu.framebuffer[0], RED);
    assert_eq!(changed(&cpu), vec![(0, 0)]);
}

#[test]
fn collapsed_quads_draw_nothing() {
    let mut cpu = frame();
    let mut q = quad(cpu.upload_image(&[255; 4], 1, 1));
    q.corners.fill([0., 0., 8.]);
    cpu.draw_images(&CAMERA, &[q]);
    assert!(changed(&cpu).is_empty());
}

fn cv(cam: [f32; 3], uv: [f32; 2]) -> ClipVert {
    ClipVert {
        cam: cam.into(),
        uv: uv.into(),
    }
}

#[test]
fn clip_near_keeps_a_front_triangle() {
    let tri = [
        cv([0.0, 0.0, 10.0], [0.0, 0.0]),
        cv([1.0, 0.0, 10.0], [1.0, 0.0]),
        cv([0.0, 1.0, 10.0], [0.0, 1.0]),
    ];
    assert_eq!(clip_near(tri).count(), 3, "fully in front: unchanged");
}

#[test]
fn clip_near_splits_a_straddling_triangle() {
    // One vertex behind the near plane → the clipped polygon gains a
    // vertex (two edges cross the plane).
    let tri = [
        cv([0.0, 0.0, -1.0], [0.0, 0.0]), // behind
        cv([1.0, 0.0, 10.0], [1.0, 0.0]),
        cv([0.0, 1.0, 10.0], [0.0, 1.0]),
    ];
    let out = clip_near(tri).collect::<Vec<_>>();
    assert_eq!(out.len(), 4, "one-behind triangle clips to a quad");
    for v in &out {
        assert!(v.cam[2] >= NEAR_Z - 1e-6, "no vertex behind the near plane");
    }
}

#[test]
fn line_endpoints_on_the_plane_survive_clipping() {
    let on = Vec3::new(1., -3., NEAR_Z);
    let behind = Vec3::new(3., -1., NEAR_Z - 1.);
    let front = Vec3::new(-1., -5., NEAR_Z + 1.);
    for [a, b] in [[behind, on], [on, behind]] {
        assert_eq!(clip_segment(a, b), Some([on, on]));
    }
    assert_eq!(clip_segment(behind, front), Some([on, front]));
    assert_eq!(clip_segment(front, behind), Some([front, on]));
}

#[test]
fn clip_interpolates_texture_coordinates_at_both_crossings() {
    let v = |xy: Vec2, dz| ClipVert {
        cam: xy.extend(NEAR_Z + dz),
        uv: xy,
    };
    let tri = [v(Vec2::ZERO, -1.), v(Vec2::X, 1.), v(Vec2::Y, 1.)];
    let out: Vec<_> = clip_near(tri).map(|p| (p.cam, p.uv)).collect();
    let x = Vec2::X * 0.5;
    let y = Vec2::Y * 0.5;
    assert_eq!(
        out,
        [
            (y.extend(NEAR_Z), y),
            (x.extend(NEAR_Z), x),
            (tri[1].cam, Vec2::X),
            (tri[2].cam, Vec2::Y)
        ]
    );
    assert_eq!(clip_near([v(Vec2::ZERO, 0.), tri[1], tri[2]]).count(), 3);
}

#[test]
fn a_triangle_on_the_near_plane_keeps_its_vertices_and_uvs() {
    let tri = [Vec2::ZERO, Vec2::X, Vec2::Y].map(|uv| ClipVert {
        cam: uv.extend(NEAR_Z),
        uv,
    });
    let vertices = |v: ClipVert| (v.cam, v.uv);
    assert_eq!(
        clip_near(tri).map(vertices).collect::<Vec<_>>(),
        tri.map(vertices)
    );
}

#[test]
fn nearly_parallel_lines_do_not_divide_by_a_tiny_depth_difference() {
    let offset = f32::EPSILON * 0.5;
    let a = Vec3::new(0., 0., NEAR_Z - offset);
    let b = Vec3::new(2., 0., NEAR_Z + offset);
    assert_eq!(clip_segment(a, b), Some([a, b]));
}

#[test]
fn tint_alpha_modulates_the_texel_after_cutoff() {
    let mut cpu = frame();
    let mut q = quad(cpu.upload_image(&[100, 180, 210, 135], 1, 1));
    q.tint = OverlayColor(0xbe40_7fff);
    q.alpha_cutoff = 0.5;
    cpu.draw_images(&CAMERA, &[q]);
    // Alpha 135 passes the cutoff, then the tint reduces it to 100.
    assert_eq!(cpu.framebuffer[3 * WIDTH + 5], 0x0013_366f);
}

fn first_pixel(vertices: [(Vec2, f32); 3]) -> u32 {
    let mut cpu = frame();
    let q = quad(cpu.upload_image(&[255; 4], 1, 1));
    let mut target = cpu.overlay(&CAMERA).unwrap();
    let image = target.images[q.image].as_ref().unwrap();
    let tri = vertices.map(|(pos, inv_z)| super::ScreenVert {
        pos,
        inv_z,
        uv_over_z: Vec2::ZERO,
    });
    target.triangle(tri, &q, image);
    target.pixels[0]
}

#[test]
fn slivers_above_the_area_threshold_are_drawn() {
    let draw = |h: f32| {
        first_pixel([
            (Vec2::new(0., 0.5 - h), 1.),
            (Vec2::new(1., 0.5 - h), 1.),
            (Vec2::new(0.5, 0.5 + h), 1.),
        ])
    };
    assert_eq!(draw(1e-6), 0xff_ffff);
    assert_eq!(draw(4e-7), BG);
}

#[test]
fn a_pixel_without_a_positive_depth_is_skipped() {
    let draw = |inv_z| {
        first_pixel([
            (Vec2::new(-1., -1.), inv_z),
            (Vec2::new(4., -1.), 1.),
            (Vec2::new(-1., 4.), 1.),
        ])
    };
    assert_eq!(draw(1.), 0xff_ffff);
    assert_eq!(draw(-10.), BG);
}

#[test]
fn opaque_replaces_destination() {
    // alpha = 255 → source colour, ignoring the destination.
    assert_eq!(blend_rgb(0x00_12_34_56, 0xAA_BB_CC, 255), 0x00_AA_BB_CC);
}

#[test]
fn zero_alpha_keeps_destination() {
    // alpha = 0 → 100% destination (the caller skips alpha==0, but
    // the blend itself must still be a no-op).
    assert_eq!(blend_rgb(0x00_12_34_56, 0xAA_BB_CC, 0), 0x00_12_34_56);
}

#[test]
fn half_alpha_is_midpoint() {
    // white over black at ~50% → mid grey, per channel (255*128/255).
    let out = blend_rgb(0x00_00_00_00, 0x00_FF_FF_FF, 128);
    assert_eq!(out, 0x00_80_80_80);
}

#[test]
fn result_has_no_high_byte() {
    // Output must stay 0x00RRGGBB to match the framebuffer packing.
    assert_eq!(
        blend_rgb(0x00_FF_FF_FF, 0xFF_FF_FF_FF, 200) & 0xFF00_0000,
        0
    );
}
