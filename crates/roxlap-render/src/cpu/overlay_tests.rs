//! Exercise the world-space overlays on a real in-memory CPU frame.
use super::CpuBackend;
use crate::{FrameParams, Line3, OverlayColor, QuadDraw, RenderOptions, SceneState};
use roxlap_core::{Camera, opticast::OpticastSettings};
use roxlap_scene::Scene;

const CAMERA: Camera = Camera {
    pos: [0.; 3],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
};
const WIDTH: usize = 16;
const HEIGHT: usize = 12;
const BG: u32 = 0x0010_2030;
const RED: u32 = 0x00ff_0000;

fn backend() -> CpuBackend<()> {
    CpuBackend::assemble((), (16, 12), &RenderOptions::default())
}

fn frame() -> CpuBackend<()> {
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

fn changed(cpu: &CpuBackend<()>) -> Vec<(usize, usize)> {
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
    let tex = cpu.upload_image(
        &[
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
        2,
        2,
    );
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
    assert_eq!(
        &cpu.framebuffer[6 * WIDTH..7 * WIDTH],
        &[vec![RED; 12], vec![BG; 4]].concat()
    );
    assert_eq!(cpu.framebuffer.len(), WIDTH * HEIGHT);
}
