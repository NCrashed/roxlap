//! Rays must cover the scan distance whatever their direction and the
//! grid's scale. The host's step budget counts whole chunks at one world
//! unit per voxel, so the shader has to widen it.
#![allow(clippy::cast_precision_loss)]

use roxlap_formats::{color::VoxColor, vxl::Vxl};
use roxlap_gpu::scene::GridAllocation;
use roxlap_gpu::{
    Camera, GpuRendererSettings, GpuSceneResident, GridUpload, GridWorldTransform, HeadlessGpu,
    HeadlessSceneRenderer, SceneUpload, decompress_chunk,
};

/// Depths within `scan` of a camera skimming a floor along `dir`, once with
/// the budget the host gives for that distance and once with a huge one.
fn depths(
    gpu: &HeadlessGpu,
    chunks: &[[i32; 3]],
    dir: [f32; 2],
    vws: f32,
    scan: u16,
) -> [Vec<f32>; 2] {
    let color = VoxColor(0x80ff_8000);
    let floor = Vxl::from_dense(128, |_, _, z| (z == 100).then_some(color));
    // A post behind the camera makes the grid's box tall. Over a flat grid
    // rays would jump straight to the floor and hardly use the budget.
    let post = Vxl::from_dense(128, |x, y, z| {
        (z == 100 || (x == 1 && y == 1 && (10..100).contains(&z))).then_some(color)
    });
    let [floor, post] = [floor, post].map(|v| decompress_chunk(&v));
    let grid = GridUpload {
        vsid: 128,
        origin_chunk: [0; 3],
        chunks_dims: [64, 64, 1],
        pool_dims: [64, 64, 1],
        chunks: chunks
            .iter()
            .map(|&at| {
                (
                    at,
                    if at == [0; 3] {
                        post.clone()
                    } else {
                        floor.clone()
                    },
                )
            })
            .collect(),
    };
    let scene = GpuSceneResident::upload_with_allocation(
        &gpu.device,
        &SceneUpload { grids: vec![grid] },
        |_| GridAllocation::Compact { spare: 0 },
        |_| {},
    );
    let renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 64, 256);
    let camera = Camera {
        position: [64. * vws, 64. * vws, 96. * vws],
        right: [dir[1], -dir[0], 0.],
        down: [0., 0., 1.],
        forward: [dir[0], dir[1], 0.],
        fov_y_rad: 6f32.to_radians(),
    };
    let transform = GridWorldTransform {
        voxel_world_size: vws,
        ..Default::default()
    };
    let host_budget = u32::from(scan) / 128 + 4;
    [host_budget, 4000].map(|steps| {
        let mut depth = renderer.render_depth_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[camera],
            &[transform],
            camera.fov_y_rad,
            steps,
            0.,
        );
        depth.retain(|&t| t <= f32::from(scan));
        depth
    })
}

#[test]
fn step_budget_covers_the_scan_distance() {
    let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
        eprintln!("[skip] no GPU adapter reachable");
        return;
    };
    let diagonal: Vec<_> = (0..24)
        .flat_map(|i| [[i, i, 0], [i + 1, i, 0], [i, i + 1, 0]])
        .collect();
    let straight: Vec<_> = (0..48).map(|i| [0, i, 0]).collect();
    let s = std::f32::consts::FRAC_1_SQRT_2;
    for (name, chunks, dir, vws, scan) in [
        ("straight", &straight, [0., 1.], 1., 2048),
        ("diagonal", &diagonal, [s, s], 1., 2048),
        ("quarter scale", &straight, [0., 1.], 0.25, 1024),
    ] {
        let [host, full] = depths(&gpu, chunks, dir, vws, scan);
        // The floor has to be visible most of the way out.
        let farthest = full.iter().copied().fold(0., f32::max);
        assert!(farthest > 0.8 * f32::from(scan), "{name}: {farthest}");
        assert!(
            host == full,
            "{name}: {} of {} pixels",
            host.len(),
            full.len()
        );
    }
}
