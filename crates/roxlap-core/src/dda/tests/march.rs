//! The ray march against a dense reference, and its coverage.

use super::*;
use crate::grid_walk::GridWalk;

/// Dense per-voxel reference cast for a **single-chunk** grid: walks
/// every voxel of `[0, vsid)² × [0, CHUNK_SIZE_Z)` calling
/// [`GridView::surface_color`] directly — no brick gate, no chunk
/// resolution. The equivalence oracle the brickmap + sampler
/// terrain pass is checked against in tests.
fn cast_ray_reference(
    origin: [f32; 3],
    dir: [f32; 3],
    forward: [f32; 3],
    grid: &GridView<'_>,
    settings: &OpticastSettings,
) -> Option<Hit> {
    let nx = grid.vsid as f32;
    let nz = crate::grid_view::CHUNK_SIZE_Z as f32;
    let n_i = [
        grid.vsid as i32,
        grid.vsid as i32,
        crate::grid_view::CHUNK_SIZE_Z as i32,
    ];
    let (t_enter, t_exit) = intersect_aabb(origin, dir, [0.0; 3], [nx, nx, nz])?;
    let fwd_dot = dir[0] * forward[0] + dir[1] * forward[1] + dir[2] * forward[2];
    let max_dist = settings.max_scan_dist.max(1) as f32;

    let mut walk = GridWalk::enter_box([0; 3], n_i, origin, dir, 1.0, (t_enter, t_exit));
    let max_steps = (n_i[0] + n_i[1] + n_i[2]) as usize + 8;
    for _ in 0..max_steps {
        let depth = walk.t * fwd_dot;
        if !walk.inside([0; 3], n_i) || depth > max_dist {
            return None;
        }
        let [x, y, z] = walk.cell.map(|c| c as u32);
        if let Some(color) = grid.surface_color(x, y, z) {
            return Some(Hit {
                color: shade(color.0, 0),
                dist: depth.max(0.0),
            });
        }
        walk.advance();
    }
    None
}

/// Recording sink: collects `(idx, color, dist)` puts for tests.
#[derive(Default)]
struct Recorder {
    puts: Vec<(usize, u32, f32)>,
}

impl PixelSink for Recorder {
    fn put(&mut self, idx: usize, color: u32, dist: f32) {
        self.puts.push((idx, color, dist));
    }
}

fn oracle_camera() -> Camera {
    // Identity-basis camera at origin: ray math is integer-exact.
    Camera {
        pos: [0.0, 0.0, 0.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    }
}

/// Render `grid` from `camera` into a `w × h` framebuffer and
/// return the per-pixel hit mask (`true` where a ray hit a voxel).
fn render_mask(grid: GridView<'_>, camera: &Camera, w: u32, h: u32) -> Vec<bool> {
    let (fb, _) = render_brickmap(grid, camera, w, h);
    fb.iter().map(|&c| c != 0).collect()
}

/// A silhouette is "row-convex" if every framebuffer row's hit
/// pixels form a single contiguous run (no interior gap). The
/// voxlap silhouette notch is exactly such an interior gap, so this
/// is the headline DDA.1 acceptance check.
fn rows_have_no_holes(mask: &[bool], w: u32, h: u32) -> bool {
    let w = w as usize;
    for y in 0..h as usize {
        let row = &mask[y * w..(y + 1) * w];
        let first = row.iter().position(|&b| b);
        let last = row.iter().rposition(|&b| b);
        if let (Some(f), Some(l)) = (first, last)
            && row[f..=l].iter().any(|&b| !b)
        {
            return false;
        }
    }
    true
}

/// Same contiguity check down each column.
fn cols_have_no_holes(mask: &[bool], w: u32, h: u32) -> bool {
    let w = w as usize;
    let h = h as usize;
    for x in 0..w {
        let col: Vec<bool> = (0..h).map(|y| mask[y * w + x]).collect();
        let first = col.iter().position(|&b| b);
        let last = col.iter().rposition(|&b| b);
        if let (Some(f), Some(l)) = (first, last)
            && col[f..=l].iter().any(|&b| !b)
        {
            return false;
        }
    }
    true
}

/// The principal-point pixel `(hx, hy)` looks straight down the
/// forward axis, scaled by `hz`.
#[test]
fn center_pixel_ray_is_forward() {
    let settings = OpticastSettings::for_oracle_framebuffer(640, 480);
    let cs = camera_math::derive(&oracle_camera(), 640, 480, 320.0, 240.0, 320.0);
    // hx = hy = 320 / 240 → use the exact principal point.
    let (origin, dir) = pixel_ray(&cs, &settings, settings.hx as u32, settings.hy as u32);
    assert_eq!(origin, [0.0, 0.0, 0.0]);
    // hz·forward = 320·[0,1,0].
    assert_eq!(
        dir.map(f32::to_bits),
        [0.0f32, 320.0, 0.0].map(f32::to_bits)
    );
}

/// Pixel `(0, 0)`'s ray equals `camera_math`'s `corn[0]` — proving
/// the DDA renderer samples the same rays the voxlap frustum is
/// built from.
#[test]
fn corner_pixel_ray_matches_camera_corn0() {
    let settings = OpticastSettings::for_oracle_framebuffer(640, 480);
    let cs = camera_math::derive(&oracle_camera(), 640, 480, 320.0, 240.0, 320.0);
    let (_origin, dir) = pixel_ray(&cs, &settings, 0, 0);
    assert_eq!(dir.map(f32::to_bits), cs.corn[0].map(f32::to_bits));
}

/// The renderer's independent slab decoder
/// ([`GridView::voxel_color`]) must agree with the reference
/// [`roxlap_formats::vxl::Vxl::voxel_color`] for every cell —
/// including a column with an air gap, which exercises the
/// ceiling-colour-list branch.
#[test]
fn gridview_voxel_color_matches_reference() {
    // Two solid runs per column separated by air → ceiling list.
    let vxl = roxlap_formats::vxl::Vxl::from_dense(8, |x, _, z| {
        let lo = (10..=12).contains(&z);
        let hi = (40..=42).contains(&z);
        (lo || hi).then_some(VoxColor(0x80_10_20_30 + x))
    });
    let grid = GridView::from_single_vxl(&vxl);
    for x in 0..8 {
        for y in 0..8 {
            for z in 0..64 {
                assert_eq!(
                    grid.voxel_color(x, y, z),
                    vxl.voxel_color(x, y, z),
                    "mismatch at ({x},{y},{z})"
                );
            }
        }
    }
}

/// An all-air grid produces no hits (every ray misses).
#[test]
fn empty_grid_no_hits() {
    let vxl = roxlap_formats::vxl::Vxl::empty(64);
    let grid = GridView::from_single_vxl(&vxl);
    let settings = OpticastSettings::for_oracle_framebuffer(64, 48);
    let mut rec = Recorder::default();
    render_dda(
        &oracle_camera(),
        &settings,
        grid,
        64,
        &DdaEnv::default(),
        0,
        &mut rec,
    );
    assert!(rec.puts.is_empty(), "all-air grid must produce no hits");
}

/// Camera above a solid floor, looking straight down: every ray
/// hits, the recovered colour is the floor colour, and the centre
/// pixel's depth ≈ the camera's height above the floor.
#[test]
fn floor_seen_from_above() {
    const FLOOR_Z: u32 = 40;
    const FLOOR_COL: VoxColor = VoxColor(0x80_30_60_90);
    let vxl =
        roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| (z >= FLOOR_Z).then_some(FLOOR_COL));
    let grid = GridView::from_single_vxl(&vxl);

    // Eye above the floor (z is down), looking down (+z).
    let cam = cam_down([16.0, 16.0, 10.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(48, 48);
    let mut rec = Recorder::default();
    render_dda(&cam, &settings, grid, 48, &DdaEnv::default(), 0, &mut rec);

    assert!(!rec.puts.is_empty(), "floor must be visible");
    // Centre pixel looks straight down → depth ≈ FLOOR_Z - eye_z.
    let centre = 24usize * 48 + 24;
    let hit = rec
        .puts
        .iter()
        .find(|(idx, _, _)| *idx == centre)
        .expect("centre ray must hit the floor");
    assert_eq!(hit.1 & 0x00ff_ffff, FLOOR_COL.0 & 0x00ff_ffff);
    let expected = (FLOOR_Z as f32) - 10.0;
    assert!(
        (hit.2 - expected).abs() < 1.5,
        "centre depth {} not ≈ {}",
        hit.2,
        expected
    );
}

/// A camera exactly on the floor's surface is still above the floor.
#[test]
fn camera_on_the_floor_plane_is_outside_the_floor() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| {
        (z >= 40).then_some(VoxColor(0x80_30_60_90))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let settings = OpticastSettings::for_oracle_framebuffer(48, 48);
    let up = Camera {
        down: [0.0, -1.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        ..cam_down([16.0, 16.0, 40.0])
    };
    let horizon = Camera {
        pos: up.pos,
        right: [0.0, 1.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [1.0, 0.0, 0.0],
    };
    // Row 24 of the horizon view runs parallel to the floor.
    for (cam, first_row) in [(up, 48), (horizon, 24)] {
        let mut rec = Recorder::default();
        render_dda(&cam, &settings, grid, 48, &DdaEnv::default(), 0, &mut rec);
        let mut hits: Vec<_> = rec.puts.iter().map(|put| put.0).collect();
        hits.sort_unstable();
        assert!(hits.into_iter().eq(first_row * 48..48 * 48));
    }
}

/// DDA.2: a camera looking at the horizon splits the frame into
/// sky (upward rays miss → no write) and floor (downward rays hit).
/// The top of the frame must be mostly sky, the bottom mostly
/// floor.
#[test]
fn horizon_splits_sky_and_floor() {
    const FLOOR_Z: u32 = 40;
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |_, _, z| {
        (z >= FLOOR_Z).then_some(VoxColor(0x80_44_66_88))
    });
    let grid = GridView::from_single_vxl(&vxl);

    // At z=30 (above the z=40 floor), looking +y horizontally,
    // down = +z. Upward rays (low py) escape through the box top
    // (z=0) → sky; downward rays (high py) strike the floor.
    let cam = Camera {
        pos: [32.0, 4.0, 30.0],
        right: [-1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let (w, h) = (64u32, 64u32);
    let mask = render_mask(grid, &cam, w, h);

    let count_band = |y0: usize, y1: usize| -> usize {
        (y0 * w as usize..y1 * w as usize)
            .filter(|&i| mask[i])
            .count()
    };
    let top = count_band(0, h as usize / 4);
    let bottom = count_band(3 * h as usize / 4, h as usize);
    assert!(mask.iter().any(|&b| b), "floor must be visible");
    assert!(mask.iter().any(|&b| !b), "sky must be visible");
    assert!(
        bottom > top,
        "bottom band ({bottom}) should hit more floor than top band ({top})"
    );
}

/// Render `grid` from `camera` with the dense reference cast (no
/// brickmap), returning `(colour, depth)` buffers.
fn render_reference(grid: GridView<'_>, camera: &Camera, w: u32, h: u32) -> (Vec<u32>, Vec<f32>) {
    let n = (w as usize) * (h as usize);
    let mut fb = vec![0u32; n];
    let mut zb = vec![f32::INFINITY; n];
    let settings = OpticastSettings::for_oracle_framebuffer(w, h);
    let cs = camera_math::derive(camera, w, h, settings.hx, settings.hy, settings.hz);
    for py in 0..h {
        for px in 0..w {
            let (o, d) = pixel_ray(&cs, &settings, px, py);
            if let Some(hit) = cast_ray_reference(o, d, cs.forward, &grid, &settings) {
                let i = (py * w + px) as usize;
                fb[i] = hit.color;
                zb[i] = hit.dist;
            }
        }
    }
    (fb, zb)
}

/// Skipping empty boxes must find the same voxels as visiting every cell.
/// The thin diagonal wall is a regression case: a walk that jumped boxes
/// carelessly slipped past its edges, which showed as bright sky seams.
#[test]
fn skipping_matches_dense_reference() {
    let wall = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        ((x + y == 64) && (2..62).contains(&z)).then_some(VoxColor(0x80_40_80_60 + x))
    });
    // Rolling heightmap + a floating block (air above and below).
    let hills = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        let surf = 30 + ((x / 5 + y / 7) % 11);
        let ground = z >= surf;
        let block = (20..=24).contains(&z) && (10..20).contains(&x) && (40..50).contains(&y);
        (ground || block).then_some(VoxColor(0x80_30_50_70 + (x ^ y) % 0x40))
    });
    let inside = [10.0, 10.0, 32.0];
    // Off the voxel corners: a ray through one may pick either neighbour.
    let scenes = [
        (&wall, Camera::from_yaw_pitch(inside, 0.785, 0.0)),
        (&wall, Camera::from_yaw_pitch(inside, 0.6, 0.1)),
        (&wall, Camera::from_yaw_pitch(inside, 0.95, -0.1)),
        (&wall, Camera::from_yaw_pitch(inside, 0.785, 0.3)),
        (&wall, Camera::from_yaw_pitch(inside, 0.5, 0.0)),
        (&hills, Camera::orbit(0.6, 0.5, 90.0, [32.1, 32.2, 40.3])),
        (&hills, Camera::orbit(2.1, 0.2, 70.0, [32.1, 32.2, 35.3])),
        (&hills, Camera::orbit(-1.0, 0.9, 120.0, [32.1, 32.2, 45.3])),
    ];
    for (i, (vxl, cam)) in scenes.iter().enumerate() {
        let grid = GridView::from_single_vxl(vxl);
        let (fb, zb) = render_brickmap(grid, cam, 160, 160);
        let (fb_dense, zb_dense) = render_reference(grid, cam, 160, 160);
        assert!(fb.iter().filter(|&&c| c != 0).count() > 800, "scene {i}");
        let differ = fb.iter().zip(&fb_dense).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "scene {i}: pixels with another voxel");
        for (a, b) in zb.iter().zip(&zb_dense) {
            assert!(a == b || (a - b).abs() < 1e-2, "scene {i}: depth {a}, {b}");
        }
    }
}

/// DDA.4 headline gate: cross-chunk look-down. A camera in an
/// all-air upper chunk (chz=0) looking straight down must see the
/// floor in the *lower* stacked chunk (chz=1), through the chunk-Z
/// boundary. This is exactly the case the voxlap renderer needed the
/// whole virtual-column stack (S4B.6.j / VC) for; the DDA gets it
/// for free from the outer box spanning `chunks_z`.
#[test]
fn cross_chunk_lookdown_sees_lower_stacked_floor() {
    const FLOOR_LOCAL_Z: u32 = 40;
    const FLOOR_COL: VoxColor = VoxColor(0x80_22_88_44);
    let upper = roxlap_formats::vxl::Vxl::empty(32); // all air + bedrock
    let lower = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| {
        (z >= FLOOR_LOCAL_Z).then_some(FLOOR_COL)
    });
    let v_up = GridView::from_single_vxl(&upper);
    let v_lo = GridView::from_single_vxl(&lower);
    // Z-stack: index (dz*chunks_y+dy)*chunks_x+dx → [upper, lower].
    let chunks = [Some(v_up), Some(v_lo)];
    let cg = crate::ChunkGrid {
        chunks: &chunks,
        origin_chunk_xy: [0, 0],
        origin_chunk_z: 0,
        chunks_x: 1,
        chunks_y: 1,
        chunks_z: 2,
    };
    let grid = GridView::from_chunk_grid(&cg, 32);

    // Camera in the upper chunk (world z=100), looking straight down.
    let cam = cam_down([16.0, 16.0, 100.0]);
    let (w, h) = (48u32, 48u32);
    let (fb, zb) = render_brickmap(grid, &cam, w, h);
    let centre = 24 * 48 + 24;
    assert!(
        fb[centre] & 0x00ff_ffff == FLOOR_COL.0 & 0x00ff_ffff,
        "centre ray must reach the lower-chunk floor (got {:08x})",
        fb[centre]
    );
    // Floor world-z = 256 + 40 = 296; camera z = 100 → depth ≈ 196.
    let expected = 296.0 - 100.0;
    assert!(
        (zb[centre] - expected).abs() < 2.0,
        "look-down depth {} not ≈ {expected}",
        zb[centre]
    );
}

/// DDA.4: a floor spanning two side-by-side chunks (chunks_x=2)
/// renders continuously across the chunk-XY seam — hits on both
/// sides, no gap column.
#[test]
fn cross_chunk_xy_floor_is_seamless() {
    let mk = || {
        roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| {
            (z >= 20).then_some(VoxColor(0x80_50_50_50))
        })
    };
    let (c0, c1) = (mk(), mk());
    let v0 = GridView::from_single_vxl(&c0);
    let v1 = GridView::from_single_vxl(&c1);
    let chunks = [Some(v0), Some(v1)];
    let cg = crate::ChunkGrid {
        chunks: &chunks,
        origin_chunk_xy: [0, 0],
        origin_chunk_z: 0,
        chunks_x: 2,
        chunks_y: 1,
        chunks_z: 1,
    };
    let grid = GridView::from_chunk_grid(&cg, 32);

    // High above the seam (x=32), looking straight down.
    let cam = cam_down([32.0, 16.0, 4.0]);
    let (w, h) = (64u32, 64u32);
    let mask = render_mask(grid, &cam, w, h);
    // Both the left chunk (screen left) and right chunk (screen
    // right) must show floor on the centre row.
    let row = (h / 2) as usize * w as usize;
    let left = (0..w as usize / 2).filter(|&x| mask[row + x]).count();
    let right = (w as usize / 2..w as usize)
        .filter(|&x| mask[row + x])
        .count();
    assert!(
        left > 5 && right > 5,
        "seam not continuous: left={left} right={right}"
    );
}

/// DDA.6: rendering a mip-built grid at a coarse mip stays complete
/// (hole-free silhouette) with roughly the same screen coverage as
/// mip 0 — LOD coarsens detail, it doesn't punch holes or shrink the
/// shape. (DDA has no axis-aligned mip beam — the artifact is
/// structurally impossible with honest per-cell traversal.)
#[test]
fn mip_render_is_coarse_but_complete() {
    let mut vxl = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        let surf = 24 + ((x / 3 + y / 5) % 17);
        (z >= surf).then_some(VoxColor(0x80_50_70_90))
    });
    vxl.generate_mips(4);
    assert!(vxl.mip_count() >= 3, "need mips built for this test");
    let grid = GridView::from_single_vxl(&vxl);
    let (w, h) = (96u32, 96u32);
    let cam = Camera::orbit(0.7, 0.6, 110.0, [32.0, 32.0, 36.0]);

    let coverage = |mip| {
        let (fb, _) = render_mip(grid, &cam, w, h, &DdaEnv::default(), mip);
        fb.iter().filter(|&&c| c != 0).count()
    };
    let (c0, c2) = (coverage(0), coverage(2));
    assert!(c0 > 200 && c2 > 200, "both mips visible (c0={c0} c2={c2})");
    // Coverage within ~30 % — a coarse-mip silhouette closely tracks
    // the fine one (LOD coarsens detail, it doesn't lose the shape).
    // (Terrain silhouettes are non-convex — sky shows through
    // valleys — so a hole-free invariant doesn't apply here; that's
    // the convex single-voxel test's job.)
    let ratio = c2 as f32 / c0 as f32;
    assert!(
        (0.7..1.4).contains(&ratio),
        "mip-2 coverage {c2} vs mip-0 {c0} (ratio {ratio:.2}) diverged"
    );
}

/// Headless perf bench (run: `cargo test -p roxlap-core --release
/// dda::tests::bench_terrain -- --ignored --nocapture`). Single-
/// thread `render_dda` over a hilly chunk at a horizon pose; prints
/// ms/frame + per-frame traversal counters (cells / bricks /
/// surface_color calls) to locate the bottleneck.
#[test]
#[ignore = "perf benchmark — run explicitly with --ignored"]
fn bench_terrain() {
    use std::time::Instant;
    // Multi-chunk grid like the demo: NC×NC chunks of 128, hills.
    const NC: i32 = 6;
    let mut vxls: Vec<roxlap_formats::vxl::Vxl> = Vec::new();
    for cy in 0..NC {
        for cx in 0..NC {
            let (ox, oy) = (cx * 128, cy * 128);
            let mut v = roxlap_formats::vxl::Vxl::from_dense(128, |x, y, z| {
                let (gx, gy) = (ox + x as i32, oy + y as i32);
                let surf = 90 + ((gx / 7 + gy / 9).rem_euclid(40)) + ((gx / 23).rem_euclid(20));
                (z as i32 >= surf).then_some(VoxColor(0x80_50_70_90 + (x ^ y) % 0x30))
            });
            v.generate_mips(4);
            vxls.push(v);
        }
    }
    let views: Vec<Option<GridView>> = vxls
        .iter()
        .map(|v| Some(GridView::from_single_vxl(v)))
        .collect();
    let cg = crate::ChunkGrid {
        chunks: &views,
        origin_chunk_xy: [0, 0],
        origin_chunk_z: 0,
        chunks_x: NC as u32,
        chunks_y: NC as u32,
        chunks_z: 1,
    };
    let grid = GridView::from_chunk_grid(&cg, 128);

    let (w, h) = (960u32, 600u32);
    let mut settings = OpticastSettings::for_oracle_framebuffer(w, h);
    settings.max_scan_dist = 512;
    let n = (w * h) as usize;
    let mut fb = vec![0u32; n];
    let mut zb = vec![f32::INFINITY; n];
    let centre = [f64::from(NC * 128) / 2.0, f64::from(NC * 128) / 2.0, 60.0];

    // Two poses: eye-level toward horizon (long rays) + looking down
    // at nearby terrain (short rays, demo-typical).
    let poses = [
        (
            "horizon",
            Camera::from_yaw_pitch([20.0, 20.0, 40.0], 0.6, 0.15),
        ),
        ("down", Camera::orbit(0.7, 1.0, 130.0, centre)),
    ];
    for (name, cam) in poses {
        {
            let mut sink = RasterSink::new(&mut fb, &mut zb);
            prof::reset();
            render_dda(
                &cam,
                &settings,
                grid,
                w as usize,
                &DdaEnv::default(),
                0,
                &mut sink,
            );
        }
        let (cells, bricks, surf) = prof::read();
        let iters = 6;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut sink = RasterSink::new(&mut fb, &mut zb);
            render_dda(
                &cam,
                &settings,
                grid,
                w as usize,
                &DdaEnv::default(),
                0,
                &mut sink,
            );
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        let hits = fb.iter().filter(|&&c| c != 0).count();
        eprintln!(
            "[{name}] {w}x{h} 1-thread: {ms:.1} ms | hits={hits}/{n} | per-px: cells={:.1} bricks={:.1} surf={:.1}",
            cells as f64 / n as f64,
            bricks as f64 / n as f64,
            surf as f64 / n as f64,
        );
    }
}

/// DDA.7: the tile-parallel driver is bit-identical to the
/// sequential one — DDA pixels are independent, so banding can't
/// change a pixel.
#[test]
fn parallel_matches_sequential() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        let surf = 28 + ((x / 4 + y / 6) % 13);
        (z >= surf).then_some(VoxColor(0x80_40_60_80 + (x ^ y) % 0x30))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let (w, h) = (96u32, 96u32);
    let cam = Camera::orbit(0.8, 0.55, 100.0, [32.0, 32.0, 40.0]);
    let env = DdaEnv {
        fog_color: 0x00_20_30_40,
        fog_max_dist: 120.0,
        side_shades: [0, 0, 0, 0, 0x30, 0x10],
        ..DdaEnv::default()
    };

    let (seq_fb, seq_zb) = render_brickmap_env(grid, &cam, w, h, &env);

    let n = (w * h) as usize;
    let mut par_fb = vec![0u32; n];
    let mut par_zb = vec![f32::INFINITY; n];
    let settings = OpticastSettings::for_oracle_framebuffer(w, h);
    let (cache, mip) = local_cache(&grid, 0);
    render_dda_parallel(
        &cam,
        &settings,
        grid,
        &mut par_fb,
        &mut par_zb,
        w as usize,
        &env,
        &cache,
        mip,
    );
    assert!(par_fb == seq_fb, "parallel colour differs from sequential");
    assert!(
        par_zb
            .iter()
            .zip(&seq_zb)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "parallel depth differs from sequential"
    );
}

/// DDA.2 correctness: a heightmap column's interior is solid even
/// though voxlap only stores a colour for its surface. `voxel_color`
/// returns `None` for an interior voxel, but `surface_color` must
/// return the run's surface colour — otherwise oblique rays striking
/// a cliff *side* would pass straight through (see-through terrain).
#[test]
fn cliff_side_is_solid_not_see_through() {
    const TOP_Z: u32 = 50;
    const COL: VoxColor = VoxColor(0x80_77_88_99);
    let vxl = roxlap_formats::vxl::Vxl::from_dense(8, |_, _, z| (z >= TOP_Z).then_some(COL));
    let grid = GridView::from_single_vxl(&vxl);

    // Surface voxel: coloured directly.
    assert_eq!(grid.voxel_color(4, 4, TOP_Z), Some(COL));
    // Interior voxel: voxlap stores no colour …
    assert_eq!(grid.voxel_color(4, 4, 150), None);
    // … but it is solid, and surface_color bleeds the run-top colour
    // down the cliff face → a real hit, not see-through.
    assert_eq!(grid.surface_color(4, 4, 150), Some(COL));
    // Bedrock-style air above the surface stays air.
    assert_eq!(grid.surface_color(4, 4, 10), None);
}

/// DDA.2: a camera embedded in solid material hits its own voxel
/// immediately — every ray reports a hit (no skip / no garbage).
#[test]
fn camera_inside_solid_hits_everywhere() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, _| Some(VoxColor(0x80_55_55_55)));
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([8.0, 8.0, 128.0]);
    let (w, h) = (32u32, 32u32);
    let mask = render_mask(grid, &cam, w, h);
    assert!(
        mask.iter().all(|&b| b),
        "every ray must hit when the camera is inside solid"
    );
}

/// Headline DDA.1 gate: a single solid voxel viewed obliquely
/// projects to a convex silhouette with **no interior holes** —
/// the artifact class (`tiny_grid_1x1x1` silhouette notch) the
/// voxlap renderer cannot avoid. DDA casts independent per-pixel
/// rays, so the silhouette is hole-free by construction.
#[test]
fn single_voxel_silhouette_has_no_notch() {
    const C: VoxColor = VoxColor(0x80_FF_80_40);
    let vxl = roxlap_formats::vxl::Vxl::from_dense(16, |x, y, z| {
        (x == 8 && y == 8 && z == 8).then_some(C)
    });
    let grid = GridView::from_single_vxl(&vxl);

    // Orbit the voxel centre obliquely so all three faces show and
    // the silhouette is a sizeable hexagon (dist 4 → ~12 px wide).
    let cam = Camera::orbit(0.7, 0.6, 4.0, [8.5, 8.5, 8.5]);
    let (w, h) = (96u32, 96u32);
    let mask = render_mask(grid, &cam, w, h);

    let hits = mask.iter().filter(|&&b| b).count();
    assert!(
        hits > 30,
        "silhouette too small to be meaningful: {hits} px"
    );
    assert!(
        rows_have_no_holes(&mask, w, h),
        "row-interior gap in single-voxel silhouette (notch)"
    );
    assert!(
        cols_have_no_holes(&mask, w, h),
        "column-interior gap in single-voxel silhouette (notch)"
    );
}
