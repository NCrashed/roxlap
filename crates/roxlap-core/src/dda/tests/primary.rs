//! Colour and perpendicular depth at boundaries of the primary terrain ray.

use super::*;
use crate::projected_sun::{ProjectedSun, SunMap};
use roxlap_formats::vxl::Vxl;

const RED: VoxColor = VoxColor(0x80_ff_00_00);
const BLUE: VoxColor = VoxColor(0x80_00_00_ff);

// Only the central pixel is in the viewport. The ray advances two world
// units per unit of t, so its parameter and perpendicular depth differ.
fn centre(vxl: &Vxl, env: &DdaEnv<'_>, mip: u32, limit: i32) -> (u32, f32) {
    let settings = OpticastSettings {
        x_start: 2,
        x_end: 3,
        y_start: 2,
        y_end: 3,
        max_scan_dist: limit,
        ..OpticastSettings::for_oracle_framebuffer(4, 4)
    };
    let mut fb = [0; 16];
    let mut zb = [f32::INFINITY; 16];
    render_dda(
        &cam_down([8.25, 8.25, 0.0]),
        &settings,
        GridView::from_single_vxl(vxl),
        4,
        env,
        mip,
        &mut RasterSink::new(&mut fb, &mut zb),
    );
    (fb[10], zb[10])
}

#[test]
fn scan_includes_the_last_voxel_and_is_at_least_one_unit() {
    let render = |z, limit| {
        let vxl = Vxl::from_dense(16, |_, _, i| (i == z).then_some(BLUE));
        centre(&vxl, &DdaEnv::default(), 0, limit)
    };
    assert_eq!(render(1, 0), (BLUE.0, 1.0));
    assert_eq!(render(6, 6), (BLUE.0, 6.0));
    assert_eq!(render(7, 6), (0, f32::INFINITY));
}

#[test]
fn glass_composites_over_fog_at_the_limit_and_sky_beyond_it() {
    let vxl = Vxl::from_dense(16, |_, _, z| (z == 2).then_some(RED));
    let mut table = MaterialTable::new();
    table.set(1, Material::alpha_blend(128));
    let sky = Sky::from_pixels(vec![0x00_ff_00; 2], 2, 1);
    let env = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(RED.rgb_part(), 1)],
        sky: Some(&sky),
        fog_max_dist: 4.0,
        fog_color: BLUE.0,
        ..Default::default()
    };
    // Halfway to the fog plane the red glass is already tinted blue.
    assert_eq!(centre(&vxl, &env, 0, 4), (0x80_40_00_bf, 4.0));
    assert_eq!(centre(&vxl, &env, 0, 3), (0x80_40_7f_40, 3.0));
}

#[test]
fn skipping_an_empty_brick_starts_a_new_glass_layer() {
    let vxl = Vxl::from_dense(16, |_, _, z| match z {
        6..=7 | 16 => Some(RED),
        20 => Some(BLUE),
        _ => None,
    });
    let mut table = MaterialTable::new();
    table.set(1, Material::alpha_blend(128));
    let env = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(RED.rgb_part(), 1)],
        ..Default::default()
    };
    // Two red layers each let through 127/255 of the blue background.
    prof::reset();
    assert_eq!(centre(&vxl, &env, 0, 30), (0x80_c0_00_3f, 20.0));
    let (cells, bricks, _) = prof::read();
    assert!(
        bricks > 0 && cells > 0,
        "exercise both skipping and dense steps"
    );
}

#[test]
fn smoke_thickness_is_measured_in_mip_cells() {
    let mut vxl = Vxl::from_dense(16, |_, _, z| match z {
        4..=7 => Some(RED),
        12..=15 => Some(BLUE),
        _ => None,
    });
    vxl.generate_mips(2);
    let mut table = MaterialTable::new();
    table.set(1, Material::volumetric(128));
    let env = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(RED.rgb_part(), 1)],
        ..Default::default()
    };
    assert_eq!(centre(&vxl, &env, 0, 30), (0x80_ef_00_10, 12.0));
    assert_eq!(centre(&vxl, &env, 1, 30), (0x80_c0_00_3f, 12.0));
}

#[test]
fn projected_sun_reaches_only_live_non_emissive_cells() {
    let mut vxl = Vxl::from_dense(16, |_, _, z| (z >= 12).then_some(RED));
    vxl.generate_mips(2);
    let basis = glam::Affine3A::from_translation(Vec3::new(0.0, 30.0, 0.0));
    let center = basis.transform_point3(Vec3::new(9.0, 9.0, 13.0));
    let map = SunMap::bake(&[center - Vec3::Z * 8.0], center, 32., 32, Vec3::NEG_Z);
    let half = Vec3::splat(0.25);
    let sun = ProjectedSun::new(&map, &map, center - half, center + half, 0., 1.);
    let mut env = DdaEnv {
        projected_sun: Some((sun, basis)),
        ..Default::default()
    };
    assert_eq!(centre(&vxl, &env, 1, 30), (0x80_a3_00_00, 12.0));
    let memory = FixedStyler(FowVerdict::Show {
        dynamic: false,
        dim: 1.0,
        desaturate: 0.0,
    });
    env.fow = Some(&memory);
    assert_eq!(centre(&vxl, &env, 1, 30), (RED.0, 12.0));
    let mut table = MaterialTable::new();
    table.set(1, Material::glow(1));
    let terrain = [(RED.rgb_part(), 1)];
    env.fow = None;
    env.materials = Some(&table);
    env.terrain_materials = &terrain;
    assert_eq!(centre(&vxl, &env, 1, 30), (RED.0, 12.0));
}

#[test]
fn world_shadow_overrides_the_local_grid_for_point_lights() {
    struct Blocked;
    impl WorldOccluder for Blocked {
        fn occluded_world(&self, _: DVec3, _: Vec3, _: f32) -> bool {
            true
        }
    }
    let vxl = Vxl::from_dense(16, |_, _, z| (z == 7).then_some(RED));
    let point = CpuPointLight {
        pos: [8.5, 8.5, 1.5],
        color: [1.0; 3],
        intensity: 1.0,
        radius: 32.0,
        casts_shadow: true,
        spot_dir: [0.0; 3],
        cos_outer: -1.0,
        cos_inner: 0.0,
    };
    let mut env = DdaEnv {
        lights: CpuLights {
            enabled: true,
            points: &[point],
            shadow_strength: 1.0,
            shadow_bias: 1.5,
            ..Default::default()
        },
        ..Default::default()
    };
    let lit = centre(&vxl, &env, 0, 30);
    assert!(lum(lit.0) > 0);
    env.world_shadow = Some(WorldShadowCtx::identity(&Blocked));
    assert_eq!(centre(&vxl, &env, 0, 30), (0x80_00_00_00, 7.0));
    env.lights.shadow_strength = 0.0;
    assert_eq!(centre(&vxl, &env, 0, 30), lit);
}

#[test]
fn separate_glass_panes_in_one_brick_can_hide_the_background() {
    let vxl = Vxl::from_dense(16, |_, _, z| match z {
        2 | 5 => Some(RED),
        6 => Some(BLUE),
        _ => None,
    });
    let mut table = MaterialTable::new();
    table.set(1, Material::alpha_blend(250));
    let env = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(RED.rgb_part(), 1)],
        ..Default::default()
    };
    // Two panes transmit (5/255)^2, below the renderer's 1/256 cutoff.
    assert_eq!(centre(&vxl, &env, 0, 30), (RED.0, 5.0));
}

#[test]
fn world_shadow_is_evaluated_once_per_visible_face() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Count(AtomicUsize);
    impl WorldOccluder for Count {
        fn occluded_world(&self, _: DVec3, _: Vec3, _: f32) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    let vxl = Vxl::from_dense(16, |x, y, z| ([x, y, z] == [8, 8, 1]).then_some(RED));
    let counter = Count(AtomicUsize::new(0));
    let env = DdaEnv {
        lights: CpuLights {
            enabled: true,
            sun: true,
            sun_dir: [0., 0., -1.],
            sun_color: [1.; 3],
            sun_intensity: 1.0,
            sun_casts_shadow: true,
            shadow_strength: 1.0,
            shadow_max_dist: 100.0,
            ..Default::default()
        },
        world_shadow: Some(WorldShadowCtx::identity(&counter)),
        ..Default::default()
    };
    let (fb, _) = render_brickmap_env(
        GridView::from_single_vxl(&vxl),
        &cam_down([8.5, 8.5, 0.]),
        16,
        16,
        &env,
    );
    assert!(fb.iter().filter(|&&c| c == RED.0).count() > 1);
    assert_eq!(counter.0.load(Ordering::Relaxed), 1);
}

#[test]
fn empty_space_skips_stop_at_the_next_populated_chunk() {
    // At negative x and z the absolute upper bound can be zero. The
    // step budget must still cover the whole grid, including missing chunks.
    for side in [4, 8, 16, 64] {
        let vxl = Vxl::from_dense(side, |x, _, _| (x == 0).then_some(BLUE));
        let chunks = [None, Some(GridView::from_single_vxl(&vxl))];
        let cg = crate::ChunkGrid {
            chunks: &chunks,
            origin_chunk_xy: [-2, 0],
            origin_chunk_z: -1,
            chunks_x: 2,
            chunks_y: 1,
            chunks_z: 1,
        };
        let grid = GridView::from_chunk_grid(&cg, side);
        let eye = [-2.0 * f64::from(side) + 0.5, 1.5, -12.0];
        let camera = Camera::from_yaw_pitch(eye, 0.0, 0.0);
        prof::reset();
        let (fb, zb) = render_brickmap(grid, &camera, 2, 2);
        let (_, jumps, _) = prof::read();
        assert_eq!(
            jumps > 0,
            side >= 8,
            "skip only whole bricks at side {side}"
        );
        assert_eq!((fb[3], zb[3]), (BLUE.0, side as f32 - 0.5), "side {side}");
    }
}

#[test]
fn brick_map_chooses_the_largest_empty_box() {
    let vxl = Vxl::from_dense(64, |x, y, z| ([x, y, z] == [1, 2, 3]).then_some(RED));
    let grid = GridView::from_single_vxl(&vxl);
    let (cache, _) = local_cache(&grid, 0);
    let map = cache.current(IVec3::ZERO, 0, 0).unwrap();
    assert_eq!(map.empty_box(IVec3::splat(7)), None);
    assert_eq!(map.empty_box(IVec3::new(8, 1, 1)), Some(3));
    assert_eq!(map.empty_box(IVec3::new(1, 1, 64)), Some(6));
}
