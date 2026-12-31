//! Exercise the real sprite compute pass without a window or a terrain draw.
use super::{SpriteModelUniform, SpritePass};
use crate::bindings::{Bindings, Bound, bind_group, dispatch_pixels, read_words};
use crate::fow::{FogMask, disabled_fog_mask, pack_fog_mask};
use crate::frame::grid_cameras;
use crate::headless_scene::tests::{CAMERA, grid};
use crate::lights::GpuPointLight;
use crate::materials::Palette;
use crate::scene_pass::SceneInputs;
use crate::sprite_model::{SpriteView, ViewFrustum};
use crate::{
    GpuSceneResident, GridWorldTransform, HeadlessGpu, SceneLights, SceneUpload, SceneView,
    SpriteInstance, SpriteInstanceTransform, SpriteModelRegistry, SpriteRegistryResident,
    build_sprite_model_with_materials,
};
use bytemuck::Zeroable;
use roxlap_formats::{
    VoxColor,
    kv6::Kv6,
    material::{Material, MaterialTable},
    sprite::Sprite,
};
use wgpu::{BufferUsages, util::DeviceExt};

const RED: VoxColor = VoxColor(0x80ff_0000);
const BLUE: VoxColor = VoxColor(0x8000_00ff);
const GLASS: VoxColor = VoxColor(0x8000_ff00);

fn sample(
    gpu: &HeadlessGpu,
    pass: &SpritePass,
    objects: &[&Sprite],
    terrain: f32,
    air: Option<crate::AerialFog>,
) -> [u8; 4] {
    sample_lit(gpu, pass, objects, terrain, air, None, &[], |_| ())
}

/// [`sample`] with one point light, and `lights` to fill in the lighting
/// fields of the uniform. A pass that receives shadows needs the bindings
/// of the terrain that casts them.
#[allow(clippy::too_many_arguments)]
fn sample_lit(
    gpu: &HeadlessGpu,
    pass: &SpritePass,
    objects: &[&Sprite],
    terrain: f32,
    air: Option<crate::AerialFog>,
    point: Option<GpuPointLight>,
    casters: &[(u32, Bound)],
    lights: impl Fn(&mut SpriteModelUniform),
) -> [u8; 4] {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut models = SpriteModelRegistry::new();
    let mut instances = vec![];
    for &sprite in objects {
        let id = models.add(build_sprite_model_with_materials(
            &sprite.kv6,
            &sprite.material_map,
        ));
        let mut instance = SpriteInstance::new(id, SpriteInstanceTransform::from_sprite(sprite));
        instance.material = sprite.material;
        instance.alpha_mul = sprite.alpha_mul;
        instance.flags = sprite.flags;
        instances.push(instance);
    }
    let mut reg = SpriteRegistryResident::upload(device, &models, &instances);
    let f = ViewFrustum {
        pos: [0., 0., 0.],
        right: [1., 0., 0.],
        down: [0., 0., 1.],
        forward: [0., 1., 0.],
        half_w: 1.,
        half_h: 1.,
        far: 100.,
    };
    let view = SpriteView {
        frustum: f,
        screen: (1, 1),
        lod_px: 0.,
        clips: &[],
        fog: None,
    };
    let visible = reg.cull_bin_upload(device, queue, &view);
    assert_eq!(visible.count as usize, objects.len());
    let mut palette = MaterialTable::default();
    palette.set(1, Material::alpha_blend(128));
    palette.set(2, Material::volumetric(128));
    palette.set(3, Material::additive(128));
    let palette = Palette::from(&palette);
    let mut uni = SpriteModelUniform {
        cam_right: f.right,
        cam_down: f.down,
        cam_forward: f.forward,
        screen_size: [1, 1],
        tile_size: 16,
        tiles_x: visible.tiles_x,
        instance_count: visible.count,
        fov_y_rad: 1.,
        fog_color: [0., 0., 0., 0.],
        fog_far: if air.is_some() { 8. } else { 1e30 },
        aerial: crate::AerialFog::packed(air),
        volume_distance: 100.,
        has_translucent: u32::from(palette.translucent),
        ..SpriteModelUniform::zeroed()
    };
    uni.density = pass.density.params;
    uni.point_light_count = u32::from(point.is_some());
    lights(&mut uni);
    let point = point.unwrap_or_else(GpuPointLight::zeroed);
    let buf = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let storage = BufferUsages::STORAGE;
    let output = buf(&[0, 0, 0, 255], storage | BufferUsages::COPY_SRC);
    let buffers = [
        (0, buf(bytemuck::bytes_of(&uni), BufferUsages::UNIFORM)),
        (6, buf(&terrain.to_ne_bytes(), storage)),
        (7, output.clone()),
        (
            12,
            buf(bytemuck::cast_slice(palette.rows.as_slice()), storage),
        ),
        (15, buf(bytemuck::bytes_of(&point), storage)),
    ];
    let mut bindings: Bindings = buffers.iter().map(|(b, buf)| (*b, buf.into())).collect();
    bindings.extend(pass.density.bindings());
    bindings.extend(pass.model_bindings((!objects.is_empty()).then_some(&reg)));
    bindings.extend(casters.iter().cloned());
    let group = bind_group(device, "depth test", &pass.pipelines.bgl, &bindings);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    dispatch_pixels(
        &mut encoder,
        "depth test",
        pass.pipelines
            .sprites(device, !casters.is_empty(), pass.density.active()),
        &group,
        (1, 1),
    );
    queue.submit([encoder.finish()]);
    read_words(device, queue, &output, 0, 1).unwrap()[0].to_le_bytes()
}

/// The device and the sprite pass, or `None` if this machine can't run it.
fn sprite_pass() -> Option<(HeadlessGpu, SpritePass)> {
    let Ok(gpu) = HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) else {
        eprintln!("[skip] no GPU adapter reachable");
        return None;
    };
    if gpu.device.limits().max_storage_buffers_per_shader_stage < 14 {
        eprintln!("[skip] adapter cannot bind the sprite pass");
        return None;
    }
    eprintln!("sprite pass test on {}", gpu.adapter_info);
    let pipelines = SpritePass::pipelines(&gpu.device, false);
    let pass = SpritePass::new(&gpu.device, &Palette::default(), pipelines.into());
    Some((gpu, pass))
}

#[test]
fn material_mapped_sprites_obey_opaque_depth() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let draw = |objects: &[&Sprite]| sample(&gpu, &pass, objects, 100., None);
    let mapped = |kv6, y| {
        let mut sprite = Sprite::axis_aligned(kv6, [0., y, 0.]);
        sprite.material_map.push((GLASS.rgb_part(), 1));
        sprite
    };
    let cube = |color, y| mapped(Kv6::solid_cube(2, color), y);
    let ram = cube(RED, 10.);
    let chip = cube(BLUE, 20.);
    let near = draw(&[&ram]);
    // RGB and the opaque depth encoded for the volume pass must agree.
    assert_eq!(near, [255, 0, 0, 23]);
    // The centre ray is parallel to two faces of this lone voxel.
    // Include the lower edge but never smear it across the upper one.
    let mut sparse = mapped(
        Kv6::from_fn(32, 32, 32, |x, y, z| {
            (x == 16 && y == 15 && z == 16).then_some(RED)
        }),
        10.,
    );
    assert_eq!(draw(&[&sparse]), near);
    sparse.p[0] = -1.;
    assert_eq!(draw(&[&sparse]), [0, 0, 0, 255]);

    assert_eq!(draw(&[&chip, &ram]), near);
    assert_eq!(draw(&[&ram, &chip]), near);
    assert_eq!(
        sample(&gpu, &pass, &[&ram, &chip], 5., None),
        [0, 0, 0, 255]
    );

    // A red sprite beyond the fog range should see the green horizon,
    // with the same depth as the clear view.
    let air = crate::AerialFog {
        sky: [
            GLASS.rgb_part(),
            BLUE.rgb_part(),
            BLUE.rgb_part(),
            BLUE.rgb_part(),
        ],
        base_z: 0.,
        layer_height: 10.,
        extra_density: 0.,
        light_dir: [0.; 3],
        light_color: RED.rgb_part(),
        glow: 0.,
    };
    assert_eq!(
        sample(&gpu, &pass, &[&ram], 100., Some(air)),
        [0, 255, 0, near[3]]
    );

    let pane = cube(GLASS, 5.);
    let behind = cube(GLASS, 15.);
    assert_eq!(draw(&[&ram, &behind]), near);
    let filtered = draw(&[&pane, &ram, &chip]);
    assert_eq!(filtered, [127, 128, 0, near[3]]);
    assert_eq!(draw(&[&chip, &ram, &pane]), filtered);
    // Glass drawn before the opaque sprite that hides it leaves no trace.
    assert_eq!(draw(&[&behind, &pane, &ram]), filtered);

    // The same with the camera inside both.
    let (pane_here, ram_here) = (cube(GLASS, 0.5), cube(RED, 0.5));
    let inside = draw(&[&ram_here, &pane_here]);
    assert_eq!(inside[..3], [255, 0, 0]);
    assert_eq!(draw(&[&pane_here, &ram_here]), inside);

    // Glass and the opaque backing share one model. Stopping at the first
    // solid cell would miss that backing and show the more distant chip.
    let mixed = mapped(
        Kv6::from_fn(2, 2, 2, |_, y, _| Some(if y == 0 { GLASS } else { RED })),
        9.,
    );
    assert_eq!(draw(&[&mixed, &chip]), filtered);
    assert_eq!(draw(&[&chip, &mixed]), filtered);

    // Per-instance glass uses the same opaque cutoff as per-voxel glass.
    let mut uniform = pane;
    uniform.material_map.clear();
    uniform.material = 1;
    assert_eq!(draw(&[&uniform, &ram, &chip]), filtered);
    assert_eq!(draw(&[&uniform]), [0, 128, 0, 255]);
}

#[test]
fn distant_water_takes_the_horizon_colour_without_writing_depth() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let mut water = Sprite::axis_aligned(Kv6::solid_cube(2, RED), [0., 12., 0.]);
    water.material = 2;
    let air = crate::AerialFog {
        sky: [BLUE.rgb_part(); 4],
        base_z: 0.,
        layer_height: 10.,
        extra_density: 0.,
        light_dir: [0.; 3],
        light_color: RED.rgb_part(),
        glow: 0.,
    };
    // Two cells absorb about three quarters of the light. The black
    // background still contributes the last quarter, with no depth write.
    let clear = sample(&gpu, &pass, &[&water], 100., None);
    assert_eq!(clear, [192, 0, 0, 255]);
    let foggy = sample(&gpu, &pass, &[&water], 100., Some(air));
    assert_eq!(foggy, [0, 0, clear[0], 255]);
}

/// Scaling a sprite must not change how brightly it is lit.
#[test]
fn sprite_light_does_not_depend_on_scale() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let near = |got: u8, want: f32| (f32::from(got) - want).abs() <= 2.0;
    for scale in [
        [0.25; 3],
        [0.5; 3],
        [1.0; 3],
        [2.0; 3],
        [4.0; 3],
        [1.0, 3.0, 0.5],
    ] {
        // 2x2x2 voxels centred on y = 20, seen along +y.
        let mut cube = Sprite::axis_aligned(Kv6::solid_cube(2, RED), [0., 20., 0.]);
        cube.s[0] = scale[0];
        cube.h[1] = scale[1];
        cube.f[2] = scale[2];

        // Front face normal (0, -1, 0), so N.L = 0.6 at half intensity.
        let sunlit = sample_lit(&gpu, &pass, &[&cube], 100., None, None, &[], |u| {
            u.sun_flags = 1 | 4;
            u.sun_dir = [0.8, -0.6, 0., 0.];
            u.sun_color = [1., 1., 1., 0.5];
        });
        assert!(near(sunlit[0], 255. * 0.3), "sun, {scale:?}: {sunlit:?}");

        // Stylized lighting measures from the centre of the hit voxel. Use
        // enough bands to leave the falloff smooth.
        let light = GpuPointLight {
            pos: [0., 8., 0.],
            radius: 40.,
            color: [1.; 3],
            intensity: 1.,
            cos_outer: -1.,
            cos_inner: -1.,
            ..GpuPointLight::zeroed()
        };
        let lamplit = sample_lit(&gpu, &pass, &[&cube], 100., None, Some(light), &[], |u| {
            u.sun_flags = 4;
            u.style_bands = 250;
        });
        let to_light = glam::Vec3::new(
            -0.5 * scale[0],
            8. - (20. - 0.5 * scale[1]),
            -0.5 * scale[2],
        );
        let dist = to_light.length();
        let want = 255. * (-to_light.y / dist) * (1. - dist / 40.).powi(2);
        assert!(
            near(lamplit[0], want),
            "lamp, {scale:?}: {lamplit:?}, want {want}"
        );
    }
}

#[test]
fn terrain_shadows_sprites_unless_fog_hides_it() {
    let Ok(gpu) = HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) else {
        eprintln!("[skip] no GPU adapter reachable");
        return;
    };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let limit = device.limits().max_storage_buffers_per_shader_stage;
    if limit < crate::device::SPRITE_SHADOW_MIN_STORAGE_BUFFERS {
        eprintln!("[skip] adapter cannot bind sprite shadows");
        return;
    }
    let pipelines = SpritePass::pipelines(device, true);
    let pass = SpritePass::new(device, &Palette::default(), pipelines.into());
    // A roof between the front of the cube and the sun.
    let roof = grid(|_, _, z| (z == 20).then_some(BLUE));
    let scene = GpuSceneResident::upload(device, &SceneUpload { grids: vec![roof] });
    let transform = GridWorldTransform {
        origin: [-16., -4., -30.],
        ..Default::default()
    };
    let camera = [CAMERA];
    let view = SceneView {
        scene: &scene,
        cameras: &camera,
        grid_world: &[transform],
        world_camera: &CAMERA,
        fov_y_rad: 1.,
        max_outer_steps: 64,
    };
    let cube = Sprite::axis_aligned(Kv6::solid_cube(2, RED), [0., 20., 0.]);
    let red = |fog: &[u32], casts: u32| {
        let mut inputs = SceneInputs::new(device, false);
        inputs
            .grid_cameras
            .write(device, queue, &grid_cameras(&view, &SceneLights::default()));
        inputs.fog_mask.write(device, queue, fog);
        let casters = inputs.terrain_for_sprites(&scene);
        sample_lit(&gpu, &pass, &[&cube], 100., None, None, &casters, |u| {
            u.sun_flags = 1 | 4 | casts;
            u.sun_dir = [0., -0.6, -0.8, 0.];
            u.sun_color = [1.; 4];
            u.occ_num_pages = scene.occupancy_num_pages;
            u.occ_page_words = scene.occupancy_page_words;
            u.grid_count = 1;
            u.max_outer_steps = 64;
            u.shadow_max_steps = 256;
            u.shadow_bias = 0.5;
            u.shadow_max_dist = 100.;
            u.shadow_strength = 1.;
        })[0]
    };
    let fog = |cell| {
        pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0; 2],
            width: 1,
            height: 1,
            cell_span: 32,
            decks: &[[0, 255]],
            active_deck: 0,
            memory_dim: 1.,
            memory_desaturate: 0.,
            unseen_occludes: false,
            cells: &[cell],
        })
    };
    let lit = red(&disabled_fog_mask(), 0);
    assert!(lit > 100, "{lit}");
    assert_eq!(red(&disabled_fog_mask(), 2), 0, "no fog");
    assert_eq!(red(&fog(0xbf), 2), 0, "the roof is in sight");
    assert_eq!(red(&fog(0), 2), lit, "the roof was never seen");
}

#[test]
fn translucent_sprites_follow_the_ray_in_either_submission_order() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let pane = |ink, y| {
        let mut sprite = Sprite::axis_aligned(Kv6::solid_cube(2, ink), [0., y, 0.]);
        sprite.material = 1;
        sprite
    };
    let near = pane(RED, 5.);
    let far = pane(BLUE, 12.);
    let draw = |objects: &[&Sprite]| sample(&gpu, &pass, objects, 100., None);
    let orders = [draw(&[&near, &far]), draw(&[&far, &near])];
    assert_eq!(orders, [[128, 0, 64, 255]; 2]);
    // The two sides of a single hollow bell straddle another sprite.
    // No ordering of whole instances can produce red, blue, red.
    let mut shell = Sprite::axis_aligned(
        Kv6::from_fn(2, 12, 2, |_, y, _| (y == 0 || y == 11).then_some(RED)),
        [0., 12., 0.],
    );
    shell.material_map.push((RED.rgb_part(), 1));
    for objects in [[&shell, &far], [&far, &shell]] {
        assert_eq!(draw(&objects), [160, 0, 64, 255]);
    }
    let wall = Sprite::axis_aligned(Kv6::solid_cube(2, GLASS), [0., 15., 0.]);
    for objects in [[&shell, &far, &wall], [&wall, &far, &shell]] {
        assert_eq!(draw(&objects), [128, 63, 64, 36]);
    }

    // A front pane attenuates water and light behind it. A pane cutting
    // through one volume voxel only filters the rear part of that voxel.
    let mut water = pane(BLUE, 12.);
    water.material = 2;
    let mut glow = pane(BLUE, 12.);
    glow.material = 3;
    let middle = pane(RED, 12.5);
    for (front, back, expected) in [
        (&near, &water, [128, 0, 95, 255]),
        (&near, &glow, [128, 0, 64, 255]),
        (&middle, &water, [90, 0, 133, 255]),
    ] {
        for objects in [[front, back], [back, front]] {
            assert_eq!(draw(&objects), expected);
        }
    }
}

#[test]
fn coincident_and_interleaved_sprites_keep_their_combined_opacity() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let skin = |ink, y, alpha_mul| {
        let mut sprite = Sprite::axis_aligned(Kv6::solid_cube(2, ink), [0., y, 0.]);
        sprite.material = 1;
        sprite.alpha_mul = alpha_mul;
        sprite
    };
    let draw = |objects: &[&Sprite]| sample(&gpu, &pass, objects, 100., None);
    let a = skin(RED, 7., 255);
    let b = skin(BLUE, 7., 255);
    assert_eq!(draw(&[&a, &b]), [96, 0, 96, 255]);
    assert_eq!(draw(&[&b, &a]), draw(&[&a, &b]));

    // A coplanar group and the interior of a volume can both cross the
    // storage boundary. Neither may lose nor double-count an event.
    let pale = skin(RED, 7., 32);
    let alpha = 128.0_f32 * 32.0 / (255.0 * 255.0);
    let visible = |n| (255.0 * (1.0 - (1.0 - alpha).powi(n))).round() as u8;
    assert_eq!(draw(&[&pale; 27]), [visible(27), 0, 0, 255]);
    let mut mist = skin(RED, 18., 32);
    mist.material = 2;
    mist.kv6 = Kv6::from_fn_keep_interior(2, 20, 2, |_, _, _| Some(RED), |_| true);
    assert_eq!(draw(&[&mist]), [visible(20), 0, 0, 255]);
    let mut blue_mist = skin(BLUE, 7., 255);
    blue_mist.material = 2;
    let mut red_mist = skin(RED, 7., 255);
    red_mist.material = 2;
    for order in [[&red_mist, &blue_mist], [&blue_mist, &red_mist]] {
        assert_eq!(draw(&order), [120, 0, 120, 255]);
        // Only half of the first voxel lies before the terrain.
        assert_eq!(sample(&gpu, &pass, &order, 6.5, None), [64, 0, 64, 255]);
    }

    // Keep all 16 layers visible. A small fixed stack would lose the
    // rear panes, and a pivot sort puts all sides of one shell together.
    let mut shells = Vec::new();
    for i in 0..8 {
        let mut shell = skin(RED, 20., 32);
        let width = 4 + 2 * i;
        let ink = if i % 2 == 0 { RED } else { BLUE };
        shell.kv6 = Kv6::from_fn(2, width, 2, |_, y, _| {
            (y == 0 || y + 1 == width).then_some(ink)
        });
        shells.push(shell);
    }
    let mut refs: Vec<_> = shells.iter().collect();
    let result = draw(&refs);
    refs.reverse();
    assert_eq!(draw(&refs), result);
    let mut expected = [0.0_f32; 3];
    for i in (0..8).rev().chain(0..8) {
        expected[i % 2 * 2] += alpha * (1.0 - expected.iter().sum::<f32>());
    }
    assert_eq!(result[..3], expected.map(|c| (c * 255.).round() as u8));
}

#[test]
fn world_volume_matches_split_boxes_and_stops_at_terrain() {
    let Some((gpu, pass)) = sprite_pass() else {
        return;
    };
    let water = |y, depth| {
        let mut s = Sprite::axis_aligned(Kv6::solid_cube(1, BLUE), [0., y, 0.]);
        s.s[0] = 4.;
        s.h[1] = depth;
        s.f[2] = 4.;
        s.material = 2;
        s.flags |= roxlap_formats::sprite::SPRITE_FLAG_VOLUME_WORLD;
        s
    };
    let mut whole = water(10., 4.);
    let a = water(9., 2.);
    let b = water(11., 2.);
    for (terrain, blue) in [(9., 128), (10., 192), (12., 239)] {
        let expected = [0, 0, blue, 255];
        assert_eq!(sample(&gpu, &pass, &[&whole], terrain, None), expected);
        assert_eq!(sample(&gpu, &pass, &[&b, &a], terrain, None), expected);
    }
    let mut left = water(10., 4.);
    let mut right = water(10., 4.);
    left.p[0] = -2.;
    right.p[0] = 2.;
    assert_eq!(
        sample(&gpu, &pass, &[&left, &right], 12., None),
        [0, 0, 239, 255]
    );
    assert_eq!(
        sample(&gpu, &pass, &[&water(0., 8.)], 12., None),
        [0, 0, 239, 255]
    );
    whole.flags = 0;
    assert_eq!(sample(&gpu, &pass, &[&whole], 12., None), [0, 0, 128, 255]);
}

#[test]
fn density_stops_at_terrain_and_opaque_sprites_and_blends_across_glass() {
    let Some((gpu, mut pass)) = sprite_pass() else {
        return;
    };
    let field = crate::DensityField {
        origin: [-1., 2., -1.],
        cell_size: 2.,
        dimensions: [1, 3, 1],
        voxels: &[[128, 0, 0, 128]; 3],
    };
    assert!(pass.density.upload(&gpu.device, &gpu.queue, Some(field)));
    let draw = |sprites: &[&Sprite], depth| sample(&gpu, &pass, sprites, depth, None);
    let far = Sprite::axis_aligned(Kv6::solid_cube(2, BLUE), [0., 12., 0.]);
    let near = Sprite::axis_aligned(Kv6::solid_cube(2, BLUE), [0., 5., 0.]);
    assert_eq!(draw(&[&far], 1.), [0, 0, 0, 255]);
    assert_eq!(draw(&[], 4.), [128, 0, 0, 255]);
    assert_eq!(draw(&[&far], 4.), [128, 0, 0, 255]);
    assert_eq!(draw(&[&near], 100.), [128, 0, 127, 10]);
    let mut glass = Sprite::axis_aligned(Kv6::solid_cube(2, GLASS), [0., 5., 0.]);
    glass.material = 1;
    let px = draw(&[&glass, &far], 100.);
    for (got, want) in px.into_iter().zip([176, 64, 16, 28]) {
        assert!(got.abs_diff(want) <= 1, "{px:?}");
    }
    assert!(pass.density.upload(&gpu.device, &gpu.queue, None));
    assert_eq!(sample(&gpu, &pass, &[&near], 100., None), [0, 0, 255, 10]);
}

#[test]
fn density_tracks_uploads_inside_the_volume_and_overlapping_media() {
    let Some((gpu, mut pass)) = sprite_pass() else {
        return;
    };
    let draw = |pass: &SpritePass, sprites: &[&Sprite], t| sample(&gpu, pass, sprites, t, None);
    let mut field = crate::DensityField {
        origin: [-0.5, -0.5, -0.5],
        cell_size: 1.,
        dimensions: [1, 4, 1],
        voxels: &[[128, 0, 0, 128]; 4],
    };
    let upload = |pass: &mut SpritePass, f| pass.set_density(&gpu.device, &gpu.queue, Some(f));
    assert!(upload(&mut pass, field));
    assert_eq!(draw(&pass, &[], 1.), [128, 0, 0, 255]);
    field.voxels = &[[0, 0, 128, 128]; 4];
    assert!(upload(&mut pass, field));
    assert_eq!(draw(&pass, &[], 1.), [0, 0, 128, 255]);
    assert!(!upload(
        &mut pass,
        crate::DensityField {
            cell_size: 0.,
            ..field
        }
    ));
    assert_eq!(draw(&pass, &[], 1.), [0, 0, 128, 255]);
    field.origin[0] = 0.5;
    assert!(upload(&mut pass, field));
    assert_eq!(draw(&pass, &[], 10.), [0, 0, 0, 255]);
    let smaller = crate::DensityField {
        origin: [-0.5, 1., -0.5],
        dimensions: [1, 2, 1],
        voxels: &field.voxels[..2],
        ..field
    };
    assert!(upload(&mut pass, smaller));
    let mut mist = Sprite::axis_aligned(Kv6::solid_cube(2, RED), [0., 2., 0.]);
    mist.material = 2;
    assert_eq!(draw(&pass, &[&mist], 10.), [120, 0, 120, 255]);
    // Halfway between a red cell and vacuum the red channel follows
    // opacity exactly, without a dark fringe from filtering twice.
    let edge = crate::DensityField {
        origin: [-1., 1., -0.5],
        dimensions: [2, 1, 1],
        cell_size: 1.,
        voxels: &[[128, 0, 0, 128], [0; 4]],
    };
    assert!(upload(&mut pass, edge));
    assert_eq!(draw(&pass, &[], 10.), [64, 0, 0, 255]);
    assert!(pass.set_density(&gpu.device, &gpu.queue, None));
    assert_eq!(draw(&pass, &[&mist], 10.), [192, 0, 0, 255]);
}
