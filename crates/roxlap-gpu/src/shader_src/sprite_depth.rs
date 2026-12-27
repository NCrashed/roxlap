//! Exercise the real sprite compute pass without a window or a terrain draw.
use crate::{
    HeadlessGpu, SpriteInstance, SpriteInstanceTransform, SpriteModelRegistry, SpriteModelUniform,
    SpriteRegistryResident, build_sprite_model_with_materials, cached_bind_group,
    lights::GpuPointLight, material_palette, sprite_model::ViewFrustum,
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
    pipeline: &wgpu::ComputePipeline,
    objects: &[&Sprite],
    terrain: f32,
    air: Option<crate::AerialFog>,
) -> [u8; 4] {
    sample_lit(gpu, pipeline, objects, terrain, air, None, |_| ())
}

/// [`sample`] with one point light, and `lights` to fill in the lighting
/// fields of the uniform.
fn sample_lit(
    gpu: &HeadlessGpu,
    pipeline: &wgpu::ComputePipeline,
    objects: &[&Sprite],
    terrain: f32,
    air: Option<crate::AerialFog>,
    point: Option<GpuPointLight>,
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
    let (visible, tiles_x, _) = reg.cull_bin_upload(device, queue, &f, 1, 1, 16, 0., &[], None, 0);
    assert_eq!(visible as usize, objects.len());
    let mut palette = MaterialTable::default();
    palette.set(1, Material::alpha_blend(128));
    let (materials, translucent, _) = material_palette(&palette);
    let mut uni = SpriteModelUniform {
        cam_right: f.right,
        cam_down: f.down,
        cam_forward: f.forward,
        screen_size: [1, 1],
        tile_size: 16,
        tiles_x,
        instance_count: visible,
        fov_y_rad: 1.,
        fog_color: [0., 0., 0., 0.],
        fog_far: if air.is_some() { 8. } else { 1e30 },
        aerial: crate::AerialFog::packed(air),
        volume_distance: 100.,
        has_translucent: u32::from(translucent),
        ..SpriteModelUniform::zeroed()
    };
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
    let buffers = vec![
        (0, buf(bytemuck::bytes_of(&uni), BufferUsages::UNIFORM)),
        (1, reg.occupancy),
        (2, reg.colors),
        (3, reg.color_offsets),
        (4, reg.model_meta),
        (5, reg.instances),
        (6, buf(&terrain.to_ne_bytes(), storage)),
        (7, output.clone()),
        (8, reg.tile_ranges),
        (9, reg.tile_instances),
        (10, reg.dirs),
        (11, reg.colmul),
        (12, buf(bytemuck::cast_slice(materials.as_slice()), storage)),
        (13, reg.materials_vox),
        (15, buf(bytemuck::bytes_of(&point), storage)),
    ];
    let mut slot = None;
    let bg = cached_bind_group(
        &mut slot,
        device,
        "depth test",
        &pipeline.get_bind_group_layout(0),
        buffers,
        vec![],
        &[],
    );
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    wgpu::util::DownloadBuffer::read_buffer(device, queue, &output.slice(..), move |r| {
        tx.send(r.unwrap()[..].try_into().unwrap()).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap()
}

/// The device and the sprite pass, or `None` if this machine can't run it.
fn sprite_pass() -> Option<(HeadlessGpu, wgpu::ComputePipeline)> {
    let Ok(gpu) = HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) else {
        eprintln!("[skip] no GPU adapter reachable");
        return None;
    };
    if gpu.device.limits().max_storage_buffers_per_shader_stage < 14 {
        eprintln!("[skip] adapter cannot bind the sprite pass");
        return None;
    }
    eprintln!("sprite pass test on {}", gpu.adapter_info);
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(super::sprite_shader_source(false).into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("march"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    Some((gpu, pipeline))
}

#[test]
fn material_mapped_sprites_obey_opaque_depth() {
    let Some((gpu, pipeline)) = sprite_pass() else {
        return;
    };
    let draw = |objects: &[&Sprite]| sample(&gpu, &pipeline, objects, 100., None);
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
        sample(&gpu, &pipeline, &[&ram, &chip], 5., None),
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
        sample(&gpu, &pipeline, &[&ram], 100., Some(air)),
        [0, 255, 0, near[3]]
    );

    let pane = cube(GLASS, 5.);
    let behind = cube(GLASS, 15.);
    assert_eq!(draw(&[&ram, &behind]), near);
    let filtered = draw(&[&pane, &ram, &chip]);
    assert_eq!(filtered, [127, 128, 0, near[3]]);
    assert_eq!(draw(&[&chip, &ram, &pane]), filtered);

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

/// Scaling a sprite must not change how brightly it is lit.
#[test]
fn sprite_light_does_not_depend_on_scale() {
    let Some((gpu, pipeline)) = sprite_pass() else {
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
        let sunlit = sample_lit(&gpu, &pipeline, &[&cube], 100., None, None, |u| {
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
        let lamplit = sample_lit(&gpu, &pipeline, &[&cube], 100., None, Some(light), |u| {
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
