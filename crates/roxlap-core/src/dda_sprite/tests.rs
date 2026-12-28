use roxlap_formats::VoxColor;
use roxlap_formats::kv6::Kv6;
use roxlap_formats::material::{Material, MaterialTable};

use super::*;
use crate::Camera;
use crate::camera_math;
use crate::color::rgb_to_f32;
use crate::dda::CpuLights;

mod cast;
mod clip;
mod depth;
mod lights;
mod materials;
mod pose;

const SIZE: u32 = 64;
const CENTRE: usize = (SIZE / 2 * SIZE + SIZE / 2) as usize;
const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const COPPER: VoxColor = VoxColor(0x80_C0_40_20);
const GREY: u32 = 0x80_20_20_20;

fn settings() -> OpticastSettings {
    OpticastSettings::for_oracle_framebuffer(SIZE, SIZE)
}

/// Camera at the origin looking down +y, 90° field of view.
fn cam_looking_y() -> CameraState {
    let camera = Camera {
        pos: [0.0; 3],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    camera_math::derive(&camera, SIZE, SIZE, 32.0, 32.0, 32.0)
}

/// The image test sprites are drawn into.
#[derive(Clone, Debug, PartialEq)]
struct Frame {
    fb: Vec<u32>,
    zb: Vec<f32>,
}

impl Frame {
    fn new(background: u32, depth: f32) -> Self {
        let n = (SIZE * SIZE) as usize;
        Self {
            fb: vec![background; n],
            zb: vec![depth; n],
        }
    }

    fn draw_sprite(&mut self, sprite: &Sprite) -> u32 {
        draw_sprite_dda(
            &mut self.fb,
            &mut self.zb,
            SIZE as usize,
            SIZE,
            SIZE,
            &cam_looking_y(),
            &settings(),
            sprite,
        )
    }

    /// Draw `dense` with its pivot `y` straight ahead of the camera.
    fn draw(&mut self, dense: &SpriteDense, y: f32, shade: SpriteShade) -> u32 {
        self.draw_posed(dense, y, IDENTITY, 0, Some(shade))
    }

    fn draw_posed(
        &mut self,
        dense: &SpriteDense,
        y: f32,
        [s, h, f]: [[f32; 3]; 3],
        flags: u32,
        shade: Option<SpriteShade>,
    ) -> u32 {
        draw_sprite_dense_shaded(
            &mut self.fb,
            &mut self.zb,
            SIZE as usize,
            SIZE,
            SIZE,
            &cam_looking_y(),
            &settings(),
            dense,
            [0.0, y, 0.0],
            s,
            h,
            f,
            flags,
            shade,
        )
    }
}

/// Material table with `material` as id 1.
fn palette(material: Material) -> MaterialTable {
    let mut table = MaterialTable::new();
    table.set(1, material);
    table
}

/// Draw with uniform material `material` from `materials`, no lights.
fn shade_with(materials: &MaterialTable, material: u8) -> SpriteShade<'_> {
    SpriteShade {
        materials,
        material,
        alpha_mul: 255,
        tint: 0x00FF_FFFF,
        lights: CpuLights::default(),
        shadow: None,
    }
}

/// One voxel thick. A cube is hollow, so a ray would cross two layers.
fn pane(color: VoxColor) -> SpriteDense {
    SpriteDense::from_kv6(&Kv6::solid_box(12, 1, 12, color))
}

fn cube(side: u32, color: VoxColor) -> SpriteDense {
    SpriteDense::from_kv6(&Kv6::solid_cube(side, color))
}

/// A white sun towards `sun_dir`, casting full shadows, and no ambient.
fn sun(sun_dir: [f32; 3]) -> CpuLights<'static> {
    CpuLights {
        enabled: true,
        sun: true,
        sun_dir,
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        sun_casts_shadow: true,
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        shadow_max_dist: 100.0,
        ..CpuLights::default()
    }
}

/// `back` seen through a layer of `front` with the given opacity.
fn mix(back: u32, front: u32, opacity: f32) -> Vec3 {
    rgb_to_f32(back).lerp(rgb_to_f32(front), opacity)
}

/// Compare a pixel with a `0..1` colour, allowing for rounding.
#[track_caller]
fn assert_color(got: u32, want: Vec3, what: &str) {
    let error = (rgb_to_f32(got) - want).abs().max_element() * 255.0;
    assert!(error <= 2.0, "{what}: got {got:08x}, want {want}");
}
