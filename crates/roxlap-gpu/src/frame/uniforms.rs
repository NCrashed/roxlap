//! Host-side packing shared by the surface and headless scene marchers.
use super::*;

pub(crate) fn side_shades(s: [i8; 6]) -> [[i32; 4]; 2] {
    // Voxlap stamps each signed input byte into the high byte verbatim.
    let [top, bottom, left, right, up, down] = s.map(|x| i32::from(x as u8));
    [[top, bottom, left, right], [up, down, 0, 0]]
}

fn vec4([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

impl SceneDdaUniform {
    /// Start with the shared scene state. Each caller supplies its output
    /// size, depth policy, fog and projection settings via struct update.
    pub(super) fn for_scene(
        scene: &GpuSceneResident,
        camera: &Camera,
        lights: &SceneLights,
        volume: VolumetricLight,
        side_shades: [[i32; 4]; 2],
        cutout: Option<GpuViewCutout>,
        sun_flags: u32,
        point_light_count: u32,
    ) -> Self {
        let [side_shades0, side_shades1] = side_shades;
        Self {
            grid_count: scene.grid_count,
            occ_page_words: scene.occupancy_page_words,
            occ_num_pages: scene.occupancy_num_pages,
            sky_cam: SceneDdaPerGridCamera::from_camera(camera),
            side_shades0,
            side_shades1,
            sun_color: vec4(lights.sun_color, lights.sun_intensity),
            ambient_color: vec4(lights.ambient, lights.shadow_strength),
            sun_flags,
            point_light_count,
            shadow_max_steps: lights.shadow_max_steps,
            volume_steps: volume.steps,
            shadow_bias: lights.shadow_bias,
            shadow_max_dist: lights.shadow_max_dist,
            volume_density: volume.density,
            volume_distance: volume.max_distance,
            shadow_tint: vec4(lights.shadow_tint, 0.),
            style_bands: lights.style_bands,
            cutout_a: cutout.map_or([0.; 4], |c| [c.margin, c.tan_outer, c.tan_inner, 1.]),
            caustics: lights.caustics,
            ..Self::zeroed()
        }
    }

    /// The sky and sprites share the world camera. Grid cameras may be
    /// transformed or absent entirely on a sprite-only frame.
    pub(super) fn sprites(
        &self,
        lights: &SceneLights,
        pass: &VisibleSprites,
        translucent: bool,
        emissive: bool,
    ) -> SpriteModelUniform {
        SpriteModelUniform {
            cam_pos: self.sky_cam.pos,
            cam_right: self.sky_cam.right,
            cam_down: self.sky_cam.down,
            cam_forward: self.sky_cam.forward,
            fog_color: self.fog_color,
            screen_size: self.screen_size,
            instance_count: pass.visible,
            fog_far: self.fog_far,
            fov_y_rad: self.fov_y_rad,
            tiles_x: pass.tiles_x,
            tile_size: SPRITE_TILE_SIZE,
            has_translucent: u32::from(translucent),
            sun_dir: vec4(lights.world_sun_dir, 0.),
            sun_color: self.sun_color,
            ambient_color: vec4(lights.ambient, 0.),
            sun_flags: lights::sun_flags(
                lights.world_sun_dir != [0.; 3],
                lights.sun_casts_shadow,
                lights.enabled,
            ),
            point_light_count: lights.sprite_points().len() as u32,
            has_emissive: u32::from(emissive),
            volume_distance: self.volume_distance,
            shadow_tint: self.shadow_tint,
            style_bands: self.style_bands,
            occ_num_pages: self.occ_num_pages,
            occ_page_words: self.occ_page_words,
            grid_count: self.grid_count,
            max_outer_steps: self.max_outer_steps,
            shadow_max_steps: self.shadow_max_steps,
            shadow_bias: self.shadow_bias,
            shadow_max_dist: self.shadow_max_dist,
            shadow_strength: lights.shadow_strength,
            caustics: self.caustics,
            aerial: self.aerial,
            ..SpriteModelUniform::zeroed()
        }
    }
}

pub(super) fn frustum(
    camera: &Camera,
    size: (u32, u32),
    fov_y_rad: f32,
) -> sprite_model::ViewFrustum {
    #[allow(clippy::cast_precision_loss)]
    let aspect = size.0 as f32 / size.1 as f32;
    let half_h = (fov_y_rad * 0.5).tan();
    sprite_model::ViewFrustum {
        pos: camera.position,
        right: camera.right,
        down: camera.down,
        forward: camera.forward,
        half_w: half_h * aspect,
        half_h,
        far: 1.0e9,
    }
}
