//! Compose one CPU frame into the colour and depth buffers. Presentation
//! and the final colour grade happen later, in the presentation pass.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use glam::Vec3;
use roxlap_core::camera_math::{self, CameraState};
use roxlap_core::dda_sprite::{
    ClipFlipbook, SpriteDense, SpriteOccluder, SpriteShade, draw_sprite_dense_shaded,
};
use roxlap_core::opticast::OpticastSettings;
use roxlap_core::{
    Camera, CompositeOccluder, CpuLights, CpuPointLight, WorldOccluder, render_sky_fill,
};
use roxlap_formats::sprite::{SPRITE_FLAG_INVISIBLE, Sprite};
use roxlap_scene::Scene;
use roxlap_scene::occluder::SceneOccluder;
use roxlap_scene::render::{
    ComposedFrameParams, CpuFog, SceneRenderScratch, SceneViewCutout, render_scene_composed_frame,
};

use super::{CpuBackend, DenseCacheEntry, dense_or_decode};
use crate::fow_cull::FogSpriteCull;
use crate::{AerialFog, FrameParams, SceneState, ViewCutout};

/// Match the host projection to the actual ray grid. Scaling the focal
/// length by the vertical ratio keeps the vertical field of view fixed.
#[allow(clippy::cast_precision_loss)]
fn projection(src: &OpticastSettings, width: u32, height: u32) -> Option<OpticastSettings> {
    if width == 0 || height == 0 {
        return None;
    }
    if (src.xres, src.yres) == (width, height) {
        return Some(*src);
    }
    let sx = width as f32 / src.xres.max(1) as f32;
    let sy = height as f32 / src.yres.max(1) as f32;
    Some(OpticastSettings {
        xres: width,
        yres: height,
        y_start: 0,
        y_end: height,
        hx: src.hx * sx,
        hy: src.hy * sy,
        hz: src.hz * sy,
        ..*src
    })
}

fn view_cutout(cut: ViewCutout, cam: &CameraState, hz: f32, ssaa: u32) -> Option<SceneViewCutout> {
    let [_, _, z] = crate::camera_coords(cam, cut.focus_world);
    if f64::from(z) < crate::CUTOUT_NEAR_Z || hz <= 0.0 {
        return None;
    }
    // Radius and feather arrive in logical pixels, hz in render pixels.
    #[allow(clippy::cast_precision_loss)]
    let scale = ssaa.max(1) as f32;
    let (tan_outer, tan_inner) =
        crate::cutout_cone_tans(cut.radius_px * scale, cut.feather_px * scale, hz);
    Some(SceneViewCutout {
        tan_outer,
        tan_inner,
        focus_world: cut.focus_world.map(f64::from),
        margin: cut.margin.max(0.0),
        z_bias: f64::from(cut.z_bias),
    })
}

/// Grant shadow slots in the same order as the GPU — sun, points, spots.
/// Return the excess for logging only when the count changes.
fn grant_shadows(
    points: &mut [CpuPointLight],
    sun_casts: bool,
    warned: &mut usize,
) -> Option<usize> {
    let mut requested = usize::from(sun_casts);
    for light in points.iter_mut().filter(|p| p.casts_shadow) {
        requested += 1;
        light.casts_shadow = requested <= roxlap_gpu::MAX_SHADOW_CASTERS;
    }
    let demoted = requested.saturating_sub(roxlap_gpu::MAX_SHADOW_CASTERS);
    let previous = std::mem::replace(warned, demoted);
    (demoted > 0 && demoted != previous).then_some(demoted)
}

fn world_lights<'a>(
    frame: &FrameParams,
    points: &'a mut Vec<CpuPointLight>,
    warned: &mut usize,
) -> CpuLights<'a> {
    let Some(rig) = frame.lights else {
        return CpuLights::default();
    };
    points.reserve(rig.points.len() + rig.spots.len());
    points.extend(rig.points.iter().map(|p| CpuPointLight {
        pos: p.position,
        color: p.color,
        intensity: p.intensity,
        radius: p.radius,
        casts_shadow: p.casts_shadow,
        // A 180° outer cone disables the spot mask.
        spot_dir: [0., 0., 1.],
        cos_inner: -1.,
        cos_outer: -1.,
    }));
    points.extend(rig.spots.iter().map(|s| CpuPointLight {
        pos: s.position,
        color: s.color,
        intensity: s.intensity,
        radius: s.radius,
        casts_shadow: s.casts_shadow,
        spot_dir: s.axis(),
        cos_inner: s.cos_inner(),
        cos_outer: s.cos_outer(),
    }));
    let sun_casts = rig.sun.is_some_and(|sun| sun.casts_shadow);
    if let Some(demoted) = grant_shadows(points, sun_casts, warned) {
        log::warn!(
            "CPU: {demoted} shadow-casting point lights > MAX_SHADOW_CASTERS ({}); demoting the excess to shadowless",
            roxlap_gpu::MAX_SHADOW_CASTERS
        );
    }

    let mut lights = CpuLights {
        enabled: true,
        caustics: frame.caustics.map(|c| (c, glam::Affine3A::IDENTITY)),
        points,
        ambient: rig.ambient,
        bands: rig.bands,
        shadow_tint: rig.shadow_tint,
        shadow_strength: rig.shadow_strength,
        shadow_bias: rig.shadow_bias_voxels,
        shadow_max_dist: rig.shadow_max_dist,
        ..CpuLights::default()
    };
    if let Some(sun) = rig.sun {
        lights.sun = true;
        lights.sun_casts_shadow = sun_casts;
        lights.sun_color = sun.color;
        lights.sun_intensity = sun.intensity;
        // The rig gives travel direction. Shading needs direction to the sun.
        let travel = Vec3::from_array(sun.direction);
        let len = travel.length();
        if len > 1e-6 {
            lights.sun_dir = (-travel / len).to_array();
        }
    }
    lights
}

fn sprite_shadows(draw_sprites: bool, lights: CpuLights<'_>) -> bool {
    draw_sprites
        && lights.enabled
        && lights.shadow_strength > 0.
        && (lights.sun_casts_shadow || lights.points.iter().any(|p| p.casts_shadow))
}

/// A cached model/limb or a selected frame in an animated clip.
#[derive(Clone, Copy)]
enum Volume<'a> {
    Model(&'a [Option<DenseCacheEntry>], usize),
    Clip(&'a [ClipFlipbook], usize, usize),
}

#[derive(Clone, Copy)]
struct Instance<'a> {
    pose: &'a Sprite,
    anchor: [f32; 3],
    volume: Volume<'a>,
}

impl<'a> Instance<'a> {
    fn visible(self, hidden: bool) -> Option<Self> {
        (!hidden && self.pose.flags & SPRITE_FLAG_INVISIBLE == 0).then_some(self)
    }

    fn resolve(self) -> Option<VisibleSprite<'a>> {
        let dense = match self.volume {
            Volume::Model(cache, id) => dense_or_decode(cache, id, self.pose),
            Volume::Clip(books, book, frame) => books.get(book)?.frame_arc(frame)?,
        };
        Some((self.pose, dense))
    }
}

/// Compute visibility once before terrain mutably borrows the scene.
/// Without cutaways or fog the iterator is never walked and no mask is allocated.
fn hidden_sprites<'a>(
    scene: &Scene,
    frame: &FrameParams,
    instances: impl Iterator<Item = Instance<'a>>,
) -> Vec<bool> {
    if !frame.draw_sprites {
        return Vec::new();
    }
    let cuts: Vec<_> = scene
        .render_grids()
        .filter_map(|(_, g)| g.cutaway_volume())
        .collect();
    let fog = FogSpriteCull::resolve(scene, frame.fow);
    if cuts.is_empty() && fog.is_none() {
        return Vec::new();
    }
    instances
        .map(|s| {
            let p = Vec3::from_array(s.anchor).as_dvec3();
            cuts.iter().any(|v| v.hides_point(p)) || fog.as_ref().is_some_and(|f| f.hides(s.anchor))
        })
        .collect()
}

type VisibleSprite<'a> = (&'a Sprite, Arc<SpriteDense>);

fn sprite_occluder<'a>(sprites: impl Iterator<Item = Instance<'a>>) -> Option<SpriteOccluder> {
    let mut occluder = SpriteOccluder::new();
    for (s, dense) in sprites
        .filter(|s| s.pose.casts_shadow())
        .filter_map(Instance::resolve)
    {
        occluder.push(dense, s.p, s.s, s.h, s.f);
    }
    (!occluder.is_empty()).then_some(occluder)
}

/// The directional fog pass uses the final world depth. Disable terrain
/// fog when it runs, so a hit never receives both fog treatments.
fn scene_params<'a>(
    camera: &'a Camera,
    settings: &'a OpticastSettings,
    frame: &'a FrameParams<'_>,
    shared: &'a SceneState,
) -> (ComposedFrameParams<'a>, Option<AerialFog>) {
    let aerial = frame.aerial_fog.filter(|_| frame.fog_max_scan_dist > 0);

    let mut params = ComposedFrameParams::new(camera, settings);
    params.fog = CpuFog {
        color: frame.fog_color.0,
        max_scan_dist: if aerial.is_some() {
            0
        } else {
            frame.fog_max_scan_dist
        },
        side_shades: frame.side_shades,
    };
    params.sky_color = frame.sky_color.0;
    params.sky = frame.sky;
    params.materials = Some(&shared.materials);
    params.terrain_materials = &shared.terrain_materials;
    params.projected_sun = frame.projected_sun;
    params.fow = frame.fow;

    (params, aerial)
}

/// Colour and forward depth share the projection and active extent.
struct Target<'a> {
    pixels: &'a mut [u32],
    depth: &'a mut [f32],
    settings: &'a OpticastSettings,
    cam: CameraState,
}

impl Target<'_> {
    fn terrain(
        &mut self,
        scene: &mut Scene,
        params: &ComposedFrameParams,
        scratch: &mut SceneRenderScratch,
    ) {
        let (w, h) = (self.settings.xres, self.settings.yres);
        let _ = render_scene_composed_frame(
            self.pixels,
            self.depth,
            w as usize,
            w,
            h,
            scene,
            params,
            scratch,
        );
        // Panorama also covers margins outside every grid's screen rect.
        if let Some(sky) = params.sky {
            render_sky_fill(
                self.pixels,
                self.depth,
                w as usize,
                w,
                h,
                &self.cam,
                self.settings,
                sky,
            );
        }
    }

    fn sprites<'a>(
        &mut self,
        sprites: impl Iterator<Item = Instance<'a>>,
        scene: &Scene,
        params: &ComposedFrameParams,
        shared: &SceneState,
        shadows: bool,
    ) {
        let mut sprites = sprites.filter_map(Instance::resolve).peekable();
        if sprites.peek().is_none() {
            return;
        }
        // Build only once terrain has released its mutable scene borrow.
        let grids = shadows
            .then(|| SceneOccluder::build(scene, params.fow))
            .filter(|o| !o.is_empty());
        let combined;
        let shadow: Option<&dyn WorldOccluder> = match (grids.as_ref(), params.sprite_occluder) {
            (Some(grid), Some(casters)) => {
                combined = CompositeOccluder {
                    a: grid,
                    b: casters,
                };
                Some(&combined)
            }
            (Some(grid), None) => Some(grid),
            (None, casters) => casters,
        };
        for (s, dense) in sprites {
            let shade = SpriteShade {
                materials: &shared.materials,
                material: s.material,
                alpha_mul: s.alpha_mul,
                tint: s.tint,
                lights: params.lights,
                shadow: if s.receives_shadow() { shadow } else { None },
            };
            let _ = draw_sprite_dense_shaded(
                self.pixels,
                self.depth,
                self.settings.xres as usize,
                self.settings.xres,
                self.settings.yres,
                &self.cam,
                self.settings,
                &dense,
                s.p,
                s.s,
                s.h,
                s.f,
                s.flags,
                Some(shade),
            );
        }
    }
}

impl CpuBackend {
    fn begin_frame(&mut self, frame: &FrameParams) -> Option<OpticastSettings> {
        let (width, height) = self.render_dims();
        let settings = projection(frame.settings, width, height)?;
        self.last_dims = (width, height);
        self.last_ssaa = self.ssaa;
        self.last_hxyz = (settings.hx, settings.hy, settings.hz);
        self.tint = frame.tint.and_then(crate::Tint::quantized);
        let len = width as usize * height as usize;
        // Clearing the vectors retains their allocations after a resize.
        self.framebuffer.clear();
        self.framebuffer.resize(len, self.clear_sky);
        self.zbuffer.clear();
        self.zbuffer.resize(len, f32::INFINITY);
        if frame.draw_sprites {
            self.ensure_dense_caches();
        }
        Some(settings)
    }

    pub(crate) fn render(
        &mut self,
        scene: &mut Scene,
        camera: &Camera,
        frame: &FrameParams,
        shared: &SceneState,
    ) {
        let Some(settings) = self.begin_frame(frame) else {
            return;
        };
        let (width, height) = self.last_dims;
        let cam = camera_math::derive(camera, width, height, settings.hx, settings.hy, settings.hz);
        let cutout = frame
            .view_cutout
            .and_then(|c| view_cutout(c, &cam, settings.hz, self.ssaa));
        let mut points = Vec::new();
        let (mut params, aerial) = scene_params(camera, &settings, frame, shared);
        params.lights = world_lights(frame, &mut points, &mut self.shadow_demote_warned);
        params.view_cutout = cutout.as_ref();
        let shadows = sprite_shadows(frame.draw_sprites, params.lights);

        // Both passes consume the same visible poses and cached volumes.
        // Cloning the iterator shares all decoded geometry.
        let statics = self
            .sprites
            .iter()
            .zip(&self.sprite_models)
            .map(|(pose, &id)| Instance {
                pose,
                anchor: pose.p,
                volume: Volume::Model(&self.model_dense, id),
            });
        // Cull a KFA actor as one unit, even if a limb crosses a deck boundary.
        let limbs = self.kfa_limbs.iter().enumerate().map(|(i, pose)| Instance {
            pose,
            anchor: self.kfa_limb_root[i],
            volume: Volume::Model(&self.limb_dense, i),
        });
        let dynamics = self
            .dyn_sprites
            .iter()
            .enumerate()
            .map(|(i, pose)| Instance {
                pose,
                anchor: pose.p,
                volume: match shared.dyn_clip[i] {
                    Some((book, fr)) => Volume::Clip(&self.clip_books, book, fr),
                    None => Volume::Model(&self.model_dense, self.dyn_models[i]),
                },
            });
        let instances = statics.chain(limbs).chain(dynamics);
        let hidden = hidden_sprites(scene, frame, instances.clone());
        let visible = instances
            .enumerate()
            .filter_map(|(i, instance)| instance.visible(hidden.get(i).copied().unwrap_or(false)));
        let casters = if shadows {
            sprite_occluder(visible.clone())
        } else {
            None
        };
        params.sprite_occluder = casters.as_ref().map(|c| c as &dyn WorldOccluder);

        let mut target = Target {
            pixels: &mut self.framebuffer,
            depth: &mut self.zbuffer,
            settings: &settings,
            cam,
        };
        target.terrain(scene, &params, &mut self.scene_scratch);
        if frame.draw_sprites {
            target.sprites(visible, scene, &params, shared, shadows);
        }
        if let Some(profile) = aerial {
            #[allow(clippy::cast_precision_loss)]
            crate::aerial::composite(
                target.pixels,
                target.depth,
                camera,
                &settings,
                profile,
                frame.fog_color,
                frame.fog_max_scan_dist as f32,
            );
        }
    }
}
