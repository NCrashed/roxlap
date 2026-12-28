//! Slice the dense advancing cloud into three camera-facing layers.
//! Reuse the same optical profile as the KV6 plume. Each layer has its
//! own depth so a building can stand partly inside the cloud.
use super::{FIRE, Puff, RADIUS, ramp, sample};
use glam::DVec3;
use roxlap_core::Camera;
use roxlap_render::{ImageFacing, ImageId, ImageSprite, OverlayColor, SceneRenderer};

const STEP: f64 = 10. / 3.;

pub(super) fn section(layer: i32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(20 * 20 * 4);
    for y in 0..20 {
        for x in 0..20 {
            let mut light = 0.;
            let mut hits = 0;
            for k in 0..8 {
                let z = (f64::from(layer) + (f64::from(k) - 3.5) / 8.) * STEP;
                let p = DVec3::new(f64::from(x) * 0.5 - 4.75, f64::from(y) * 0.5 - 4.75, z);
                if let Some(value) = sample(p) {
                    light += f64::from(value);
                    hits += 1;
                }
            }
            let tone = (light * 1.17 / f64::from(hits.max(1))).min(255.) as u8;
            rgba.extend([tone, tone, tone, (hits * 255 / 8) as u8]);
        }
    }
    rgba
}

pub(super) struct Bank {
    textures: Vec<ImageId>,
    pub puffs: Vec<Puff>,
}

impl Bank {
    pub fn new(r: &mut SceneRenderer) -> Option<Self> {
        let mut textures = Vec::new();
        for layer in -1..=1 {
            let Some(id) = r.upload_image(&section(layer), 20, 20) else {
                for id in textures {
                    r.drop_image(id);
                }
                return None;
            };
            textures.push(id);
        }
        Some(Self {
            textures,
            puffs: Vec::new(),
        })
    }

    pub fn draw(&self, r: &mut SceneRenderer, cam: &Camera) {
        let mut sprites = Vec::with_capacity(self.puffs.len() * 3);
        for puff in &self.puffs {
            for (i, &id) in self.textures.iter().enumerate() {
                if let Some(pair) = layer(cam, puff, i, id) {
                    sprites.push(pair);
                }
            }
        }
        sprites.sort_by(|a, b| b.0.total_cmp(&a.0));
        let images: Vec<_> = sprites.into_iter().map(|(_, image)| image).collect();
        r.draw_scene_images(cam, &images);
    }

    pub fn clear(self, r: &mut SceneRenderer) {
        for id in self.textures {
            r.drop_image(id);
        }
    }
}

fn layer(cam: &Camera, p: &Puff, i: usize, image: ImageId) -> Option<(f64, ImageSprite)> {
    let forward = DVec3::from_array(cam.forward);
    let scale = p.radius / RADIUS;
    let centre = p.at + forward * ((i as f64 - 1.) * STEP * scale);
    let depth = forward.dot(centre - DVec3::from_array(cam.pos));
    // Fade as the viewer passes a slice. Don't project a plane at z=0.
    let opacity = ramp((depth - 0.2) / (scale * STEP * 0.65));
    if opacity == 0. {
        return None;
    }
    let extinction = if p.material == FIRE { 56. } else { 32. };
    let alpha = (1. - (1. - p.alpha * extinction / 255.).powf(STEP)) * opacity;
    let (sin, cos) = (p.angle * 0.56).sin_cos();
    let right = DVec3::from_array(cam.right);
    let down = DVec3::from_array(cam.down);
    let u = right * cos + down * sin;
    let v = down * cos - right * sin;
    let origin = centre - (u + v) * (5. * scale);
    Some((
        depth,
        ImageSprite {
            image,
            origin: origin.as_vec3().to_array(),
            facing: ImageFacing::World {
                u: u.as_vec3().to_array(),
                v: v.as_vec3().to_array(),
            },
            size: [(10. * scale) as f32; 2],
            tint: OverlayColor(p.color | (((255. * alpha) as u32) << 24)),
            alpha_cutoff: 0.,
            depth_test: true,
            double_sided: true,
        },
    ))
}
