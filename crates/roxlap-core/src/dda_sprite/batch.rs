//! Order the surfaces of different models on each ray. Only layered models
//! need scratch space, and each worker reuses one row of it.

use glam::Vec4;
use rayon::prelude::*;
use roxlap_formats::material::BlendMode;
use roxlap_formats::sprite::{SPRITE_FLAG_NO_Z, Sprite};
use std::sync::Arc;

use super::{SpriteDense, SpriteFaces, SpriteShade, Surface, draw_sprite_dense_shaded, project};
use crate::camera_math::CameraState;
use crate::color::rgb_to_f32;
use crate::layers::Layers;
use crate::opticast::OpticastSettings;

type Instance<'a> = (&'a Sprite, Arc<SpriteDense>, SpriteShade<'a>);

/// Draw all visible sprites and clip frames together over terrain. The buffers
/// are tightly packed at the resolution in `settings`. Each triple supplies the
/// pose, the decoded model or clip frame, and the instance's shading settings.
///
/// Only opaque hits change depth. Transparent runs from different models can
/// interleave. A sprite with [`SPRITE_FLAG_NO_Z`] explicitly breaks depth order
/// and is drawn immediately after resolving the preceding group.
pub fn draw_sprite_batch<'a>(
    fb: &mut [u32],
    zb: &mut [f32],
    cam: &CameraState,
    settings: &OpticastSettings,
    sprites: impl IntoIterator<Item = (&'a Sprite, Arc<SpriteDense>, SpriteShade<'a>)>,
) {
    let mut pending = Vec::new();
    for (s, dense, shade) in sprites {
        if s.flags & SPRITE_FLAG_NO_Z != 0 {
            composite(fb, zb, cam, settings, &pending);
            pending.clear();
        } else if matches!(Surface::new(&dense, Some(&shade)), Surface::Layered(_)) {
            pending.push((s, dense, shade));
            continue;
        }
        let _ = draw_sprite_dense_shaded(
            fb,
            zb,
            settings.xres as usize,
            settings.xres,
            settings.yres,
            cam,
            settings,
            &dense,
            s.p,
            s.s,
            s.h,
            s.f,
            s.flags,
            Some(shade),
        );
    }
    composite(fb, zb, cam, settings, &pending);
}

fn composite(
    fb: &mut [u32],
    zb: &mut [f32],
    cam: &CameraState,
    settings: &OpticastSettings,
    pending: &[Instance<'_>],
) {
    let width = settings.xres as usize;
    let draws: Vec<_> = pending
        .iter()
        .filter_map(|(s, d, shade)| {
            let p = project(
                cam,
                settings,
                settings.xres,
                settings.yres,
                d,
                s.p,
                s.s,
                s.h,
                s.f,
                s.flags,
                Some(shade),
            )?;
            let packets = p.packets();
            Some((p, packets))
        })
        .collect();
    if draws.is_empty() {
        return;
    }
    let top = draws.iter().map(|(p, _)| p.ys.start).min().unwrap() as usize;
    let bottom = draws.iter().map(|(p, _)| p.ys.end).max().unwrap() as usize;
    fb.par_chunks_mut(width)
        .zip(zb.par_chunks_mut(width))
        .enumerate()
        .take(bottom)
        .skip(top)
        .with_min_len(8)
        .for_each_init(
            || Row::new(width),
            |row, (y, (colors, depths))| {
                for (p, packets) in &draws {
                    if p.ys.contains(&(y as u32)) {
                        p.draw.draw_row(
                            &mut SpriteFaces::new(p.cache),
                            packets.as_ref(),
                            p.xs.clone(),
                            y as u32,
                            colors,
                            depths,
                            Some(row),
                        );
                    }
                }
                row.resolve(colors, depths);
            },
        );
}

pub(super) struct Row {
    pub(super) rays: Vec<Ray>,
}

impl Row {
    fn new(width: usize) -> Self {
        Self {
            rays: (0..width).map(|_| Ray::default()).collect(),
        }
    }

    fn resolve(&mut self, colors: &mut [u32], depths: &[f32]) {
        for ((ray, color), &behind) in self.rays.iter_mut().zip(colors).zip(depths) {
            if !ray.0.is_empty() {
                ray.resolve(color, behind);
                ray.0.clear();
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Ray(Vec<Event>);

struct Event {
    depth: f32,
    color: u32,
    mode: BlendMode,
    weight: f32,
}

impl Ray {
    pub(super) fn record(
        &mut self,
        depth: f32,
        end: f32,
        color: u32,
        mode: BlendMode,
        alpha: f32,
        voxels_per_depth: f32,
    ) {
        if alpha == 0. {
            return;
        }
        let event = |depth, weight| Event {
            depth,
            color,
            mode,
            weight,
        };
        if mode == BlendMode::Volumetric {
            if end > depth {
                // Add/remove the extinction of this medium at its boundaries.
                let density = -(1. - alpha).max(1e-30).log2() * voxels_per_depth;
                self.0.push(event(depth, density));
                self.0.push(event(end, -density));
            }
        } else {
            self.0.push(event(depth, alpha));
        }
    }

    fn resolve(&mut self, color: &mut u32, behind: f32) {
        self.0.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));
        let mut layers = Layers::new();
        let mut medium = Medium::default();
        for group in self.0.chunk_by(|a, b| a.depth == b.depth) {
            let at = group[0].depth;
            if at >= behind {
                break;
            }
            medium.advance(&mut layers, at);
            let mut plane = Plane::default();
            for e in group {
                match e.mode {
                    BlendMode::Volumetric => medium.change(e),
                    BlendMode::Additive => {
                        layers.rgb += layers.trans * e.weight * rgb_to_f32(e.color);
                    }
                    BlendMode::AlphaBlend => plane.add(e),
                    BlendMode::Opaque => unreachable!("opaque voxels write depth directly"),
                }
            }
            plane.apply(&mut layers);
        }
        medium.advance(&mut layers, behind);
        *color = layers.over(*color);
    }
}

// Coincident skins share their combined opacity by weight, just like the GPU.
#[derive(Default)]
struct Plane {
    sum: Vec4,
    opacity: f32,
}
impl Plane {
    fn add(&mut self, e: &Event) {
        self.sum += rgb_to_f32(e.color).extend(1.) * e.weight;
        self.opacity += (1. - self.opacity) * e.weight;
    }

    fn apply(&self, layers: &mut Layers) {
        if self.sum.w > 0. {
            layers.rgb += layers.trans * self.opacity / self.sum.w * self.sum.truncate();
            layers.trans *= 1. - self.opacity;
        }
    }
}

// Integrate only to the next event, which may be inside the voxel. Clearing
// the sum at the final exit avoids residual fog all the way to the sky.
#[derive(Default)]
struct Medium {
    at: f32,
    sum: Vec4,
    active: usize,
}
impl Medium {
    fn change(&mut self, e: &Event) {
        if e.weight > 0. {
            self.active += 1;
        } else {
            self.active -= 1;
        }
        self.sum += rgb_to_f32(e.color).extend(1.) * e.weight;
        if self.active == 0 {
            self.sum = Vec4::ZERO;
        }
    }

    fn advance(&mut self, layers: &mut Layers, at: f32) {
        if self.sum.w > 0. {
            let through = (-self.sum.w * (at - self.at)).exp2();
            layers.rgb += layers.trans * (1. - through) / self.sum.w * self.sum.truncate();
            layers.trans *= through;
        }
        self.at = at;
    }
}
