//! Primary terrain rays. A pass shares immutable grid and lighting data
//! across the viewport. Each worker keeps its own chunk and face caches.

use glam::{IVec3, Vec3};
use roxlap_formats::material::{Material, material_for_color};

use super::cutout::Keyhole;
use super::fow::fow_verdict_at;
use super::sampler::{Cursor, Sampler};
use super::shade::{apply_fog, casts_shadows, shade_lit_cpu, side_shade_sub};
use super::shadow::SamplerShadow;
use super::sky::sample_sky;
#[cfg(test)]
use super::tests::prof;
use super::{
    DdaEnv, FowStyler, FowVerdict, Hit, ShadowTester, WorldShadow, emissive_shade, fow_style,
    intersect_aabb, pixel_ray, shade,
};
use crate::Camera;
use crate::camera_math::{self, CameraState};
use crate::color::{f32_to_rgb, full_bright};
use crate::face_cache::FaceCache;
use crate::grid_walk::{BoxSkip, GridWalk};
use crate::layers::Layers;
use crate::opticast::OpticastSettings;

pub(super) struct TerrainPass<'a> {
    camera: CameraState,
    settings: &'a OpticastSettings,
    env: &'a DdaEnv<'a>,
    sampler: Sampler<'a>,
    // Intersect in voxel units, then walk in mip cells.
    lo: [f32; 3],
    hi: [f32; 3],
    lo_c: [i32; 3],
    hi_c: [i32; 3],
    cell_size: f32,
    max_steps: i32,
    max_dist: f32,
    keyhole: Option<Keyhole>,
    // See `FowStyler::accepts_air`.
    fog_first: bool,
    shadows: Shadows<'a>,
}

enum Shadows<'a> {
    Off,
    Local,
    World(WorldShadow<'a>),
}

impl<'a> TerrainPass<'a> {
    pub(super) fn new(
        camera: &Camera,
        settings: &'a OpticastSettings,
        env: &'a DdaEnv<'a>,
        sampler: Sampler<'a>,
    ) -> Self {
        let camera = camera_math::derive(
            camera,
            settings.xres,
            settings.yres,
            settings.hx,
            settings.hy,
            settings.hz,
        );
        let mip = sampler.mip;
        let (lo, hi) = sampler.grid.voxel_bounds();
        let (lo, hi) = (IVec3::from(lo), IVec3::from(hi));
        let (lo_c, hi_c) = (lo >> mip, hi >> mip);
        let shadows = match (casts_shadows(&env.lights), env.world_shadow) {
            (false, _) => Shadows::Off,
            (true, Some(ctx)) => Shadows::World(WorldShadow { ctx }),
            (true, None) => Shadows::Local,
        };
        Self {
            camera,
            settings,
            env,
            sampler,
            lo: lo.as_vec3().to_array(),
            hi: hi.as_vec3().to_array(),
            lo_c: lo_c.to_array(),
            hi_c: hi_c.to_array(),
            cell_size: (1i32 << mip) as f32,
            // At most (width - 1) + (height - 1) + (depth - 1) internal
            // crossings, plus the first cell and one exit check. This also
            // bounds a degenerate ray that cannot advance.
            max_steps: (hi_c - lo_c).element_sum(),
            max_dist: settings.max_scan_dist.max(1) as f32,
            keyhole: env.cutout.map(|c| Keyhole::new(c, camera.pos, mip)),
            fog_first: env.fow.is_some_and(FowStyler::accepts_air),
            shadows,
        }
    }

    pub(super) fn worker(&self) -> Worker<'_> {
        Worker {
            pass: self,
            cursor: Cursor::new(&self.sampler),
            // Without shadow rays a face is about as cheap to light as to look up.
            faces: FaceCache::new(!matches!(self.shadows, Shadows::Off)),
        }
    }

    fn material(&self, color: u32) -> (Material, u8) {
        match self.env.materials {
            Some(table) if !self.env.terrain_materials.is_empty() => {
                let id = material_for_color(self.env.terrain_materials, color);
                (table.get(id), id)
            }
            _ => (Material::OPAQUE, 0),
        }
    }

    // Only a cache miss needs a shadow tester. Local shadow rays get a
    // copy of the cursor so they cannot move the primary ray to another chunk.
    fn light_face(&self, cursor: &Cursor<'_>, walk: &GridWalk, color: u32, sub: u32) -> u32 {
        let local;
        let tester: Option<&dyn ShadowTester> = match &self.shadows {
            Shadows::Off => None,
            Shadows::World(world) => Some(world),
            Shadows::Local => {
                local = SamplerShadow {
                    cursor: *cursor,
                    cell_size: self.cell_size,
                    lo_c: self.lo_c,
                    hi_c: self.hi_c,
                    fow: self.env.fow,
                };
                Some(&local)
            }
        };
        shade_lit_cpu(
            color,
            sub,
            walk.last_axis,
            walk.step,
            walk.cell,
            self.cell_size,
            &self.env.lights,
            tester,
        )
    }
}

pub(super) struct Worker<'a> {
    pass: &'a TerrainPass<'a>,
    cursor: Cursor<'a>,
    // Measured: 256 slots are up to 4% slower, more than 1024 gain at most 2%.
    faces: FaceCache<1024>,
}

impl Worker<'_> {
    #[inline]
    pub(super) fn pixel(&mut self, px: u32, py: u32) -> Option<Hit> {
        let p = self.pass;
        let (origin, dir) = pixel_ray(&p.camera, p.settings, px, py);
        intersect_aabb(origin, dir, p.lo, p.hi)
            .and_then(|interval| self.walk(dir, interval))
            .or_else(|| {
                p.env.sky.map(|sky| Hit {
                    color: sample_sky(sky, dir),
                    dist: f32::INFINITY,
                })
            })
    }

    /// Keep a single cell-level DDA across brick and chunk boundaries.
    /// A separate coarse walk can miss a thin wall at a shared corner.
    /// Only jump across known empty boxes, landing on the exact boundary
    /// cell so the next occupied box is always visited densely.
    fn walk(&mut self, dir: [f32; 3], interval: (f32, f32)) -> Option<Hit> {
        let p = self.pass;
        let origin = p.camera.pos;
        let mut walk = GridWalk::enter_box(p.lo_c, p.hi_c, origin, dir, p.cell_size, interval);
        let skip = BoxSkip::new(origin, dir, p.cell_size);
        let fwd_dot = Vec3::from(dir).dot(p.camera.forward.into());
        let dir_len = Vec3::from(dir).length();
        let mut layers = Layers::new();

        for _ in 0..p.max_steps {
            let depth = walk.t * fwd_dot;
            if !walk.inside(p.lo_c, p.hi_c) || depth > p.max_dist {
                return finalize_exit(&layers, p.env, dir, p.max_dist);
            }
            let fog = p.env.fog_max_dist;
            if fog > 0.0 && depth >= fog {
                return Some(background(&layers, full_bright(p.env.fog_color), fog));
            }
            if let Some(shift) = self.cursor.empty_box(walk.cell) {
                #[cfg(test)]
                prof::BRICKS.set(prof::BRICKS.get() + 1);
                if !skip.leave(&mut walk, shift) {
                    return finalize_exit(&layers, p.env, dir, p.max_dist);
                }
                layers.in_solid = false;
                continue;
            }

            #[cfg(test)]
            prof::CELLS.set(prof::CELLS.get() + 1);
            if let Some(hit) = self.visit(&walk, depth.max(0.0), dir_len, &mut layers) {
                return Some(hit);
            }
            walk.advance();
        }
        None
    }

    /// An opaque cell supplies the background. Translucent cells accumulate
    /// until the ray is saturated or reaches a background farther along.
    #[inline]
    fn visit(
        &mut self,
        walk: &GridWalk,
        depth: f32,
        dir_len: f32,
        layers: &mut Layers,
    ) -> Option<Hit> {
        let Some((lit, material, id)) = self.surface(walk, depth) else {
            layers.in_solid = false;
            return None;
        };
        if material.is_opaque() {
            return Some(background(layers, lit, depth));
        }
        let alpha = f32::from(material.alpha) / 255.0;
        // Only volumetric materials need the path length in mip cells.
        let path = || (walk.t_leave() - walk.t).max(0.0) * dir_len / self.pass.cell_size;
        let opacity = layers.opacity(material, id, alpha, path);
        layers.in_solid = true;
        layers.add(material, id, opacity?, lit).then(|| Hit {
            color: f32_to_rgb(layers.rgb),
            dist: depth,
        })
    }

    #[inline]
    fn surface(&mut self, walk: &GridWalk, depth: f32) -> Option<(u32, Material, u8)> {
        let p = self.pass;
        let verdict = || match p.env.fow {
            Some(styler) => fog_verdict(styler, walk.cell, p.sampler.mip),
            None => Some((true, 1.0, 0.0)),
        };
        let early = if p.fog_first { Some(verdict()?) } else { None };
        let color = self.cursor.hit(walk.cell)?;
        // The keyhole only hides primary hits.
        if p.keyhole
            .as_ref()
            .is_some_and(|k| k.hides(walk.cell, p.cell_size))
        {
            return None;
        }
        let (dynamic, dim, desaturate) = early.or_else(verdict)?;
        let (material, id) = p.material(color);
        let shaded = self.shade(walk, color, material.emissive, dynamic);
        let styled = fow_style(shaded, dim, desaturate);
        Some((apply_fog(styled, depth, p.env), material, id))
    }

    /// Emission survives in memory. Remembered surfaces keep their baked
    /// light and never pick up live lights or a projected sun shadow.
    #[inline]
    fn shade(&mut self, walk: &GridWalk, color: u32, emissive: u8, dynamic: bool) -> u32 {
        if emissive > 0 {
            return emissive_shade(color, emissive);
        }
        let p = self.pass;
        let sub = side_shade_sub(p.env, walk.last_axis, walk.step);
        if !dynamic {
            return shade(color, sub);
        }
        let lit = if p.env.lights.enabled {
            self.faces.get(walk.cell, walk.normal(), || {
                p.light_face(&self.cursor, walk, color, sub)
            })
        } else {
            shade(color, sub)
        };
        if let Some((sun, basis)) = &p.env.projected_sun {
            let center = (IVec3::from(walk.cell).as_vec3() + 0.5) * p.cell_size;
            sun.shade(lit, basis.transform_point3(center))
        } else {
            lit
        }
    }
}

#[inline]
fn background(layers: &Layers, color: u32, dist: f32) -> Hit {
    let color = if layers.touched {
        layers.over(color)
    } else {
        color
    };
    Hit { color, dist }
}

/// Finalize a translucent terrain ray that exited the grid (sky). Returns
/// `None` when nothing was accumulated (the opaque first-hit path — the
/// caller's sky handling stands, bit-identical), else the accumulated
/// layers composited over the sky at `dist`.
#[inline]
fn finalize_exit(layers: &Layers, env: &DdaEnv<'_>, dir: [f32; 3], dist: f32) -> Option<Hit> {
    if !layers.touched {
        return None;
    }
    let bg = match env.sky {
        Some(s) => sample_sky(s, dir),
        None => full_bright(env.fog_color),
    };
    Some(Hit {
        color: layers.over(bg),
        dist,
    })
}

/// `(dynamic, dim, desaturate)` of a cell the fog of war shows. Not inlined,
/// so the loop stays small for grids without fog.
#[inline(never)]
fn fog_verdict(styler: &dyn FowStyler, cell: [i32; 3], mip: u32) -> Option<(bool, f32, f32)> {
    match fow_verdict_at(styler, cell, mip) {
        FowVerdict::Hide => None,
        FowVerdict::Show {
            dynamic,
            dim,
            desaturate,
        } => Some((dynamic, dim, desaturate)),
    }
}
