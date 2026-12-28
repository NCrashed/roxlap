//! Debris: particles thrown out by removed voxels.

use std::ops::Range;

use glam::{DVec3, IVec3, Vec3};
use roxlap_formats::VoxColor;
use roxlap_scene::{GridId, Scene};

use super::random::sample_velocity;
use super::{ParticleEmitterDef, ParticleSystem, SpawnMode};
use crate::Rgb;

/// Debris cap per [`ParticleSystem::carve_debris`] call: bigger carves
/// stride-sample an even spatial subset down to this many particles,
/// so one large explosion can't monopolise the pool budget.
pub const CARVE_DEBRIS_CAP: usize = 96;

/// One debris fragment to spawn.
struct DebrisSite {
    pos: [f32; 3],
    /// Direction away from the burst centre, any length; (near) zero
    /// means "at the centre".
    offset: [f32; 3],
    tint: Rgb,
}

impl ParticleSystem {
    /// Carve a sphere out of a grid and burst its **actual voxel
    /// colours** as debris (PS.5) — the "shoot the wall, the wall's
    /// colours fly off" effect: sample the solid voxels inside the
    /// ball, `set_sphere(…, None)` them away, then spawn one
    /// def-driven debris particle per sampled voxel, positioned at its
    /// voxel's world centre (transform-correct for rotated grids),
    /// tinted with its colour, and kicked radially away from the carve
    /// centre at a speed from `outward` (on top of the def's normal
    /// velocity terms).
    ///
    /// `def` supplies the model, physics, lifetime and curves;
    /// its `pos`/`shape`/`spawn`/`tint` are ignored (position and tint
    /// are per-voxel; nothing else auto-spawns — the transient emitter
    /// retires immediately and drains with its last particle).
    /// `tint_end` still applies, lerping *from the voxel colour*.
    ///
    /// Big carves are stride-sampled down to the system's debris cap
    /// ([`CARVE_DEBRIS_CAP`] by default —
    /// [`set_carve_debris_cap`](Self::set_carve_debris_cap) tunes it)
    /// debris (an even spatial subset, not the first N); the pool
    /// budget then applies on top, counting overflow in
    /// [`dropped_spawns`](Self::dropped_spawns). Returns how many
    /// debris actually spawned. A stale `grid` or an all-air ball
    /// carves/spawns nothing.
    pub fn carve_debris(
        &mut self,
        scene: &mut Scene,
        grid: GridId,
        centre: IVec3,
        radius: u32,
        outward: Range<f32>,
        def: &ParticleEmitterDef,
    ) -> u32 {
        let Some(g) = scene.grid_mut(grid) else {
            return 0;
        };
        // 1. Sample the solid voxels' colours before they vanish.
        let r = radius as i32;
        let mut samples: Vec<(IVec3, VoxColor)> = Vec::new();
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    if x * x + y * y + z * z > r * r {
                        continue;
                    }
                    let v = centre + IVec3::new(x, y, z);
                    if let Some(col) = g.voxel_color(v) {
                        samples.push((v, col));
                    }
                }
            }
        }
        let transform = g.transform;
        // 2. Carve (even when the cap will drop some debris — the
        //    crater is the ground truth, debris is garnish).
        g.set_sphere(centre, radius, None);

        // 3. Burst the sampled colours (DT.3 factored this half out so
        //    a landed island can shatter without a carve). Stride
        //    BEFORE the world conversion so a big carve never converts
        //    samples the cap would drop anyway.
        //
        //    The kick direction comes from the voxel offset, not from
        //    the world positions: far from the origin, neighbouring
        //    voxels of a small-voxel grid round to the same `f32`. It
        //    stays in voxel units so a small scale can't shrink it
        //    under the "at the centre" threshold.
        let to_world = |v: IVec3| -> [f32; 3] {
            let local = (v.as_dvec3() + DVec3::splat(0.5)) * transform.voxel_world_size;
            let w = transform.origin + transform.rotation * local;
            w.as_vec3().to_array()
        };
        let stride = samples.len().div_ceil(self.carve_debris_cap).max(1);
        let sites = samples.iter().step_by(stride).map(|&(v, col)| DebrisSite {
            pos: to_world(v),
            offset: (transform.rotation * (v - centre).as_dvec3())
                .as_vec3()
                .to_array(),
            tint: col.rgb_part(),
        });
        self.spawn_debris(sites, outward, def)
    }

    /// Burst a set of **world-space voxel sites** as debris — the
    /// spawn half of [`carve_debris`](Self::carve_debris), factored
    /// out (DT.3) so a landed island's voxels can shatter without a
    /// carve: one def-driven particle per site, positioned there,
    /// tinted with the site's colour, kicked radially away from
    /// `from` at a speed from `outward` (a site at `from` itself
    /// scatters in a random direction).
    ///
    /// Same contract as `carve_debris` (except that the latter takes
    /// its kick directions from the voxel offsets): `def`'s `pos`/`shape`/`spawn`/`tint` are
    /// ignored, `tint_end` lerps from the site colour, big sets are
    /// stride-sampled to the debris cap, the pool budget counts
    /// overflow in [`dropped_spawns`](Self::dropped_spawns). Returns
    /// how many debris actually spawned.
    pub fn voxel_debris(
        &mut self,
        sites: &[([f32; 3], Rgb)],
        from: [f32; 3],
        outward: Range<f32>,
        def: &ParticleEmitterDef,
    ) -> u32 {
        let stride = sites.len().div_ceil(self.carve_debris_cap).max(1);
        let sites = sites.iter().step_by(stride).map(|&(pos, tint)| DebrisSite {
            pos,
            offset: (Vec3::from_array(pos) - Vec3::from_array(from)).to_array(),
            tint,
        });
        self.spawn_debris(sites, outward, def)
    }

    /// Spawn one debris particle per (already cap-strided) site.
    fn spawn_debris(
        &mut self,
        sites: impl ExactSizeIterator<Item = DebrisSite>,
        outward: Range<f32>,
        def: &ParticleEmitterDef,
    ) -> u32 {
        let count = self.spawn_count(sites.len());
        if count == 0 {
            return 0;
        }
        let id = self.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Manual,
            ..def.clone()
        });
        let state = self.emitters[id.slot as usize]
            .as_mut()
            .expect("new emitter");
        for site in sites.take(count) {
            // Radial kick away from the burst origin; a site at the
            // origin itself scatters randomly.
            let d = Vec3::from_array(site.offset);
            let len = d.length();
            let dir = if len > 1e-4 {
                d / len
            } else {
                self.rng.unit_vec()
            };
            let vel = Vec3::from_array(sample_velocity(&mut self.rng, &def.velocity));
            let speed = self.rng.range_f32(&outward);
            let vel = (vel + dir * speed).to_array();
            self.particles
                .push(state.particle(&mut self.rng, site.pos, vel, site.tint));
        }
        self.remove_emitter(id);
        count as u32
    }
}
