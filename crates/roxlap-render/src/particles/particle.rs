//! One particle: its flight, its collisions and its looks.

use glam::{DVec3, IVec3, Vec3};
use roxlap_scene::{Grid, Scene};

#[cfg(doc)]
use super::ParticleSystem;
use super::emitter::{CollisionMode, ParticleEmitterDef};
use crate::{DynSpriteTransform, Rgb, SpriteInstanceId};

/// One live particle — a read-only view for hosts (HUD counters,
/// custom overlays); the system owns the mutation.
#[derive(Clone, Copy, Debug)]
pub struct Particle {
    /// World position.
    pub pos: [f32; 3],
    /// World velocity, units/second.
    pub vel: [f32; 3],
    /// Seconds lived so far.
    pub age: f32,
    /// Seconds this particle lives in total.
    pub lifetime: f32,
    /// Current uniform render scale (lerps `scale → scale_end` when
    /// the emitter sets an end scale).
    pub scale: f32,
    /// Current rotation about the world vertical, radians (PS.2).
    pub yaw: f32,
    /// Sampled spin rate, radians/second (PS.2).
    pub spin_rate: f32,
    /// Current alpha 0..=255, driven by the emitter's fade curves.
    pub alpha: u8,
    /// Current packed `0x00RRGGBB` tint (lerps `tint → tint_end` when
    /// the emitter sets an end tint).
    pub tint: Rgb,
    /// Owning emitter slot — resolves render params (model, material,
    /// lighting) at sync time.
    pub(super) emitter_slot: u32,
    /// The facade instance backing this particle: `None` until the
    /// first [`sync`](ParticleSystem::sync) spawns it.
    pub(super) instance: Option<SpriteInstanceId>,
    /// The alpha last written to the facade (which defaults a fresh
    /// instance to 255) — `sync` calls the per-instance alpha setter
    /// only when this differs, since alpha has no batch API.
    pub(super) last_alpha: u8,
    /// The tint last written to the facade (fresh-instance default:
    /// white) — same change-only discipline as `last_alpha`.
    pub(super) last_tint: Rgb,
    /// The tint this particle was born with — the `tint_end` lerp's
    /// start point. Usually the emitter's `tint`; `carve_debris` seeds
    /// it with the sampled voxel colour.
    pub(super) tint_start: Rgb,
}

impl Particle {
    /// World transform used by [`ParticleSystem::sync`]. Hosts presenting
    /// snapshots on another thread can copy this pose without an instance ID.
    #[must_use]
    pub fn transform(&self) -> DynSpriteTransform {
        particle_xf(self)
    }

    /// False on expiry or a lethal impact. The pool reclaims the particle immediately.
    pub(super) fn advance(
        &mut self,
        dt: f32,
        def: &ParticleEmitterDef,
        scene: Option<&Scene>,
    ) -> bool {
        self.age += dt;
        if self.age >= self.lifetime {
            return false;
        }

        // Semi-implicit Euler. A bounce keeps the pre-step position.
        let mut vel = Vec3::from_array(self.vel);
        // Drag can stop the particle in one long step, not turn it back.
        vel *= (1.0 - def.drag * dt).max(0.0);
        vel += Vec3::from_array(def.gravity) * dt;
        let pos = Vec3::from_array(self.pos);
        let next = pos + vel * dt;
        let contact = scene
            .filter(|_| def.collision != CollisionMode::None)
            .and_then(|scene| Some((scene, solid_ahead(scene, next, vel)?)));
        match (contact, def.collision) {
            (None, _) => self.pos = next.to_array(),
            (Some((scene, contact)), CollisionMode::Bounce { restitution }) => {
                vel = reflect(scene, contact, pos, next, vel) * restitution;
            }
            (Some(_), _) => return false,
        }
        self.vel = vel.to_array();
        self.animate(def, dt);
        true
    }

    fn animate(&mut self, def: &ParticleEmitterDef, dt: f32) {
        self.yaw += self.spin_rate * dt;
        let frac = self.age / self.lifetime;
        if let Some(end) = def.scale_end {
            self.scale = def.scale + (end - def.scale) * frac;
        }
        if let Some(end) = def.tint_end {
            self.tint = lerp_tint(self.tint_start, end, frac);
        }
        self.alpha = fade_alpha(self.age, self.lifetime, def.fade_in_frac, def.fade_out_frac);
    }
}

/// The solid voxel up to half a voxel ahead of `pos` along `vel`. `None`
/// without velocity: a resting particle never collides again.
fn solid_ahead(scene: &Scene, pos: Vec3, vel: Vec3) -> Option<(&Grid, IVec3)> {
    let (grid, voxel) = scene.resolve_voxel(pos.as_dvec3(), vel.as_dvec3())?;
    Some((scene.grid(grid)?, voxel))
}

/// `vel` after flying from `pos` to `next` and hitting `contact`. Flips the
/// grid axis of the face that was hit, or of several on an edge. Without an
/// open face, for example inside a wall, the whole velocity reverses.
fn reflect(scene: &Scene, contact: (&Grid, IVec3), pos: Vec3, next: Vec3, vel: Vec3) -> Vec3 {
    let (pos, step) = (pos.as_dvec3(), (next - pos).as_dvec3());
    // `contact` lies ahead of `next`. A long step can enter the wall earlier.
    let on_the_way = scene
        .raycast(pos, step, step.length() + 0.5)
        .and_then(|hit| Some((scene.grid(hit.grid)?, hit.voxel)));
    on_the_way
        .into_iter()
        .chain([contact])
        .find_map(|(grid, voxel)| {
            let from = grid.transform.world_to_local(pos);
            let mut local = grid.transform.world_dir_to_local(vel.as_dvec3());
            let back = -local.signum().as_ivec3();
            let near =
                voxel.as_dvec3() + DVec3::select(local.cmplt(DVec3::ZERO), DVec3::ONE, DVec3::ZERO);
            let still = local.cmpeq(DVec3::ZERO);
            // The ray is in the voxel once it has passed the last near face.
            let times = DVec3::select(still, DVec3::NEG_INFINITY, (near - from) / local);
            let mut hit = false;
            for (axis, unit) in IVec3::AXES.into_iter().enumerate() {
                let open = || !grid.voxel_solid(voxel.saturating_add(unit * back[axis]));
                if times[axis] == times.max_element() && open() {
                    local[axis] = -local[axis];
                    hit = true;
                }
            }
            hit.then(|| (grid.transform.rotation * local).as_vec3())
        })
        .unwrap_or(-vel)
}

/// Per-channel lerp of two [`Rgb`] tints.
fn lerp_tint(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let ch = |sh: u32| {
        let (ca, cb) = ((a.0 >> sh) & 0xff, (b.0 >> sh) & 0xff);
        let m = ca as f32 + (cb as f32 - ca as f32) * t;
        ((m as u32) & 0xff) << sh
    };
    Rgb(ch(16) | ch(8) | ch(0))
}

/// Alpha for `age` of `lifetime`: ramps 0 → 255 over the leading
/// `in_frac` (PS.2), 255 → 0 over the trailing `out_frac`, 255 in
/// between; overlapping windows take the darker of the two.
pub(super) fn fade_alpha(age: f32, lifetime: f32, in_frac: f32, out_frac: f32) -> u8 {
    let frac = age / lifetime;
    let mut a = 1.0_f32;
    if in_frac > 0.0 {
        a = a.min((frac / in_frac.min(1.0)).clamp(0.0, 1.0));
    }
    if out_frac > 0.0 {
        a = a.min(((1.0 - frac) / out_frac.min(1.0)).clamp(0.0, 1.0));
    }
    (a * 255.0) as u8
}

/// The pose a particle renders at: position + a basis rotated by
/// [`Particle::yaw`] about the world vertical and uniformly scaled by
/// [`Particle::scale`]. The scale clamps to ≥ 0.05 — a degenerate
/// basis makes the facade silently skip drawing, which is right for a
/// kill but wrong for a fade.
pub(super) fn particle_xf(p: &Particle) -> DynSpriteTransform {
    let k = p.scale.max(0.05);
    let (c, s) = (p.yaw.cos() * k, p.yaw.sin() * k);
    DynSpriteTransform {
        pos: p.pos,
        right: [c, s, 0.0],
        up: [-s, c, 0.0],
        forward: [0.0, 0.0, k],
    }
}
