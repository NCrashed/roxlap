//! Stage PS — particle system over sprite instancing.
//!
//! A [`ParticleSystem`] is a **host-owned** layer over the facade's
//! dynamic sprite instances (see `docs/porting/PORTING-PARTICLES.md`):
//! every live particle is one posed kv6 instance, so particles inherit
//! both backends, per-instance tint/alpha/material, TV
//! volumetric/additive looks and [`BillboardLighting`] for free. This
//! module is deliberately **not** part of [`SceneRenderer`]'s method
//! surface — the system *drives* the facade through its public API.
//!
//! Two halves: the renderer-free simulation
//! ([`ParticleSystem::update`] — emitters, deterministic integration,
//! over-life curves, budget; PS.0/PS.2) and the facade binding
//! ([`ParticleSystem::sync`] / [`tick`](ParticleSystem::tick) —
//! spawn/despawn/batch-move; PS.1). Hosts doing their own rendering
//! can use `update` alone and consume
//! [`ParticleSystem::drain_dead_instances`] directly.
//!
//! Axes reminder: **+z is DOWN** (voxlap convention) — gravity is
//! positive z, smoke rises with negative z velocity.
//!
//! [`SceneRenderer`]: crate::SceneRenderer

use glam::Vec3;
use roxlap_scene::Scene;

#[cfg(doc)]
use crate::{BillboardLighting, SceneRenderer};
use crate::{DynSpriteTransform, Rgb, SpriteInstanceId};

mod carve;
mod emitter;
mod particle;
mod random;
mod sync;
#[cfg(test)]
mod tests;

pub use carve::CARVE_DEBRIS_CAP;
pub use emitter::{
    CollisionMode, ConeDef, EmitterId, EmitterShape, ParticleEmitterDef, SpawnMode, VelocityDef,
};
pub use particle::Particle;
use particle::fade_alpha;
use random::{Pcg32, sample_velocity};

/// Default [`ParticleSystem`] particle budget.
pub const DEFAULT_MAX_PARTICLES: usize = 4096;

/// A self-contained particle simulation: emitters, a shared particle
/// pool with a budget, and a deterministic seeded RNG. Host-owned;
/// per frame call [`update`](Self::update) (pure simulation, no
/// renderer) then — from PS.1 — `sync(&mut SceneRenderer)` to mirror
/// the pool into dynamic sprite instances.
///
/// Budget semantics: when the pool is full, **spawns are dropped**
/// (never evict a live particle — a visible pop);
/// [`dropped_spawns`](Self::dropped_spawns) makes the cap observable
/// instead of silent.
pub struct ParticleSystem {
    rng: Pcg32,
    /// A particle holds its slot until death, even after the emitter retires.
    emitters: Vec<Option<EmitterState>>,
    free_emitters: Vec<EmitterId>,
    rates: Vec<RateEmitter>,
    particles: Vec<Particle>,
    /// Instances whose particles died since the last drain —
    /// [`sync`](Self::sync) removes these from the facade.
    dead_instances: Vec<SpriteInstanceId>,
    max_particles: usize,
    /// Per-[`carve_debris`](Self::carve_debris) debris cap (default
    /// [`CARVE_DEBRIS_CAP`]).
    carve_debris_cap: usize,
    dropped_spawns: u64,
    stale_model_kills: u64,
    /// Persistent scratch for the per-frame transform batch (PF
    /// lesson: no per-frame allocs in the hot loop).
    xf_scratch: Vec<(SpriteInstanceId, DynSpriteTransform)>,
}

impl ParticleSystem {
    /// A system with the given RNG seed and the default budget
    /// ([`DEFAULT_MAX_PARTICLES`]). Same seed + same call sequence ⇒
    /// bit-identical simulation.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Pcg32::new(seed),
            emitters: Vec::new(),
            free_emitters: Vec::new(),
            rates: Vec::new(),
            particles: Vec::new(),
            dead_instances: Vec::new(),
            max_particles: DEFAULT_MAX_PARTICLES,
            carve_debris_cap: CARVE_DEBRIS_CAP,
            dropped_spawns: 0,
            stale_model_kills: 0,
            xf_scratch: Vec::new(),
        }
    }

    /// Set the particle budget. Lowering it below the current live
    /// count kills nothing — it only gates future spawns.
    pub fn set_max_particles(&mut self, max: usize) {
        self.max_particles = max;
    }

    /// Tune how many debris particles one
    /// [`carve_debris`](Self::carve_debris) call may spawn (default
    /// [`CARVE_DEBRIS_CAP`]) — the per-explosion load knob. Bigger
    /// carves stride-sample an even spatial subset down to this;
    /// clamped to ≥ 1.
    pub fn set_carve_debris_cap(&mut self, cap: usize) {
        self.carve_debris_cap = cap.max(1);
    }

    /// Register an emitter. [`SpawnMode::Burst`] fires immediately.
    pub fn add_emitter(&mut self, def: ParticleEmitterDef) -> EmitterId {
        let id = self.free_emitters.pop().unwrap_or_else(|| {
            let slot = self.emitters.len() as u32;
            self.emitters.push(None);
            EmitterId {
                slot,
                generation: 0,
            }
        });
        let slot = id.slot as usize;
        let spawn = def.spawn;
        self.emitters[slot] = Some(EmitterState {
            id,
            def,
            live: 0,
            retired: false,
        });
        match spawn {
            SpawnMode::Manual => {}
            SpawnMode::Burst(n) => {
                self.spawn_from(slot, n);
            }
            SpawnMode::Rate(rate) => self.rates.push(RateEmitter {
                slot,
                rate: f64::from(rate),
                remainder: 0.0,
            }),
        }
        id
    }

    fn active_emitter(&mut self, id: EmitterId) -> Option<&mut EmitterState> {
        self.emitters
            .get_mut(id.slot as usize)?
            .as_mut()
            .filter(|state| !state.retired && state.id == id)
    }

    fn release_emitter(&mut self, id: EmitterId) {
        self.emitters[id.slot as usize] = None;
        // An exhausted generation must never make an old handle valid again.
        if let Some(generation) = id.generation.checked_add(1) {
            self.free_emitters.push(EmitterId { generation, ..id });
        }
    }

    /// Retire an emitter: it stops spawning immediately and its handle
    /// goes stale, but particles already in flight live out their
    /// lifetimes (the state drains away with the last one). Returns
    /// `false` on a stale handle.
    pub fn remove_emitter(&mut self, id: EmitterId) -> bool {
        let Some(state) = self.active_emitter(id) else {
            return false;
        };
        let continuous = matches!(state.def.spawn, SpawnMode::Rate(_));
        if state.live == 0 {
            self.release_emitter(id);
        } else {
            state.retired = true;
        }
        if continuous {
            self.rates.retain(|rate| rate.slot != id.slot as usize);
        }
        true
    }

    /// Move an emitter (attach effects to moving things). Returns
    /// `false` on a stale handle.
    pub fn set_emitter_pos(&mut self, id: EmitterId, pos: [f32; 3]) -> bool {
        let Some(state) = self.active_emitter(id) else {
            return false;
        };
        state.def.pos = pos;
        true
    }

    /// Spawn `n` particles from `id` right now (any [`SpawnMode`]).
    /// Returns how many actually spawned (budget may drop the rest);
    /// `0` on a stale handle.
    pub fn burst(&mut self, id: EmitterId, n: u32) -> u32 {
        if self.active_emitter(id).is_none() {
            return 0;
        }
        self.spawn_from(id.slot as usize, n)
    }

    /// Advance the simulation by `dt` seconds: integrate + age + fade
    /// every particle, retire the dead (their facade instances queue
    /// in [`drain_dead_instances`](Self::drain_dead_instances)), then
    /// run [`SpawnMode::Rate`] emitters. Pure simulation — no facade
    /// calls, unit-testable without a window or GPU. Never collides;
    /// for [`CollisionMode`] emitters use
    /// [`update_with_scene`](Self::update_with_scene).
    pub fn update(&mut self, dt: f64) {
        self.step(dt, None);
    }

    /// [`update`](Self::update) + voxel collision (PS.3): emitters
    /// with a non-[`None`](CollisionMode::None) [`CollisionMode`] test
    /// each particle's post-step position against `scene`'s solid
    /// voxels. See [`CollisionMode`] for the sampling caveats.
    pub fn update_with_scene(&mut self, dt: f64, scene: &Scene) {
        self.step(dt, Some(scene));
    }

    /// The shared body of the `update` variants.
    fn step(&mut self, dt: f64, scene: Option<&Scene>) {
        let dt = dt.max(0.0);
        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            let state = self.emitters[p.emitter_slot as usize]
                .as_ref()
                .expect("live particle retains its emitter");
            if p.advance(dt as f32, &state.def, scene) {
                i += 1;
            } else {
                // The particle swapped into i still needs this step.
                self.remove_particle(i);
            }
        }

        // Reuse freed budget now. Newborns get their first step next frame.
        for i in 0..self.rates.len() {
            let source = &mut self.rates[i];
            let slot = source.slot;
            let n = source.due(dt);
            if n > 0 {
                self.spawn_from(slot, n);
            }
        }
    }

    /// The live particles, unordered (the pool swap-removes).
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Number of live particles.
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Number of active (non-retired) emitters.
    #[must_use]
    pub fn emitter_count(&self) -> usize {
        self.emitters
            .iter()
            .filter(|e| e.as_ref().is_some_and(|s| !s.retired))
            .count()
    }

    /// Leak-gate introspection (DT.3): `true` when every emitter slot
    /// has been reclaimed — the strict form of [`Self::emitter_count`]
    /// `== 0`, which ignores retired-but-not-yet-drained slots (a
    /// transient `voxel_debris` emitter lingers until its last
    /// particle dies). Test-only: the debris leak gate lives in a
    /// sibling module, so it cannot reach `emitters` directly.
    #[cfg(test)]
    pub(crate) fn emitter_slots_all_free(&self) -> bool {
        self.emitters.iter().all(Option::is_none)
    }

    /// Spawns dropped by the budget since construction. A steadily
    /// climbing value means the effect design outruns
    /// [`set_max_particles`](Self::set_max_particles).
    #[must_use]
    pub fn dropped_spawns(&self) -> u64 {
        self.dropped_spawns
    }

    /// Charge only the requests that exceed the remaining budget. Dropped
    /// particles consume no random numbers, even after the cap is lowered.
    fn spawn_count(&mut self, requested: usize) -> usize {
        let count = requested.min(self.max_particles.saturating_sub(self.particles.len()));
        self.dropped_spawns += (requested - count) as u64;
        count
    }

    /// Spawn up to `n` particles from emitter `slot`; returns how many
    /// fit the budget.
    fn spawn_from(&mut self, slot: usize, n: u32) -> u32 {
        let count = self.spawn_count(n as usize);
        let state = self.emitters[slot].as_mut().expect("active emitter");
        for _ in 0..count {
            let def = &state.def;
            // Position: emitter pos + the shape's offset (PS.2).
            let mut pos = def.pos;
            match def.shape {
                EmitterShape::Point => {}
                EmitterShape::Sphere { radius } => {
                    // Uniform in the ball: direction × r·∛u.
                    let dir = self.rng.unit_vec();
                    let r = radius * self.rng.next_f32().cbrt();
                    pos = (Vec3::from_array(pos) + dir * r).to_array();
                }
                EmitterShape::Box { half } => {
                    // Arguments evaluate left to right, so the draw order is x, y, z.
                    let jitter = Vec3::new(
                        self.rng.next_f32(),
                        self.rng.next_f32(),
                        self.rng.next_f32(),
                    ) * 2.0
                        - 1.0;
                    pos = (Vec3::from_array(pos) + jitter * Vec3::from_array(half)).to_array();
                }
            }

            let vel = sample_velocity(&mut self.rng, &def.velocity);
            self.particles
                .push(state.particle(&mut self.rng, pos, vel, def.tint));
        }
        count as u32
    }

    /// Expiry, collisions and stale models all release the same resources.
    fn remove_particle(&mut self, index: usize) {
        let p = self.particles.swap_remove(index);
        if let Some(instance) = p.instance {
            self.dead_instances.push(instance);
        }
        let state = self.emitters[p.emitter_slot as usize]
            .as_mut()
            .expect("live particle retains its emitter");
        state.live -= 1;
        if state.retired && state.live == 0 {
            let id = state.id;
            self.release_emitter(id);
        }
    }
}

/// Per-emitter live state.
struct EmitterState {
    id: EmitterId,
    def: ParticleEmitterDef,
    /// Live particles owned by this emitter — a retired emitter's
    /// state is kept until this drains to 0 (particles read their
    /// def's gravity/drag every step).
    live: u32,
    /// [`ParticleSystem::remove_emitter`] called: stop spawning, free
    /// the state once `live == 0`.
    retired: bool,
}

impl EmitterState {
    /// Ordinary particles and debris differ only in how they sample these inputs.
    fn particle(&mut self, rng: &mut Pcg32, pos: [f32; 3], vel: [f32; 3], tint: Rgb) -> Particle {
        let def = &self.def;
        let lifetime = rng.range_f32(&def.lifetime).max(1e-3);
        self.live += 1;
        Particle {
            pos,
            vel,
            age: 0.0,
            lifetime,
            scale: def.scale,
            yaw: 0.0,
            spin_rate: rng.range_f32(&def.spin),
            alpha: fade_alpha(0.0, lifetime, def.fade_in_frac, def.fade_out_frac),
            tint,
            emitter_slot: self.id.slot,
            instance: None,
            last_alpha: 255,
            last_tint: Rgb::WHITE,
            tint_start: tint,
        }
    }
}

/// Continuous emitters compete for the budget in registration order,
/// independent of which storage slots happened to be free.
struct RateEmitter {
    slot: usize,
    rate: f64,
    remainder: f64,
}

impl RateEmitter {
    fn due(&mut self, dt: f64) -> u32 {
        self.remainder += self.rate * dt;
        let whole = self.remainder.floor();
        self.remainder -= whole;
        whole as u32
    }
}
