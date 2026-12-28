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

use std::ops::Range;

use glam::{IVec3, Vec3};
use roxlap_scene::{Grid, Scene};

use crate::Rgb;
use crate::{
    BillboardLighting, DynSpriteTransform, SceneRenderer, ShadowFlags, SpriteInstanceId,
    SpriteModelId,
};

/// Stable handle to an emitter inside one [`ParticleSystem`] — the
/// result of [`add_emitter`](ParticleSystem::add_emitter), passed to
/// the per-emitter setters and [`burst`](ParticleSystem::burst).
/// A removed handle stays stale even after its slot is reused.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct EmitterId {
    slot: u32,
    generation: u32,
}

/// How an emitter produces particles.
#[derive(Clone, Copy, Debug)]
pub enum SpawnMode {
    /// Continuous emission at `n` particles per second; fractional
    /// particles accumulate across frames, so `Rate(0.5)` spawns one
    /// particle every two seconds regardless of frame rate.
    Rate(f32),
    /// One burst of `n` particles the moment the emitter is added,
    /// then nothing (explosions). Further bursts via
    /// [`burst`](ParticleSystem::burst).
    Burst(u32),
    /// Nothing automatic — the host calls
    /// [`burst`](ParticleSystem::burst) itself.
    Manual,
}

/// Where new particles appear, relative to the emitter position (PS.2).
#[derive(Clone, Copy, Debug, Default)]
pub enum EmitterShape {
    /// Every particle starts exactly at the emitter position (default).
    #[default]
    Point,
    /// Uniform inside a ball of this radius.
    Sphere {
        /// Ball radius, world units.
        radius: f32,
    },
    /// Uniform inside an axis-aligned box of these half-extents.
    Box {
        /// Half-extents per axis, world units.
        half: [f32; 3],
    },
}

/// Directional cone emission (PS.2) — fountains, muzzle flashes,
/// impact sprays: a random direction within `half_angle_deg` of
/// `axis`, at a speed sampled from `speed`.
#[derive(Clone, Debug)]
pub struct ConeDef {
    /// Cone axis (need not be unit length; a zero vector falls back to
    /// straight **up**, `[0, 0, -1]` — +z is down).
    pub axis: [f32; 3],
    /// Cone half-angle in **degrees** (the [`SpotLight`] convention):
    /// `0` = a beam along the axis, `180` = fully isotropic. Clamped
    /// to `0..=180`.
    ///
    /// [`SpotLight`]: crate::SpotLight
    pub half_angle_deg: f32,
    /// Speed along the sampled direction, world units/second, uniform.
    pub speed: Range<f32>,
}

/// Initial particle velocity: a fixed base, an isotropic spread, and
/// an optional directional cone — the three compose by addition.
#[derive(Clone, Debug, Default)]
pub struct VelocityDef {
    /// Velocity every particle starts from, world units/second.
    /// Remember +z is down: a fountain fires with negative z.
    pub base: [f32; 3],
    /// Magnitude of the random isotropic kick added to `base`: each
    /// particle adds a uniformly random direction scaled by a uniform
    /// `0..spread` speed. `0.0` (default) = no randomness.
    pub spread: f32,
    /// Optional cone kick added on top (PS.2). `None` (default) = no
    /// directional term.
    pub cone: Option<ConeDef>,
}

/// How particles react to solid voxels (PS.3) — checked only by the
/// `_with_scene` update/tick variants; the scene-free ones never
/// collide. The test looks for a solid voxel from the post-step position
/// up to half a voxel along the velocity ([`Scene::resolve_voxel`],
/// reused): contact registers slightly before visual
/// interpenetration, fast particles can tunnel through walls thinner
/// than one step's travel, and a **resting** particle (zero velocity)
/// is never re-tested — all acceptable for effects, none of this is a
/// physics engine.
///
/// [`Scene::resolve_voxel`]: roxlap_scene::Scene::resolve_voxel
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CollisionMode {
    /// No voxel interaction (default) — particles pass through.
    #[default]
    None,
    /// Die on contact (impact sparks, raindrops).
    Kill,
    /// Reflect off the surface: velocity flips on the grid axes of the
    /// voxel faces that were hit, then the whole velocity scales by
    /// `restitution` — tangential damping included, deliberately arcade.
    Bounce {
        /// Energy kept per bounce, `0..=1` (`0.5` = half).
        restitution: f32,
    },
}

/// Recipe for [`add_emitter`](ParticleSystem::add_emitter). Construct
/// with [`ParticleEmitterDef::new`] and override what the effect needs;
/// there is no `Default` because a def is meaningless without a live
/// [`SpriteModelId`].
#[derive(Clone, Debug)]
pub struct ParticleEmitterDef {
    /// The kv6 sprite model every particle instantiates (a puff, a
    /// spark, a shard) — from
    /// [`add_sprite_model`](crate::SceneRenderer::add_sprite_model).
    pub model: SpriteModelId,
    /// Emitter position, world space. Movable later via
    /// [`set_emitter_pos`](ParticleSystem::set_emitter_pos).
    pub pos: [f32; 3],
    /// Spawn-position distribution around `pos` (PS.2; default
    /// [`EmitterShape::Point`]).
    pub shape: EmitterShape,
    /// Spawn behaviour (default [`SpawnMode::Manual`]).
    pub spawn: SpawnMode,
    /// Per-particle lifetime, seconds, sampled uniformly. A degenerate
    /// range (`end <= start`) collapses to `start`. Clamped to ≥ 1 ms.
    pub lifetime: Range<f32>,
    /// Initial velocity distribution.
    pub velocity: VelocityDef,
    /// Constant acceleration, world units/s² — gravity is **positive
    /// z** (default `[0, 0, 22]`, a decent arcade fall).
    pub gravity: [f32; 3],
    /// Linear drag coefficient, 1/s: each step removes
    /// `drag · vel · dt`, at most the whole velocity. `0.0` = ballistic;
    /// smoke wants ~1-3.
    pub drag: f32,
    /// Voxel-collision reaction (PS.3; default [`CollisionMode::None`]).
    /// Only the `_with_scene` update/tick variants test it.
    pub collision: CollisionMode,
    /// Uniform base scale applied to the instance basis (`1.0` =
    /// authored model size). The rendered scale clamps to ≥ 0.05 —
    /// a degenerate basis silently skips drawing.
    pub scale: f32,
    /// End-of-life scale (PS.2): the particle lerps `scale →
    /// scale_end` over its lifetime — growing smoke, shrinking sparks.
    /// `None` (default) = constant.
    pub scale_end: Option<f32>,
    /// Spin rate about the world vertical, **radians/second**, sampled
    /// uniformly per particle (PS.2) — a symmetric range like
    /// `-3.0..3.0` spins debris both ways. Default `0.0..0.0` = no
    /// spin.
    pub spin: Range<f32>,
    /// Fraction of the lifetime over which alpha ramps 0 → 255 at the
    /// **start** (PS.2) — smoke that condenses in rather than pops.
    /// `0.0` (default) = born fully opaque.
    pub fade_in_frac: f32,
    /// Fraction of the lifetime over which alpha fades 255 → 0 at the
    /// end (`0.25` = the last quarter). `0.0` = no fade, particles
    /// vanish at full opacity.
    pub fade_out_frac: f32,
    /// Per-particle RGB tint, packed `0x00RRGGBB` (white = no-op).
    pub tint: Rgb,
    /// End-of-life tint (PS.2): lerped per channel from `tint` over
    /// the lifetime — white-hot → red → dark ember. `None` (default) =
    /// constant.
    pub tint_end: Option<Rgb>,
    /// Voxel-material id for every particle (TV palette; `0` opaque).
    /// Smoke wants an alpha/volumetric material, sparks additive.
    pub material: u8,
    /// Shading-normal mode (default [`BillboardLighting::FaceNormal`];
    /// glowing effects want [`BillboardLighting::FullBright`]).
    pub lighting: BillboardLighting,
    /// Shadow participation. Defaults to **neither cast nor receive** —
    /// hundreds of shadow-casting particles are a perf trap; opt back
    /// in per effect.
    pub shadows: ShadowFlags,
}

impl ParticleEmitterDef {
    /// Apply non-default instance settings once, when the particle first renders.
    fn spawn_instance(
        &self,
        facade: &mut impl ParticleFacade,
        xf: DynSpriteTransform,
    ) -> Option<SpriteInstanceId> {
        let id = facade.spawn(self.model, xf)?;
        if self.material != 0 {
            facade.set_material(id, self.material);
        }
        if self.lighting != BillboardLighting::default() {
            facade.set_lighting(id, self.lighting);
        }
        if self.shadows != ShadowFlags::default() {
            facade.set_shadows(id, self.shadows);
        }
        Some(id)
    }

    /// A def with every field at its documented default: manual spawn
    /// at a point at the origin, 1-2 s lifetime, no initial velocity,
    /// arcade gravity, no drag, constant unit scale, no spin, fade out
    /// over the last quarter, constant no-op tint, opaque material,
    /// face-normal lighting, shadows off.
    #[must_use]
    pub fn new(model: SpriteModelId) -> Self {
        Self {
            model,
            pos: [0.0, 0.0, 0.0],
            shape: EmitterShape::Point,
            spawn: SpawnMode::Manual,
            lifetime: 1.0..2.0,
            velocity: VelocityDef::default(),
            gravity: [0.0, 0.0, 22.0],
            drag: 0.0,
            collision: CollisionMode::None,
            scale: 1.0,
            scale_end: None,
            spin: 0.0..0.0,
            fade_in_frac: 0.0,
            fade_out_frac: 0.25,
            tint: Rgb::WHITE,
            tint_end: None,
            material: 0,
            lighting: BillboardLighting::FaceNormal,
            shadows: ShadowFlags {
                casts: false,
                receives: false,
            },
        }
    }
}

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
    pub(crate) emitter_slot: u32,
    /// The facade instance backing this particle: `None` until the
    /// first [`sync`](ParticleSystem::sync) spawns it.
    pub(crate) instance: Option<SpriteInstanceId>,
    /// The alpha last written to the facade (which defaults a fresh
    /// instance to 255) — `sync` calls the per-instance alpha setter
    /// only when this differs, since alpha has no batch API.
    pub(crate) last_alpha: u8,
    /// The tint last written to the facade (fresh-instance default:
    /// white) — same change-only discipline as `last_alpha`.
    pub(crate) last_tint: Rgb,
    /// The tint this particle was born with — the `tint_end` lerp's
    /// start point. Usually the emitter's `tint`; `carve_debris` seeds
    /// it with the sampled voxel colour.
    pub(crate) tint_start: Rgb,
}

impl Particle {
    /// World transform used by [`ParticleSystem::sync`]. Hosts presenting
    /// snapshots on another thread can copy this pose without an instance ID.
    #[must_use]
    pub fn transform(&self) -> DynSpriteTransform {
        particle_xf(self)
    }

    /// False on expiry or a lethal impact. The pool reclaims the particle immediately.
    fn advance(
        &mut self,
        dt: f32,
        def: &ParticleEmitterDef,
        scene: Option<&roxlap_scene::Scene>,
    ) -> bool {
        self.age += dt;
        if self.age >= self.lifetime {
            return false;
        }

        // Semi-implicit Euler. A bounce keeps the pre-step position.
        let mut vel = Vec3::from_array(self.vel);
        // Drag can stop the particle in one long step, not turn it back.
        let drag = def.drag.min(dt.recip());
        vel += (Vec3::from_array(def.gravity) - drag * vel) * dt;
        let pos = Vec3::from_array(self.pos);
        let next = pos + vel * dt;
        let contact = scene
            .filter(|_| def.collision != CollisionMode::None)
            .and_then(|scene| solid_ahead(scene, next, vel));
        match (contact, def.collision) {
            (None, _) => self.pos = next.to_array(),
            (Some((grid, voxel)), CollisionMode::Bounce { restitution }) => {
                vel = reflect(grid, voxel, pos, vel) * restitution;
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

/// `vel` after hitting `voxel` from `pos`. Flips the grid axes of the
/// voxel's open faces on the side of `pos`. Without one, for example inside
/// a wall, the whole velocity reverses.
fn reflect(grid: &Grid, voxel: IVec3, pos: Vec3, vel: Vec3) -> Vec3 {
    let from = grid.transform.world_to_local(pos.as_dvec3());
    let side = (from.floor().as_ivec3().saturating_sub(voxel)).signum();
    let mut local = grid.transform.world_dir_to_local(vel.as_dvec3());
    let mut reflected = false;
    for (axis, unit) in IVec3::AXES.into_iter().enumerate() {
        let open = side[axis] != 0 && !grid.voxel_solid(voxel.saturating_add(unit * side[axis]));
        if open {
            local[axis] = -local[axis];
            reflected = true;
        }
    }
    if reflected {
        (grid.transform.rotation * local).as_vec3()
    } else {
        -vel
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

/// PCG32 (Melissa O'Neill's `pcg32_oneseq`): 64-bit state, 32-bit
/// output. Deterministic and tiny — same seed + same `dt` sequence ⇒
/// bit-identical simulation, so effects are golden-testable. Not
/// cryptographic, deliberately.
struct Pcg32 {
    state: u64,
}

impl Pcg32 {
    const MULT: u64 = 6_364_136_223_846_793_005;
    const INC: u64 = 1_442_695_040_888_963_407;

    fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: seed.wrapping_add(Self::INC),
        };
        rng.next_u32();
        rng
    }

    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(Self::INC);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        xorshifted.rotate_right((old >> 59) as u32)
    }

    /// Uniform in `[0, 1)` with 24 bits of mantissa.
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform in `[start, end)`; a degenerate range yields `start`.
    fn range_f32(&mut self, r: &Range<f32>) -> f32 {
        if r.end <= r.start {
            return r.start;
        }
        r.start + (r.end - r.start) * self.next_f32()
    }

    /// Uniform direction on the unit sphere (cube-rejection — no
    /// trig, deterministic step count per accepted sample stream).
    fn unit_vec(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.next_f32() * 2.0 - 1.0,
                self.next_f32() * 2.0 - 1.0,
                self.next_f32() * 2.0 - 1.0,
            );
            let len2 = v.length_squared();
            if len2 > 1e-4 && len2 <= 1.0 {
                return v.normalize();
            }
        }
    }
}

/// Default [`ParticleSystem`] particle budget.
pub const DEFAULT_MAX_PARTICLES: usize = 4096;

/// One debris fragment to spawn.
struct DebrisSite {
    pos: [f32; 3],
    /// Direction away from the burst centre, any length; (near) zero
    /// means "at the centre".
    offset: [f32; 3],
    tint: Rgb,
}

/// Debris cap per [`ParticleSystem::carve_debris`] call: bigger carves
/// stride-sample an even spatial subset down to this many particles,
/// so one large explosion can't monopolise the pool budget.
pub const CARVE_DEBRIS_CAP: usize = 96;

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
    pub fn update_with_scene(&mut self, dt: f64, scene: &roxlap_scene::Scene) {
        self.step(dt, Some(scene));
    }

    /// The shared body of the `update` variants.
    fn step(&mut self, dt: f64, scene: Option<&roxlap_scene::Scene>) {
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

    /// Drain the facade instances of particles that died since the
    /// last drain. [`sync`](Self::sync) removes each via
    /// [`remove_sprite_instance`](crate::SceneRenderer::remove_sprite_instance);
    /// hosts doing their own rendering can consume it directly.
    pub fn drain_dead_instances(&mut self) -> impl Iterator<Item = SpriteInstanceId> + '_ {
        self.dead_instances.drain(..)
    }

    /// Newborn spawns that failed because the emitter's
    /// [`SpriteModelId`] went stale (the model was removed / the
    /// registry was reset). Each failure kills its particle — a
    /// climbing value means an emitter outlived its model.
    #[must_use]
    pub fn stale_model_kills(&self) -> u64 {
        self.stale_model_kills
    }

    /// Mirror the simulation into `renderer` (PS.1): despawn the dead,
    /// spawn newborns **pre-posed** (the documented streaming-spawn
    /// path — no one-frame axis-aligned flash) with their one-time
    /// material/lighting/shadow/tint setup, batch-move everything else
    /// via one
    /// [`set_sprite_instance_transforms`](SceneRenderer::set_sprite_instance_transforms),
    /// and write alpha only for particles whose fade actually changed
    /// (alpha has no batch API). Call after
    /// [`update`](Self::update), before
    /// [`render`](SceneRenderer::render) — or use
    /// [`tick`](Self::tick).
    pub fn sync(&mut self, renderer: &mut SceneRenderer) {
        self.sync_with(renderer);
    }

    /// [`update`](Self::update) + [`sync`](Self::sync) in one call —
    /// the per-frame default, named after the facade's own
    /// [`tick`](SceneRenderer::tick).
    pub fn tick(&mut self, renderer: &mut SceneRenderer, dt: f64) {
        self.step(dt, None);
        self.sync_with(renderer);
    }

    /// [`update_with_scene`](Self::update_with_scene) +
    /// [`sync`](Self::sync) — [`tick`](Self::tick) for hosts using
    /// [`CollisionMode`] emitters. Call before handing the same scene
    /// to [`render`](SceneRenderer::render).
    pub fn tick_with_scene(
        &mut self,
        renderer: &mut SceneRenderer,
        dt: f64,
        scene: &roxlap_scene::Scene,
    ) {
        self.step(dt, Some(scene));
        self.sync_with(renderer);
    }

    /// [`sync`](Self::sync) against the internal facade seam — the
    /// testable core (see [`ParticleFacade`]).
    fn sync_with<F: ParticleFacade>(&mut self, facade: &mut F) {
        // 1. Dead first — frees instance slots before this frame's
        //    spawns reuse them.
        for id in self.dead_instances.drain(..) {
            facade.despawn(id);
        }

        // 2. One pass: spawn newborns, batch-collect live moves.
        self.xf_scratch.clear();
        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            let id = if let Some(id) = p.instance {
                self.xf_scratch.push((id, p.transform()));
                id
            } else {
                let state = self.emitters[p.emitter_slot as usize]
                    .as_ref()
                    .expect("live particle retains its emitter");
                let Some(id) = state.def.spawn_instance(facade, p.transform()) else {
                    // A stale model can never render. Don't retry on every frame.
                    self.stale_model_kills += 1;
                    self.remove_particle(i);
                    continue;
                };
                p.instance = Some(id);
                id
            };
            if p.alpha != p.last_alpha {
                facade.set_alpha(id, p.alpha);
                p.last_alpha = p.alpha;
            }
            if p.tint != p.last_tint {
                facade.set_tint(id, p.tint);
                p.last_tint = p.tint;
            }
            i += 1;
        }
        if !self.xf_scratch.is_empty() {
            facade.set_transforms(&self.xf_scratch);
        }
    }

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
        scene: &mut roxlap_scene::Scene,
        grid: roxlap_scene::GridId,
        centre: glam::IVec3,
        radius: u32,
        outward: Range<f32>,
        def: &ParticleEmitterDef,
    ) -> u32 {
        let Some(g) = scene.grid_mut(grid) else {
            return 0;
        };
        // 1. Sample the solid voxels' colours before they vanish.
        let r = radius as i32;
        let mut samples: Vec<(glam::IVec3, roxlap_formats::VoxColor)> = Vec::new();
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    if x * x + y * y + z * z > r * r {
                        continue;
                    }
                    let v = centre + glam::IVec3::new(x, y, z);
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
        let to_world = |v: glam::IVec3| -> [f32; 3] {
            let local = (v.as_dvec3() + glam::DVec3::splat(0.5)) * transform.voxel_world_size;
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

/// The pose a particle renders at: position + a basis rotated by
/// [`Particle::yaw`] about the world vertical and uniformly scaled by
/// [`Particle::scale`]. The scale clamps to ≥ 0.05 — a degenerate
/// basis makes the facade silently skip drawing, which is right for a
/// kill but wrong for a fade.
fn particle_xf(p: &Particle) -> DynSpriteTransform {
    let k = p.scale.max(0.05);
    let (c, s) = (p.yaw.cos() * k, p.yaw.sin() * k);
    DynSpriteTransform {
        pos: p.pos,
        right: [c, s, 0.0],
        up: [-s, c, 0.0],
        forward: [0.0, 0.0, k],
    }
}

/// Sample one initial velocity from a [`VelocityDef`]: base +
/// isotropic spread + cone, by addition.
fn sample_velocity(rng: &mut Pcg32, v: &VelocityDef) -> [f32; 3] {
    let mut vel = Vec3::from_array(v.base);
    if v.spread > 0.0 {
        let dir = rng.unit_vec();
        let speed = rng.next_f32() * v.spread;
        vel += dir * speed;
    }
    if let Some(cone) = &v.cone {
        let dir = cone_dir(rng, cone.axis, cone.half_angle_deg);
        let speed = rng.range_f32(&cone.speed);
        vel += dir * speed;
    }
    vel.to_array()
}

/// Uniform random direction within `half_angle_deg` of `axis` —
/// uniform over the spherical cap, so a wide cone doesn't bunch at the
/// rim. A degenerate axis falls back to straight up (`[0, 0, -1]`).
fn cone_dir(rng: &mut Pcg32, axis: [f32; 3], half_angle_deg: f32) -> Vec3 {
    let axis = Vec3::from_array(axis);
    let w = if axis.length_squared() > 1e-12 {
        axis.normalize()
    } else {
        Vec3::NEG_Z
    };
    // cos θ uniform on [cos half, 1] ⇒ uniform area on the cap.
    let cos_half = half_angle_deg.clamp(0.0, 180.0).to_radians().cos();
    let cz = 1.0 - rng.next_f32() * (1.0 - cos_half);
    let sz = (1.0 - cz * cz).max(0.0).sqrt();
    let phi = rng.next_f32() * std::f32::consts::TAU;
    // Any orthonormal frame around `w`: cross with the axis `w` leans
    // on least.
    let t = if w.x.abs() < 0.5 { Vec3::X } else { Vec3::Y };
    let u = w.cross(t).normalize();
    let v = w.cross(u);
    let (cp, sp) = (phi.cos() * sz, phi.sin() * sz);
    w * cz + u * cp + v * sp
}

/// The solid voxel up to half a voxel ahead of `pos` along `vel`. `None`
/// without velocity: a resting particle never collides again.
fn solid_ahead(scene: &Scene, pos: Vec3, vel: Vec3) -> Option<(&Grid, IVec3)> {
    let (grid, voxel) = scene.resolve_voxel(pos.as_dvec3(), vel.as_dvec3())?;
    Some((scene.grid(grid)?, voxel))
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

/// The slice of [`SceneRenderer`] that [`ParticleSystem::sync`]
/// drives — an internal seam so the binding logic (spawn ordering,
/// one-time setup, change-only alpha writes) is unit-testable with a
/// mock, since constructing a real backend needs a window. The facade
/// impl is pure forwarding.
pub(crate) trait ParticleFacade {
    fn spawn(&mut self, model: SpriteModelId, xf: DynSpriteTransform) -> Option<SpriteInstanceId>;
    fn despawn(&mut self, id: SpriteInstanceId);
    fn set_transforms(&mut self, batch: &[(SpriteInstanceId, DynSpriteTransform)]);
    fn set_alpha(&mut self, id: SpriteInstanceId, alpha: u8);
    fn set_tint(&mut self, id: SpriteInstanceId, tint: Rgb);
    fn set_material(&mut self, id: SpriteInstanceId, material: u8);
    fn set_lighting(&mut self, id: SpriteInstanceId, mode: BillboardLighting);
    fn set_shadows(&mut self, id: SpriteInstanceId, flags: ShadowFlags);
}

impl ParticleFacade for SceneRenderer {
    fn spawn(&mut self, model: SpriteModelId, xf: DynSpriteTransform) -> Option<SpriteInstanceId> {
        self.add_sprite_instance_posed(model, xf)
    }
    fn despawn(&mut self, id: SpriteInstanceId) {
        // A stale handle here means the host reset the registry
        // (`set_sprites`) — already gone, nothing owed.
        self.remove_sprite_instance(id);
    }
    fn set_transforms(&mut self, batch: &[(SpriteInstanceId, DynSpriteTransform)]) {
        self.set_sprite_instance_transforms(batch);
    }
    fn set_alpha(&mut self, id: SpriteInstanceId, alpha: u8) {
        self.set_sprite_instance_alpha(id, alpha);
    }
    fn set_tint(&mut self, id: SpriteInstanceId, tint: Rgb) {
        self.set_sprite_instance_tint(id, tint);
    }
    fn set_material(&mut self, id: SpriteInstanceId, material: u8) {
        self.set_sprite_instance_material(id, material);
    }
    fn set_lighting(&mut self, id: SpriteInstanceId, mode: BillboardLighting) {
        self.set_sprite_instance_lighting(id, mode);
    }
    fn set_shadows(&mut self, id: SpriteInstanceId, flags: ShadowFlags) {
        self.set_sprite_instance_shadow_flags(id, flags);
    }
}

/// Alpha for `age` of `lifetime`: ramps 0 → 255 over the leading
/// `in_frac` (PS.2), 255 → 0 over the trailing `out_frac`, 255 in
/// between; overlapping windows take the darker of the two.
fn fade_alpha(age: f32, lifetime: f32, in_frac: f32, out_frac: f32) -> u8 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles::SlotHandle;

    /// A model handle for tests. The sim core never dereferences it —
    /// only `sync` (PS.1) resolves models — so a minted dummy is fine.
    fn dummy_model() -> SpriteModelId {
        SpriteModelId::mint(0, 0)
    }

    fn base_def() -> ParticleEmitterDef {
        ParticleEmitterDef {
            spawn: SpawnMode::Manual,
            lifetime: 1.0..1.0,
            gravity: [0.0, 0.0, 0.0],
            fade_out_frac: 0.0,
            ..ParticleEmitterDef::new(dummy_model())
        }
    }

    #[test]
    fn same_seed_is_bit_identical() {
        let run = || {
            let mut sys = ParticleSystem::new(0x00C0_FFEE);
            let em = sys.add_emitter(ParticleEmitterDef {
                spawn: SpawnMode::Rate(120.0),
                lifetime: 0.3..0.9,
                velocity: VelocityDef {
                    base: [0.0, 0.0, -10.0],
                    spread: 4.0,
                    ..VelocityDef::default()
                },
                gravity: [0.0, 0.0, 22.0],
                ..ParticleEmitterDef::new(dummy_model())
            });
            sys.burst(em, 7);
            for _ in 0..60 {
                sys.update(1.0 / 60.0);
            }
            sys.particles()
                .iter()
                .map(|p| (p.pos, p.vel, p.age, p.lifetime))
                .collect::<Vec<_>>()
        };
        let (a, b) = (run(), run());
        assert_eq!(a.len(), b.len());
        for (pa, pb) in a.iter().zip(&b) {
            assert_eq!(pa, pb, "same seed must be bit-identical");
        }
        assert!(!a.is_empty());
    }

    #[test]
    fn rate_accumulates_across_frames() {
        let mut sys = ParticleSystem::new(1);
        sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Rate(10.0),
            lifetime: 100.0..100.0,
            ..base_def()
        });
        for _ in 0..10 {
            sys.update(0.1);
        }
        assert_eq!(sys.particle_count(), 10);

        // Sub-particle rates accumulate: 0.5/s over 2 s = 1 particle.
        let mut slow = ParticleSystem::new(2);
        slow.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Rate(0.5),
            lifetime: 100.0..100.0,
            ..base_def()
        });
        for _ in 0..20 {
            slow.update(0.1);
        }
        assert_eq!(slow.particle_count(), 1);
    }

    #[test]
    fn rates_get_freed_budget_in_registration_order() {
        let mut sys = ParticleSystem::new(81);
        sys.set_max_particles(1);
        let old = sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Rate(4.0),
            ..base_def()
        });
        sys.burst(old, 1);
        let source = |x| ParticleEmitterDef {
            pos: [x, 0.0, 0.0],
            spawn: SpawnMode::Rate(1.0),
            ..base_def()
        };
        let first = sys.add_emitter(source(1.0));
        assert!(sys.remove_emitter(old));
        sys.update(0.5);
        assert_eq!(sys.dropped_spawns(), 0, "a retired source cannot compete");
        sys.update(0.5);
        let p = sys.particles()[0];
        assert_eq!((p.pos[0], p.age), (1.0, 0.0));
        sys.add_emitter(source(2.0));
        assert!(!sys.set_emitter_pos(old, [9.0; 3]));
        assert!(!sys.remove_emitter(old));
        assert_eq!(sys.burst(old, 1), 0);
        sys.update(1.0);
        assert_eq!(sys.particles()[0].pos[0], 1.0);
        assert_eq!(sys.dropped_spawns(), 1);
        assert!(sys.remove_emitter(first));
        sys.update(1.0);
        assert_eq!(sys.particles()[0].pos[0], 2.0);
    }

    #[test]
    fn debris_reuses_drained_slots_while_an_emitter_is_live() {
        let mut sys = ParticleSystem::new(82);
        let active = sys.add_emitter(base_def());
        let site = [([0.0; 3], Rgb::WHITE)];
        for _ in 0..64 {
            assert_eq!(sys.voxel_debris(&site, [0.0; 3], 0.0..0.0, &base_def()), 1);
            sys.update(1.0);
        }
        assert_eq!(sys.emitter_count(), 1);
        assert_eq!(sys.burst(active, 1), 1);
        assert_eq!(sys.emitters.len(), 2, "one active and one reusable slot");
    }

    #[test]
    fn lowering_the_budget_drops_spawns_without_sampling_or_allocating() {
        let mut sys = ParticleSystem::new(84);
        let active = sys.add_emitter(base_def());
        assert_eq!(sys.burst(active, 1), 1);
        let rng = sys.rng.state;
        sys.set_max_particles(0);
        sys.set_carve_debris_cap(1);
        let sites = [([0.0; 3], Rgb::WHITE); 3];
        assert_eq!(sys.voxel_debris(&sites, [0.0; 3], 1.0..3.0, &base_def()), 0);
        assert_eq!(sys.burst(active, 2), 0);
        assert_eq!(
            sys.dropped_spawns(),
            3,
            "one sampled site and two manual spawns"
        );
        assert_eq!(sys.particle_count(), 1);
        assert_eq!(sys.emitters.len(), 1);
        assert_eq!(sys.rng.state, rng);
    }

    #[test]
    fn a_swapped_in_particle_advances_once_with_its_own_drag() {
        let mut sys = ParticleSystem::new(83);
        let short = sys.add_emitter(ParticleEmitterDef {
            lifetime: 0.25..0.25,
            ..base_def()
        });
        sys.burst(short, 2);
        sys.remove_emitter(short);
        sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Burst(1),
            velocity: VelocityDef {
                base: [4., 0., 0.],
                ..Default::default()
            },
            gravity: [0., 0., 8.],
            drag: 0.5,
            ..base_def()
        });
        let mut facade = Mock::default();
        sys.sync_with(&mut facade);
        sys.update(-0.5);
        assert_eq!(sys.particles()[2].age, 0.0);
        sys.update(0.5);
        let [p] = sys.particles() else {
            panic!("only the last particle should survive")
        };
        assert_eq!(p.age, 0.5);
        assert_eq!(p.vel, [3., 0., 4.]);
        assert_eq!(p.pos, [1.5, 0., 2.]);
        let dead: Vec<_> = sys.drain_dead_instances().map(|id| id.parts().0).collect();
        assert_eq!(dead, [0, 1]);
    }

    #[test]
    fn burst_mode_fires_on_add() {
        let mut sys = ParticleSystem::new(3);
        sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Burst(5),
            ..base_def()
        });
        assert_eq!(sys.particle_count(), 5);
    }

    #[test]
    fn budget_drops_spawns_and_counts_them() {
        let mut sys = ParticleSystem::new(4);
        sys.set_max_particles(5);
        let em = sys.add_emitter(base_def());
        assert_eq!(sys.burst(em, 10), 5);
        assert_eq!(sys.particle_count(), 5);
        assert_eq!(sys.dropped_spawns(), 5);
    }

    #[test]
    fn particles_die_at_lifetime() {
        let mut sys = ParticleSystem::new(5);
        let em = sys.add_emitter(ParticleEmitterDef {
            lifetime: 0.5..0.5,
            ..base_def()
        });
        sys.burst(em, 3);
        sys.update(0.3);
        assert_eq!(sys.particle_count(), 3);
        sys.update(0.3); // age 0.6 ≥ 0.5
        assert_eq!(sys.particle_count(), 0);
        // Never synced ⇒ no facade instances owed.
        assert_eq!(sys.drain_dead_instances().count(), 0);
    }

    #[test]
    fn semi_implicit_euler_gravity() {
        let mut sys = ParticleSystem::new(6);
        let em = sys.add_emitter(ParticleEmitterDef {
            gravity: [0.0, 0.0, 10.0],
            lifetime: 100.0..100.0,
            ..base_def()
        });
        sys.burst(em, 1);
        sys.update(0.1);
        let p = sys.particles()[0];
        // vel += g·dt first, then pos += vel·dt.
        assert!((p.vel[2] - 1.0).abs() < 1e-6);
        assert!((p.pos[2] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn fade_curve_hits_endpoints() {
        assert_eq!(fade_alpha(0.0, 1.0, 0.0, 0.5), 255);
        assert_eq!(fade_alpha(0.5, 1.0, 0.0, 0.5), 255); // window edge
        assert_eq!(fade_alpha(0.75, 1.0, 0.0, 0.5), 127); // mid-fade
        assert_eq!(fade_alpha(1.0, 1.0, 0.0, 0.5), 0);
        assert_eq!(fade_alpha(0.99, 1.0, 0.0, 0.0), 255); // no fade
        // Fade-in (PS.2): born dark, ramps up, then the out-window
        // takes over; overlap picks the darker.
        assert_eq!(fade_alpha(0.0, 1.0, 0.25, 0.0), 0);
        assert_eq!(fade_alpha(0.125, 1.0, 0.25, 0.0), 127);
        assert_eq!(fade_alpha(0.25, 1.0, 0.25, 0.0), 255);
        assert_eq!(fade_alpha(0.5, 1.0, 1.0, 1.0), 127); // crossover
    }

    #[test]
    fn shapes_sample_within_bounds() {
        let mut sys = ParticleSystem::new(20);
        let sphere = sys.add_emitter(ParticleEmitterDef {
            pos: [10.0, 0.0, 0.0],
            shape: EmitterShape::Sphere { radius: 3.0 },
            ..base_def()
        });
        let boxy = sys.add_emitter(ParticleEmitterDef {
            pos: [-10.0, 0.0, 0.0],
            shape: EmitterShape::Box {
                half: [1.0, 2.0, 0.5],
            },
            ..base_def()
        });
        sys.burst(sphere, 64);
        sys.burst(boxy, 64);
        let mut spread = false;
        for p in sys.particles() {
            if p.pos[0] > 0.0 {
                let d = [p.pos[0] - 10.0, p.pos[1], p.pos[2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                assert!(r <= 3.0 + 1e-4, "sphere sample outside radius: {r}");
                spread |= r > 0.1;
            } else {
                let d = [p.pos[0] + 10.0, p.pos[1], p.pos[2]];
                assert!(
                    d[0].abs() <= 1.0 + 1e-4
                        && d[1].abs() <= 2.0 + 1e-4
                        && d[2].abs() <= 0.5 + 1e-4,
                    "box sample outside half-extents: {d:?}"
                );
                spread |= d[1].abs() > 1.0; // uses the wide axis
            }
        }
        assert!(spread, "samples must actually spread out");
    }

    #[test]
    fn cone_stays_within_half_angle() {
        let mut sys = ParticleSystem::new(21);
        let axis = [0.0, 1.0, -1.0]; // non-unit on purpose
        let em = sys.add_emitter(ParticleEmitterDef {
            velocity: VelocityDef {
                cone: Some(ConeDef {
                    axis,
                    half_angle_deg: 30.0,
                    speed: 5.0..10.0,
                }),
                ..VelocityDef::default()
            },
            ..base_def()
        });
        sys.burst(em, 64);
        let inv = 1.0 / (2.0_f32).sqrt();
        let w = [0.0, inv, -inv];
        let cos_half = 30.0_f32.to_radians().cos();
        for p in sys.particles() {
            let sp = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
            assert!(
                (5.0 - 1e-3..10.0 + 1e-3).contains(&sp),
                "speed in range: {sp}"
            );
            let cosang = (p.vel[0] * w[0] + p.vel[1] * w[1] + p.vel[2] * w[2]) / sp;
            assert!(
                cosang >= cos_half - 1e-4,
                "direction within the cone: cos {cosang} < {cos_half}"
            );
        }
        // A zero axis falls back to straight up (-z).
        assert_eq!(cone_dir(&mut Pcg32::new(1), [0.0; 3], 0.0), Vec3::NEG_Z);
    }

    #[test]
    fn spin_rotates_pose_and_keeps_scale() {
        let mut sys = ParticleSystem::new(22);
        let em = sys.add_emitter(ParticleEmitterDef {
            spin: 2.0..2.0,
            scale: 3.0,
            lifetime: 100.0..100.0,
            ..base_def()
        });
        sys.burst(em, 1);
        sys.update(0.25); // yaw = 0.5 rad
        let p = sys.particles()[0];
        assert!((p.yaw - 0.5).abs() < 1e-6);
        let xf = particle_xf(&p);
        // Columns stay orthogonal with length == scale.
        let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((len(xf.right) - 3.0).abs() < 1e-5);
        assert!((len(xf.up) - 3.0).abs() < 1e-5);
        assert!(xf.right[1].abs() > 0.1, "yaw actually rotates the basis");
        let dot = xf.right[0] * xf.up[0] + xf.right[1] * xf.up[1];
        assert!(dot.abs() < 1e-5);
    }

    #[test]
    fn scale_and_tint_lerp_over_life() {
        let mut sys = ParticleSystem::new(23);
        let em = sys.add_emitter(ParticleEmitterDef {
            lifetime: 2.0..2.0,
            scale: 1.0,
            scale_end: Some(3.0),
            tint: Rgb(0x00FF_0000),
            tint_end: Some(Rgb(0x0000_00FF)),
            ..base_def()
        });
        sys.burst(em, 1);
        sys.update(1.0);
        let p = sys.particles()[0];
        assert!((p.scale - 2.0).abs() < 1e-5, "mid-life scale: {}", p.scale);
        let (r, b) = ((p.tint.0 >> 16) & 0xff, p.tint.0 & 0xff);
        assert!(
            (126..=128).contains(&r) && (126..=128).contains(&b),
            "mid tint: {:#08x}",
            p.tint.0
        );

        // sync writes the lerping tint every frame it changes.
        let mut f = Mock::default();
        sys.sync_with(&mut f);
        assert_eq!(f.tints.len(), 1);
        sys.update(0.1);
        sys.sync_with(&mut f);
        assert_eq!(f.tints.len(), 2, "changed tint re-syncs");
    }

    #[test]
    fn retired_emitter_drains_then_frees() {
        let mut sys = ParticleSystem::new(7);
        let em = sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Rate(1000.0),
            lifetime: 0.2..0.2,
            ..base_def()
        });
        sys.update(0.01);
        assert!(sys.particle_count() > 0);
        assert!(sys.remove_emitter(em));
        assert_eq!(sys.emitter_count(), 0);
        // Stale-handle ops are safe no-ops.
        assert!(!sys.remove_emitter(em));
        assert!(!sys.set_emitter_pos(em, [1.0, 2.0, 3.0]));
        assert_eq!(sys.burst(em, 10), 0);
        // In-flight particles live out their lifetime, then the slot
        // frees.
        let live = sys.particle_count();
        sys.update(0.3);
        assert_eq!(sys.particle_count(), 0);
        assert!(live > 0);
        assert!(sys.emitters.iter().all(Option::is_none));
    }

    #[test]
    fn an_exhausted_emitter_slot_never_revives_old_handles() {
        let mut sys = ParticleSystem::new(85);
        let first = sys.add_emitter(base_def());
        // Skip directly to the last generation of this slot.
        let last = EmitterId {
            generation: u32::MAX,
            ..first
        };
        sys.emitters[first.slot as usize]
            .as_mut()
            .expect("active")
            .id = last;
        assert!(sys.remove_emitter(last));
        let next = sys.add_emitter(base_def());
        assert_ne!(next.slot, first.slot);
        assert_eq!(sys.burst(first, 1), 0);
        assert_eq!(sys.burst(last, 1), 0);
        assert_eq!(sys.burst(next, 1), 1);
    }

    /// Records every facade call `sync` makes; mints sequential ids.
    #[derive(Default)]
    struct Mock {
        next_slot: u32,
        fail_spawn: bool,
        spawns: Vec<(SpriteModelId, DynSpriteTransform)>,
        despawns: Vec<SpriteInstanceId>,
        batch_sizes: Vec<usize>,
        alphas: Vec<(SpriteInstanceId, u8)>,
        tints: Vec<Rgb>,
        materials: Vec<u8>,
        lightings: Vec<BillboardLighting>,
        shadows: Vec<ShadowFlags>,
    }

    impl ParticleFacade for Mock {
        fn spawn(
            &mut self,
            model: SpriteModelId,
            xf: DynSpriteTransform,
        ) -> Option<SpriteInstanceId> {
            if self.fail_spawn {
                return None;
            }
            self.spawns.push((model, xf));
            let id = SpriteInstanceId::mint(self.next_slot, 0);
            self.next_slot += 1;
            Some(id)
        }
        fn despawn(&mut self, id: SpriteInstanceId) {
            self.despawns.push(id);
        }
        fn set_transforms(&mut self, batch: &[(SpriteInstanceId, DynSpriteTransform)]) {
            self.batch_sizes.push(batch.len());
        }
        fn set_alpha(&mut self, id: SpriteInstanceId, alpha: u8) {
            self.alphas.push((id, alpha));
        }
        fn set_tint(&mut self, _id: SpriteInstanceId, tint: Rgb) {
            self.tints.push(tint);
        }
        fn set_material(&mut self, _id: SpriteInstanceId, material: u8) {
            self.materials.push(material);
        }
        fn set_lighting(&mut self, _id: SpriteInstanceId, mode: BillboardLighting) {
            self.lightings.push(mode);
        }
        fn set_shadows(&mut self, _id: SpriteInstanceId, flags: ShadowFlags) {
            self.shadows.push(flags);
        }
    }

    #[test]
    fn sync_spawns_once_then_batch_moves() {
        let mut sys = ParticleSystem::new(10);
        let em = sys.add_emitter(ParticleEmitterDef {
            lifetime: 100.0..100.0,
            ..base_def()
        });
        sys.burst(em, 3);
        let mut f = Mock::default();

        sys.sync_with(&mut f);
        // Newborns spawn pre-posed — no move batch for them.
        assert_eq!(f.spawns.len(), 3);
        assert!(f.batch_sizes.is_empty());
        // Particle shadows default off ≠ facade default (cast+receive)
        // ⇒ set once each; everything else is at facade defaults.
        assert_eq!(f.shadows.len(), 3);
        assert!(f.materials.is_empty() && f.tints.is_empty() && f.lightings.is_empty());
        assert!(f.alphas.is_empty(), "alpha 255 == facade default");

        // Next frame: no new spawns, one batch of 3.
        sys.update(0.01);
        sys.sync_with(&mut f);
        assert_eq!(f.spawns.len(), 3);
        assert_eq!(f.batch_sizes, vec![3]);
    }

    #[test]
    fn sync_one_time_setup_honours_def() {
        let mut sys = ParticleSystem::new(11);
        let em = sys.add_emitter(ParticleEmitterDef {
            lifetime: 100.0..100.0,
            tint: Rgb(0x00FF_0000),
            material: 5,
            lighting: BillboardLighting::FullBright,
            shadows: ShadowFlags::default(), // back to facade default
            ..base_def()
        });
        sys.burst(em, 1);
        let mut f = Mock::default();
        sys.sync_with(&mut f);
        assert_eq!(f.materials, vec![5]);
        assert_eq!(f.tints, vec![Rgb(0x00FF_0000)]);
        assert_eq!(f.lightings, vec![BillboardLighting::FullBright]);
        assert!(f.shadows.is_empty(), "facade-default shadows skip the call");
        // Re-sync repeats none of it: still one call per family.
        sys.update(0.01);
        sys.sync_with(&mut f);
        assert_eq!(f.materials.len() + f.tints.len() + f.lightings.len(), 3);
    }

    #[test]
    fn sync_despawns_dead_and_writes_alpha_on_change_only() {
        let mut sys = ParticleSystem::new(12);
        let em = sys.add_emitter(ParticleEmitterDef {
            lifetime: 1.0..1.0,
            fade_out_frac: 0.5,
            ..base_def()
        });
        sys.burst(em, 2);
        let mut f = Mock::default();
        sys.sync_with(&mut f);

        // Pre-fade window: alpha stays 255, no writes.
        sys.update(0.25);
        sys.sync_with(&mut f);
        assert!(f.alphas.is_empty());

        // Inside the fade window: one write per particle per change.
        sys.update(0.5); // age 0.75 ⇒ alpha 127
        sys.sync_with(&mut f);
        assert_eq!(f.alphas.len(), 2);
        assert!(f.alphas.iter().all(|&(_, a)| a == 127));

        // Death ⇒ despawn of exactly the minted ids.
        sys.update(0.5);
        assert_eq!(sys.particle_count(), 0);
        sys.sync_with(&mut f);
        assert_eq!(f.despawns.len(), 2);
    }

    #[test]
    fn stale_model_spawn_kills_particle() {
        let mut sys = ParticleSystem::new(13);
        let em = sys.add_emitter(base_def());
        sys.burst(em, 2);
        let mut f = Mock {
            fail_spawn: true,
            ..Mock::default()
        };
        sys.sync_with(&mut f);
        assert_eq!(sys.particle_count(), 0);
        assert_eq!(sys.stale_model_kills(), 2);
        // The emitter's live count drained cleanly: removing it frees
        // the slot immediately.
        assert!(sys.remove_emitter(em));
        assert!(sys.emitters.iter().all(Option::is_none));
    }

    #[test]
    fn particle_xf_scales_and_clamps() {
        let p = Particle {
            pos: [1.0, 2.0, 3.0],
            vel: [0.0; 3],
            age: 0.0,
            lifetime: 1.0,
            scale: 2.0,
            yaw: 0.0,
            spin_rate: 0.0,
            alpha: 255,
            tint: Rgb(0),
            emitter_slot: 0,
            instance: None,
            last_alpha: 255,
            last_tint: Rgb::WHITE,
            tint_start: Rgb(0),
        };
        let xf = particle_xf(&p);
        assert_eq!(xf.pos, [1.0, 2.0, 3.0]);
        assert_eq!((xf.right[0], xf.up[1], xf.forward[2]), (2.0, 2.0, 2.0));
        // Degenerate scale clamps to the visible minimum.
        let tiny = particle_xf(&Particle { scale: 0.0, ..p });
        assert_eq!(tiny.right[0], 0.05);
    }

    /// A scene with a solid slab: z ∈ 10..=12 across generous xy.
    fn scene_with_floor() -> roxlap_scene::Scene {
        use glam::{DVec3, IVec3};
        let mut scene = roxlap_scene::Scene::new();
        let id = scene.add_grid(roxlap_scene::GridTransform::at(DVec3::ZERO));
        let g = scene.grid_mut(id).expect("fresh grid");
        g.set_rect(
            IVec3::new(-16, -16, 10),
            IVec3::new(16, 16, 12),
            Some(roxlap_formats::VoxColor(0x80FF_FFFF)),
        );
        scene
    }

    /// An emitter dropping one particle straight down (+z) at the slab.
    fn falling(collision: CollisionMode) -> ParticleEmitterDef {
        ParticleEmitterDef {
            pos: [0.0, 0.0, 5.0],
            velocity: VelocityDef {
                base: [0.0, 0.0, 20.0],
                ..VelocityDef::default()
            },
            lifetime: 100.0..100.0,
            collision,
            ..base_def() // zero gravity — constant fall speed
        }
    }

    #[test]
    fn collision_kill_dies_on_contact() {
        let scene = scene_with_floor();
        let mut sys = ParticleSystem::new(30);
        let em = sys.add_emitter(falling(CollisionMode::Kill));
        sys.burst(em, 1);
        for _ in 0..20 {
            sys.update_with_scene(0.05, &scene);
        }
        assert_eq!(sys.particle_count(), 0, "dies at the slab");

        // The scene-free update never collides, whatever the mode.
        let mut free = ParticleSystem::new(30);
        let em = free.add_emitter(falling(CollisionMode::Kill));
        free.burst(em, 1);
        for _ in 0..20 {
            free.update(0.05);
        }
        assert_eq!(free.particle_count(), 1);
        assert!(free.particles()[0].pos[2] > 12.0, "fell straight through");
    }

    #[test]
    fn collision_none_passes_through() {
        let scene = scene_with_floor();
        let mut sys = ParticleSystem::new(31);
        let em = sys.add_emitter(falling(CollisionMode::None));
        sys.burst(em, 1);
        for _ in 0..20 {
            sys.update_with_scene(0.05, &scene);
        }
        assert!(sys.particles()[0].pos[2] > 12.0);
    }

    #[test]
    fn collision_bounce_reflects_and_damps() {
        let scene = scene_with_floor();
        let mut sys = ParticleSystem::new(32);
        let em = sys.add_emitter(falling(CollisionMode::Bounce { restitution: 0.5 }));
        sys.burst(em, 1);
        let mut bounced = false;
        for _ in 0..40 {
            sys.update_with_scene(0.05, &scene);
            let p = sys.particles()[0];
            assert!(p.pos[2] < 10.5, "never sinks into the slab: {}", p.pos[2]);
            if p.vel[2] < 0.0 {
                bounced = true;
            }
        }
        assert!(bounced, "velocity reflected upward");
        let p = sys.particles()[0];
        assert!(
            p.vel[2].abs() <= 10.0 + 1e-3,
            "restitution halves the speed: {}",
            p.vel[2]
        );
    }

    /// Velocity after one bounce with `restitution` 0.5.
    fn bounce(scene: &roxlap_scene::Scene, pos: [f32; 3], vel: [f32; 3]) -> [f32; 3] {
        let mut sys = ParticleSystem::new(84);
        sys.add_emitter(ParticleEmitterDef {
            pos,
            spawn: SpawnMode::Burst(1),
            velocity: VelocityDef {
                base: vel,
                ..Default::default()
            },
            collision: CollisionMode::Bounce { restitution: 0.5 },
            ..base_def()
        });
        sys.update_with_scene(0.25, scene);
        let p = sys.particles()[0];
        assert_eq!(p.pos, pos, "a bounce keeps the position");
        p.vel
    }

    #[test]
    fn bounce_off_a_floor_keeps_the_sideways_direction() {
        let scene = scene_with_floor();
        // Into the floor voxel below, into its neighbour, and stopping just
        // short of the floor.
        for pos in [[0.25, 0.25, 9.5], [0.875, 0.25, 9.5], [0.25, 0.25, 9.25]] {
            assert_eq!(bounce(&scene, pos, [1.0, 0.5, 2.0]), [0.5, 0.25, -1.0]);
        }
    }

    #[test]
    fn bounce_uses_the_grid_of_the_surface() {
        use glam::{DQuat, DVec3, IVec3};
        // The same floor as a wall: rotated, scaled and off the integer grid.
        let mut scene = roxlap_scene::Scene::new();
        let id = scene.add_grid(roxlap_scene::GridTransform {
            origin: DVec3::new(0.4, 0.0, 0.0),
            rotation: DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
            voxel_world_size: 0.25,
        });
        scene.grid_mut(id).unwrap().set_rect(
            IVec3::new(-16, -16, 10),
            IVec3::new(16, 16, 12),
            Some(roxlap_formats::VoxColor(0x80FF_FFFF)),
        );
        // The grid's +z is the world's +x, so the wall starts at x = 2.9.
        let vel = bounce(&scene, [2.7, 0.1, 0.1], [1.0, 0.25, -0.5]);
        let want = Vec3::new(-0.5, 0.125, -0.25);
        assert!(Vec3::from_array(vel).distance(want) < 1e-6, "{vel:?}");
    }

    #[test]
    fn strong_drag_stops_a_particle_but_never_turns_it_back() {
        let mut sys = ParticleSystem::new(85);
        sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Burst(1),
            velocity: VelocityDef {
                base: [8.0, 0.0, 0.0],
                ..Default::default()
            },
            drag: 100.0,
            ..base_def()
        });
        sys.update(0.0);
        assert_eq!(sys.particles()[0].vel, [8.0, 0.0, 0.0]);
        sys.update(0.1);
        assert_eq!(sys.particles()[0].vel, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn carve_debris_samples_colours_and_carves() {
        use glam::{DVec3, IVec3};
        // A dedicated slab in one recognisable colour.
        let mut scene = roxlap_scene::Scene::new();
        let grid = scene.add_grid(roxlap_scene::GridTransform::at(DVec3::ZERO));
        scene.grid_mut(grid).expect("grid").set_rect(
            IVec3::new(-8, -8, 10),
            IVec3::new(8, 8, 12),
            Some(roxlap_formats::VoxColor(0x80_12_34_56)),
        );
        let mut sys = ParticleSystem::new(40);
        let centre = IVec3::new(0, 0, 11);
        let spawned = sys.carve_debris(
            &mut scene,
            grid,
            centre,
            2,
            4.0..6.0,
            &ParticleEmitterDef {
                lifetime: 100.0..100.0,
                ..base_def()
            },
        );
        assert!(spawned > 0);
        assert_eq!(sys.particle_count() as u32, spawned);
        // Every debris particle wears the sampled voxel colour.
        for p in sys.particles() {
            assert_eq!(p.tint, Rgb(0x0012_3456), "tint is the voxel colour");
        }
        // The ball is actually gone from the grid.
        let g = scene.grid_mut(grid).expect("grid");
        assert!(g.voxel_color(centre).is_none());
        // Radial kick: particles off-centre move away from the centre.
        for p in sys.particles() {
            let d = [p.pos[0] - 0.5, p.pos[1] - 0.5, p.pos[2] - 11.5];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 > 0.5 {
                let dot = d[0] * p.vel[0] + d[1] * p.vel[1] + d[2] * p.vel[2];
                assert!(dot > 0.0, "debris flies outward: {d:?} vs {:?}", p.vel);
            }
        }
        // The transient emitter retired; it drains with its debris.
        assert_eq!(sys.emitter_count(), 0);
        sys.update(200.0);
        assert_eq!(sys.particle_count(), 0);
        assert!(sys.emitters.iter().all(Option::is_none));
    }

    /// Debris of a scaled grid spawns where its voxels were in the
    /// world: `origin + rotation * (voxel centre * voxel_world_size)`.
    #[test]
    fn carve_debris_respects_grid_scale() {
        use glam::{DQuat, DVec3, IVec3};
        let transform = roxlap_scene::GridTransform {
            origin: DVec3::new(100.0, -50.0, 20.0),
            rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            voxel_world_size: 0.25,
        };
        let mut scene = roxlap_scene::Scene::new();
        let grid = scene.add_grid(transform);
        // One solid voxel, so there is exactly one spawn site.
        let voxel = IVec3::new(10, 4, 40);
        scene
            .grid_mut(grid)
            .expect("grid")
            .set_voxel(voxel, Some(roxlap_formats::VoxColor(0x80_12_34_56)));
        let mut sys = ParticleSystem::new(4);
        let spawned = sys.carve_debris(&mut scene, grid, voxel, 0, 1.0..1.0, &base_def());
        assert_eq!(spawned, 1);
        // Voxel centre (10.5, 4.5, 40.5), scaled, turned 90° about z, offset.
        let want = [100.0 - 1.125, -50.0 + 2.625, 20.0 + 10.125];
        let got = sys.particles()[0].pos;
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-4, "debris at {got:?}, voxel at {want:?}");
        }
    }

    /// Far from the origin, neighbouring small voxels round to the
    /// same `f32` position; the kick must still point outward.
    #[test]
    fn carve_debris_kicks_outward_far_from_origin() {
        use glam::{DQuat, DVec3, IVec3};
        let mut scene = roxlap_scene::Scene::new();
        let grid = scene.add_grid(roxlap_scene::GridTransform {
            origin: DVec3::new(200_000.0, 0.0, 0.0),
            rotation: DQuat::IDENTITY,
            voxel_world_size: 0.01,
        });
        // Only the +X neighbour of the carve centre is solid.
        let voxel = IVec3::new(3, 0, 0);
        scene.grid_mut(grid).expect("grid").set_rect(
            voxel,
            voxel,
            Some(roxlap_formats::VoxColor(0x80_12_34_56)),
        );
        let mut sys = ParticleSystem::new(4);
        let spawned = sys.carve_debris(
            &mut scene,
            grid,
            IVec3::new(2, 0, 0),
            1,
            1.0..1.0,
            &base_def(),
        );
        assert_eq!(spawned, 1);
        assert_eq!(sys.particles()[0].vel, [1.0, 0.0, 0.0]);
    }

    /// DT.3 — `carve_debris` is byte-compatible with its factored
    /// halves: manually sampling the sphere (the same z, y, x order),
    /// carving, and calling `voxel_debris` yields **bit-identical**
    /// particles from same-seed systems (the RNG is consumed in the
    /// same order) — the regression the refactor is gated on.
    #[test]
    fn carve_debris_equals_sample_plus_voxel_debris() {
        use glam::{DVec3, IVec3};
        let build = || {
            let mut scene = roxlap_scene::Scene::new();
            let grid = scene.add_grid(roxlap_scene::GridTransform::at(DVec3::ZERO));
            scene.grid_mut(grid).expect("grid").set_rect(
                IVec3::new(-8, -8, 10),
                IVec3::new(8, 8, 12),
                Some(roxlap_formats::VoxColor(0x80_12_34_56)),
            );
            (scene, grid)
        };
        let def = ParticleEmitterDef {
            lifetime: 1.0..3.0,
            spin: -2.0..2.0,
            velocity: VelocityDef {
                spread: 3.0,
                ..VelocityDef::default()
            },
            ..base_def()
        };
        let centre = IVec3::new(0, 0, 11);

        let (mut scene_a, grid_a) = build();
        let mut a = ParticleSystem::new(77);
        let na = a.carve_debris(&mut scene_a, grid_a, centre, 2, 4.0..6.0, &def);

        let (mut scene_b, grid_b) = build();
        let mut b = ParticleSystem::new(77);
        let g = scene_b.grid_mut(grid_b).expect("grid");
        let mut sites = Vec::new();
        let r = 2i32;
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    if x * x + y * y + z * z > r * r {
                        continue;
                    }
                    let v = centre + IVec3::new(x, y, z);
                    if let Some(col) = g.voxel_color(v) {
                        let w = v.as_dvec3() + DVec3::splat(0.5); // identity transform
                        sites.push(([w.x as f32, w.y as f32, w.z as f32], col.rgb_part()));
                    }
                }
            }
        }
        g.set_sphere(centre, 2, None);
        let cw = centre.as_dvec3() + DVec3::splat(0.5);
        let nb = b.voxel_debris(
            &sites,
            [cw.x as f32, cw.y as f32, cw.z as f32],
            4.0..6.0,
            &def,
        );

        assert_eq!(na, nb, "same debris count");
        assert!(na > 0);
        for (pa, pb) in a.particles().iter().zip(b.particles()) {
            assert_eq!(pa.pos, pb.pos);
            assert_eq!(pa.vel, pb.vel);
            assert_eq!(pa.tint, pb.tint);
            assert_eq!(pa.lifetime, pb.lifetime);
            assert_eq!(pa.spin_rate, pb.spin_rate);
        }
    }

    #[test]
    fn carve_debris_caps_big_carves_and_respects_budget() {
        use glam::IVec3;
        let mut scene = scene_with_floor();
        let grid = scene.grids().next().expect("one grid").0;
        let mut sys = ParticleSystem::new(41);
        // Radius 6 ball in a 3-thick slab ≫ the cap.
        let spawned = sys.carve_debris(
            &mut scene,
            grid,
            IVec3::new(0, 0, 11),
            6,
            1.0..2.0,
            &ParticleEmitterDef {
                lifetime: 100.0..100.0,
                ..base_def()
            },
        );
        assert!(spawned as usize <= CARVE_DEBRIS_CAP);
        assert!(
            spawned as usize > CARVE_DEBRIS_CAP / 2,
            "stride fills near the cap"
        );

        // A lowered per-system cap throttles the same carve.
        let mut low = ParticleSystem::new(44);
        low.set_carve_debris_cap(16);
        let mut scene3 = scene_with_floor();
        let spawned = low.carve_debris(
            &mut scene3,
            grid,
            IVec3::new(0, 0, 11),
            6,
            1.0..2.0,
            &ParticleEmitterDef {
                lifetime: 100.0..100.0,
                ..base_def()
            },
        );
        assert!(spawned <= 16, "tuned cap respected: {spawned}");
        assert!(spawned >= 8, "stride still fills near the tuned cap");

        // Pool budget on top: a tiny pool drops the rest, counted.
        let mut tiny = ParticleSystem::new(42);
        tiny.set_max_particles(5);
        let mut scene2 = scene_with_floor();
        let spawned = tiny.carve_debris(
            &mut scene2,
            grid,
            IVec3::new(10, 10, 11),
            4,
            1.0..2.0,
            &ParticleEmitterDef {
                lifetime: 100.0..100.0,
                ..base_def()
            },
        );
        assert_eq!(spawned, 5);
        assert!(tiny.dropped_spawns() > 0);
    }

    #[test]
    fn carve_debris_tint_end_lerps_from_voxel_colour() {
        use glam::IVec3;
        let mut scene = scene_with_floor();
        let grid = scene.grids().next().expect("one grid").0;
        let mut sys = ParticleSystem::new(43);
        sys.carve_debris(
            &mut scene,
            grid,
            IVec3::new(0, 0, 11),
            1,
            0.0..0.0,
            &ParticleEmitterDef {
                lifetime: 1.0..1.0,
                tint_end: Some(Rgb(0x0000_0000)),
                ..base_def()
            },
        );
        assert!(sys.particle_count() > 0);
        sys.update(0.5);
        // Slab colour 0x00FF_FFFF darkening toward black: mid ≈ 127.
        for p in sys.particles() {
            let r = (p.tint.0 >> 16) & 0xff;
            assert!(
                (120..=135).contains(&r),
                "lerp starts at the voxel colour, not def.tint: {:#08x}",
                p.tint.0
            );
        }
    }

    #[test]
    fn stress_10k_particles_simulate_and_sync() {
        let mut sys = ParticleSystem::new(50);
        sys.set_max_particles(10_000);
        let em = sys.add_emitter(ParticleEmitterDef {
            // Short life ⇒ the u8 fade actually steps every frame (a
            // 100 s life would quantise alpha to one write per ~12
            // frames); 2 s > the 30 simulated frames, so none die.
            lifetime: 2.0..2.0,
            velocity: VelocityDef {
                spread: 10.0,
                ..VelocityDef::default()
            },
            // Fade the whole life ⇒ alpha changes (and syncs) every frame.
            fade_in_frac: 0.5,
            fade_out_frac: 0.5,
            spin: -3.0..3.0,
            scale_end: Some(2.0),
            tint_end: Some(Rgb(0x0000_0000)),
            gravity: [0.0, 0.0, 5.0],
            ..base_def()
        });
        assert_eq!(sys.burst(em, 10_000), 10_000);
        let mut f = Mock::default();
        for _ in 0..30 {
            sys.update(1.0 / 60.0);
            sys.sync_with(&mut f);
        }
        assert_eq!(sys.particle_count(), 10_000);
        assert_eq!(f.spawns.len(), 10_000);
        // Every later frame batch-moves all 10k and rewrites the
        // churning alpha/tint per instance.
        assert_eq!(*f.batch_sizes.last().expect("batches ran"), 10_000);
        assert!(f.alphas.len() > 100_000, "alpha churns every frame");
    }

    /// Manual perf probe (release): `cargo test -p roxlap-render
    /// --release stress_10k_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "manual perf probe — prints timings, asserts nothing"]
    fn stress_10k_probe() {
        let mut sys = ParticleSystem::new(51);
        sys.set_max_particles(10_000);
        let em = sys.add_emitter(ParticleEmitterDef {
            // 8 s life: the fade steps ~every frame across the 200
            // timed frames (worst-case alpha churn) and nothing dies.
            lifetime: 8.0..8.0,
            velocity: VelocityDef {
                spread: 10.0,
                ..VelocityDef::default()
            },
            fade_in_frac: 0.5,
            fade_out_frac: 0.5,
            spin: -3.0..3.0,
            scale_end: Some(2.0),
            tint_end: Some(Rgb(0x0000_0000)),
            ..base_def()
        });
        sys.burst(em, 10_000);
        let mut f = Mock::default();
        sys.sync_with(&mut f); // spawn frame excluded from timing
        let t0 = std::time::Instant::now();
        const FRAMES: u32 = 200;
        for _ in 0..FRAMES {
            sys.update(1.0 / 60.0);
            sys.sync_with(&mut f);
        }
        let per_frame = t0.elapsed() / FRAMES;
        eprintln!("10k particles: {per_frame:?}/frame (update + sync w/ alpha+tint churn)");
    }

    #[test]
    fn moved_emitter_spawns_at_new_pos() {
        let mut sys = ParticleSystem::new(8);
        let em = sys.add_emitter(base_def());
        assert!(sys.set_emitter_pos(em, [5.0, 6.0, 7.0]));
        sys.burst(em, 1);
        assert_eq!(sys.particles()[0].pos, [5.0, 6.0, 7.0]);
    }
}
