//! Character controller (stage CC.1 — see
//! `docs/porting/PORTING-CONTROLLER.md`).
//!
//! A walking body over a [`Scene`]: substepped per-axis
//! move-and-slide against the [`crate::collide`] probe, gravity,
//! jumping, ground / head-bump detection — and swimming (stage WT.1):
//! a `Walk`-mode body submerged past
//! [`CharacterDef::swim_enter_frac`] of its height in a
//! [`crate::WaterVolume`] enters the swim state automatically
//! (buoyancy, vertical drag, `jump` strokes up / `sink` strokes down,
//! a jump with the head above water breaches). Not to be confused with
//! `.rkc` characters (`roxlap-formats`' animated-model container) —
//! this is what you *stand on the ground* with; a `.rkc` character is
//! what you *draw* (CC.4 connects the two).
//!
//! Conventions (get the signs wrong and everything compiles and
//! "works" upside down): **+z is DOWN**, so gravity is *positive* z,
//! a jump impulse is *negative* z, the body's feet are its
//! largest-z end and its head is at `feet.z - height`. Positions and
//! velocities are f64 world space, matching the camera and
//! [`crate::GridTransform`].
//!
//! Movement is deterministic — pure f64, no RNG, a fixed substep
//! rule — so trajectories are unit-testable: same scene + same input
//! sequence = identical path.

use glam::DVec3;

use crate::Scene;
use crate::collide::{Solidity, box_overlaps_solid};

/// Collision skin: contact rests this far off the blocking plane so
/// the next probe of the resting pose stays clear.
const SKIN: f64 = 1e-3;

/// Hard cap on substeps per `walk` call — an anti-hang guard, far
/// above any sane displacement (at the default radius this is ~4000
/// voxels per call). Past it the displacement is truncated to keep
/// the no-tunnel guarantee rather than probing less often.
const MAX_SUBSTEPS: u32 = 10_000;

/// Construction-time parameters of a [`CharacterBody`]. Distances in
/// voxels (= world units), times in seconds.
#[derive(Debug, Clone, Copy)]
pub struct CharacterDef {
    /// Half-extent of the collision box in x and y.
    pub radius: f64,
    /// Feet → head extent. The body occupies
    /// `z ∈ [feet.z - height, feet.z]` (+z is down).
    pub height: f64,
    /// Feet → eye distance for [`CharacterBody::eye_pos`] (the
    /// camera anchor), along the same up-is-−z axis.
    pub eye_height: f64,
    /// Gravity acceleration, **positive** (+z is down).
    pub gravity: f64,
    /// Initial upward speed of a jump, applied as **negative** z
    /// velocity.
    pub jump_speed: f64,
    /// Terminal fall speed (+z velocity cap). Besides realism, this
    /// bounds the per-frame probe cost: substeps scale with
    /// displacement, so an unbounded fall gets linearly more
    /// expensive the longer it lasts (the CC.5 stress probe caught
    /// exactly that).
    pub max_fall_speed: f64,
    /// Target horizontal speed while walking.
    pub walk_speed: f64,
    /// How fast the horizontal velocity approaches the wish
    /// direction on the ground, in speed units per second. Also the
    /// stopping (friction) rate — with no input the target is zero.
    pub accel_ground: f64,
    /// Same, airborne — low, so jumps keep their momentum but retain
    /// a little steering.
    pub accel_air: f64,
    /// Auto-step height: a grounded body blocked horizontally climbs
    /// ledges up to this many voxels tall, if the lifted body fits
    /// and finds ground on the far side. `1.05` clears 1-voxel
    /// stairs; set `0.0` to disable.
    pub step_up: f64,
    /// Grace window after walking off an edge during which a jump
    /// still fires (seconds) — "coyote time".
    pub coyote_time: f64,
    /// How long a jump pressed in mid-air stays queued and fires on
    /// landing (seconds).
    pub jump_buffer: f64,
    /// Target speed in [`MoveMode::Fly`] / [`MoveMode::Noclip`],
    /// where the full 3D `wish` steers.
    pub fly_speed: f64,
    /// Acceleration toward the wish in the fly modes. The default
    /// `f64::INFINITY` means instant start/stop — a fly camera, not
    /// a body with inertia (the demos' classic feel); set a finite
    /// rate for drifty flight.
    pub fly_accel: f64,
    /// What counts as solid (bedrock-placeholder policy — must match
    /// how the host *renders* the world; see
    /// [`Solidity::bedrock_blocks`]).
    pub solidity: Solidity,
    /// WT.1 — upward acceleration at FULL submersion, **positive**
    /// (applied toward −z, fighting `gravity`). With no stroke input
    /// the body settles where `gravity == buoyancy · fraction`; the
    /// defaults (24 / 32) float it at 75% submerged — head above the
    /// surface.
    pub buoyancy: f64,
    /// WT.1 — vertical velocity damping in water, per second
    /// (exponential). Caps stroke/fall speeds under water and kills
    /// the surface bob; higher = thicker water.
    pub water_drag: f64,
    /// WT.1 — target horizontal speed while swimming.
    pub swim_speed: f64,
    /// WT.1 — acceleration while swimming: the horizontal approach
    /// rate AND the vertical stroke strength (`jump` up / `sink`
    /// down).
    pub swim_accel: f64,
    /// WT.1 — the swim state ENGAGES at this submerged fraction of
    /// the body height. The default `0.6` deliberately lets the
    /// default 1.8-body WADE through minimal authored water (one
    /// voxel over the floor = fraction ≈ 0.56): a decorative puddle
    /// must not swap walking for swimming.
    pub swim_enter_frac: f64,
    /// …and RELEASES below this one. The gap is deliberate hysteresis:
    /// a bobbing body at the waterline must not flicker between
    /// swimming and walking (`enter > exit`). The EFFECTIVE release
    /// threshold is additionally clamped below the no-stroke bobbing
    /// equilibrium (`gravity / buoyancy`) at runtime, so a very
    /// buoyant "cork" tuning can't limit-cycle at the waterline.
    pub swim_exit_frac: f64,
}

impl Default for CharacterDef {
    fn default() -> Self {
        Self {
            radius: 0.4,
            height: 1.8,
            eye_height: 1.62,
            gravity: 24.0,
            jump_speed: 9.0,
            max_fall_speed: 60.0,
            walk_speed: 6.0,
            accel_ground: 40.0,
            accel_air: 8.0,
            step_up: 1.05,
            coyote_time: 0.12,
            jump_buffer: 0.12,
            fly_speed: 12.0,
            fly_accel: f64::INFINITY,
            solidity: Solidity::default(),
            buoyancy: 32.0,
            water_drag: 3.0,
            swim_speed: 4.0,
            swim_accel: 20.0,
            swim_enter_frac: 0.6,
            swim_exit_frac: 0.35,
        }
    }
}

/// How [`CharacterBody::walk`] moves the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoveMode {
    /// Grounded movement: gravity, jumping, step-up, slide. The
    /// default.
    #[default]
    Walk,
    /// The demos' fly camera: no gravity, the full 3D `wish` steers
    /// at [`CharacterDef::fly_speed`], collision still slides.
    Fly,
    /// Fly without any collision probes.
    Noclip,
}

/// Per-frame input to [`CharacterBody::walk`].
#[derive(Debug, Clone, Copy, Default)]
pub struct WalkInput {
    /// Wish direction, world space. In [`MoveMode::Walk`] only x/y
    /// steer; the fly modes use all three components. Length is
    /// clamped to 1, so passing a raw WASD sum is fine — scale it
    /// *down* for analog part-speed input.
    pub wish: DVec3,
    /// Jump this frame. Fires when grounded or within the coyote
    /// window; otherwise it stays buffered for
    /// [`CharacterDef::jump_buffer`] seconds and fires on landing.
    /// While swimming (WT.1) it strokes the body UP instead — and a
    /// jump with the head already above the surface breaches into a
    /// normal jump.
    pub jump: bool,
    /// WT.1 — stroke DOWN while swimming (dive). Ignored on land and
    /// in the fly modes (they steer with the full 3D `wish`).
    pub sink: bool,
}

/// A walking body: feet-positioned collision box + velocity +
/// contact flags. Construct with [`CharacterBody::new`], place with
/// [`teleport`](Self::teleport), then call
/// [`walk`](Self::walk) once per frame.
#[derive(Debug, Clone, Copy)]
// Four bools, all genuinely independent contact/state flags (ground,
// head bump, swim, breach latch) — not an encoded state machine.
#[allow(clippy::struct_excessive_bools)]
pub struct CharacterBody {
    def: CharacterDef,
    mode: MoveMode,
    /// FEET position — the box is `pos ± radius` in x/y and
    /// `[pos.z - height, pos.z]` in z.
    pos: DVec3,
    vel: DVec3,
    on_ground: bool,
    hit_head: bool,
    /// Seconds since the body was last grounded (coyote window);
    /// `INFINITY` once a jump consumes it.
    since_grounded: f64,
    /// Seconds of buffered-jump validity left.
    jump_buffer_left: f64,
    /// WT.1 — the hysteretic swim state (see
    /// [`CharacterDef::swim_enter_frac`]). Only meaningful in
    /// [`MoveMode::Walk`]; the fly modes clear it.
    swimming: bool,
    /// WT.1 — breach one-shot: set when a breach jump fires, held
    /// until the jump input releases. Without it a HELD jump at the
    /// surface would re-impulse to full `-jump_speed` every frame
    /// (no ballistic decay — the body leaves any pool at jump speed
    /// and overshoots a normal jump's apex).
    breach_latched: bool,
}

impl CharacterBody {
    /// A body at the world origin with zero velocity — call
    /// [`teleport`](Self::teleport) before the first `walk`.
    #[must_use]
    pub fn new(def: CharacterDef) -> Self {
        Self {
            def,
            mode: MoveMode::Walk,
            pos: DVec3::ZERO,
            vel: DVec3::ZERO,
            on_ground: false,
            hit_head: false,
            since_grounded: f64::INFINITY,
            jump_buffer_left: 0.0,
            swimming: false,
            breach_latched: false,
        }
    }

    /// Current movement mode.
    #[must_use]
    pub fn mode(&self) -> MoveMode {
        self.mode
    }

    /// Switch movement mode. Velocity is kept — dropping out of
    /// `Fly` mid-air falls with whatever speed you had.
    pub fn set_mode(&mut self, mode: MoveMode) {
        self.mode = mode;
        // WT.1 — the fly modes ignore water. Clear the swim state
        // HERE, not just on the next walk(): a host polling
        // `is_swimming()` right after the switch (cutscene camera, no
        // walk() calls) must not see a stale underwater tint/lowpass.
        if mode != MoveMode::Walk {
            self.swimming = false;
            self.breach_latched = false;
        }
    }

    /// The construction parameters.
    #[must_use]
    pub fn def(&self) -> &CharacterDef {
        &self.def
    }

    /// Tune parameters at runtime — sprint (`walk_speed` /
    /// `fly_speed`), variable jump height, etc. Growing `radius` /
    /// `height` while standing in a tight spot can leave the body
    /// overlapping solid; the stuck-escape rule makes that
    /// recoverable rather than a jam.
    pub fn def_mut(&mut self) -> &mut CharacterDef {
        &mut self.def
    }

    /// Feet position, world space.
    #[must_use]
    pub fn pos(&self) -> DVec3 {
        self.pos
    }

    /// Eye position — the camera anchor: `eye_height` *above* the
    /// feet, i.e. toward −z.
    #[must_use]
    pub fn eye_pos(&self) -> DVec3 {
        self.pos - DVec3::new(0.0, 0.0, self.def.eye_height)
    }

    /// The top of the body.
    fn head_pos(&self) -> DVec3 {
        self.pos - DVec3::new(0.0, 0.0, self.def.height)
    }

    /// Current velocity, world units per second.
    #[must_use]
    pub fn vel(&self) -> DVec3 {
        self.vel
    }

    /// Overwrite the velocity — knockback, launch pads, spawn state.
    pub fn set_vel(&mut self, vel: DVec3) {
        self.vel = vel;
    }

    /// `true` while the feet rest on solid ground (skin probe below
    /// the feet, updated by [`walk`](Self::walk)).
    #[must_use]
    pub fn on_ground(&self) -> bool {
        self.on_ground
    }

    /// `true` if the head hit a ceiling during the last
    /// [`walk`](Self::walk).
    #[must_use]
    pub fn hit_head(&self) -> bool {
        self.hit_head
    }

    /// WT.1 — `true` while the body is in the swim state (submerged
    /// past [`CharacterDef::swim_enter_frac`], held until it falls
    /// below [`CharacterDef::swim_exit_frac`]). Updated by
    /// [`walk`](Self::walk); always `false` in the fly modes.
    #[must_use]
    pub fn is_swimming(&self) -> bool {
        self.swimming
    }

    /// WT.1 — fraction of the body height below a water surface,
    /// `0.0..=1.0`: the [`Scene::water_depth_at`] point depth at the
    /// FEET over [`CharacterDef::height`] (exact for the
    /// world-horizontal surfaces water is authored with —
    /// PORTING-WATER.md decision 1: there is deliberately no
    /// box-overlap query). This is the BODY-STATE number (it drives
    /// the swim state) — do NOT wire underwater tint/audio to it: at
    /// the default bobbing equilibrium it reads 0.75 while the head
    /// (and camera) are in the air. Use [`Self::eye_in_water`] for
    /// those.
    ///
    /// Continuity guard: feet just below an authored volume's BOTTOM
    /// face (a pool volume that stops short of the floor) read as
    /// fully submerged while the head is still in water — without
    /// this, the fraction would snap 0.55+ → 0.0 mid-dive and strobe
    /// the swim state faster than hysteresis can absorb. (Author
    /// volumes down to the floor anyway.)
    #[must_use]
    pub fn submerged_fraction(&self, scene: &Scene) -> f64 {
        if let Some((_, depth)) = scene.water_depth_at(self.pos) {
            return (depth / self.def.height).clamp(0.0, 1.0);
        }
        if scene.in_water(self.head_pos()) {
            1.0
        } else {
            0.0
        }
    }

    /// WT.1 — `true` while the EYE (the camera anchor,
    /// [`Self::eye_pos`]) is under a water surface. THE hook for the
    /// underwater feel — WT.2 tint, WT.3 listener lowpass: it flips
    /// exactly when the player's view goes under, unlike
    /// [`Self::submerged_fraction`] (feet-depth, 0.75 at the surface
    /// bob with a dry camera).
    #[must_use]
    pub fn eye_in_water(&self, scene: &Scene) -> bool {
        scene.in_water(self.eye_pos())
    }

    /// Reposition the feet, KEEPING velocity and contact state — for
    /// world-bounds clamps and moving-platform style corrections.
    /// For spawns and respawns use [`teleport`](Self::teleport).
    pub fn set_pos(&mut self, pos: DVec3) {
        self.pos = pos;
    }

    /// Hard-place the feet at `pos`, zeroing velocity and contact
    /// flags. No collision check — placing inside solid is allowed
    /// (the stuck-escape rule below makes it recoverable).
    pub fn teleport(&mut self, pos: DVec3) {
        *self = Self {
            pos,
            mode: self.mode,
            ..Self::new(self.def)
        };
    }

    /// Advance the body by `dt` seconds against `scene`. Behaviour
    /// follows the current [`MoveMode`]; everything below describes
    /// [`MoveMode::Walk`].
    ///
    /// Integration order: horizontal velocity approaches
    /// `wish · walk_speed` at the ground/air accel rate; gravity;
    /// jump if grounded; then the displacement is applied in
    /// substeps of at most `radius` per axis (the no-tunnel
    /// guarantee), each substep moving x, then y, then z, stopping
    /// in contact with whatever blocks and zeroing that
    /// velocity component on contact — unless a grounded horizontal
    /// block steps up a ledge ([`CharacterDef::step_up`]). +z contact
    /// grounds the body; −z contact is a head bump.
    ///
    /// **Stuck escape** (kept verbatim from the demos): if the body
    /// *starts* the frame overlapping solid — an edit carved under
    /// the player, a bake reclassified a column — the whole frame
    /// moves without collision so the player can escape rather than
    /// jam.
    ///
    /// A `dt` that is not finite and positive does nothing, and a
    /// non-finite `wish` counts as no input.
    pub fn walk(&mut self, scene: &Scene, dt: f64, mut input: WalkInput) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.hit_head = false;
        if !input.wish.is_finite() {
            input.wish = DVec3::ZERO;
        }
        match self.mode {
            MoveMode::Walk => self.walk_grounded(scene, dt, input),
            MoveMode::Fly => self.fly(scene, dt, input, true),
            MoveMode::Noclip => self.fly(scene, dt, input, false),
        }
    }

    fn walk_grounded(&mut self, scene: &Scene, dt: f64, input: WalkInput) {
        // -- WT.1: hysteretic swim state ----------------------------
        // A dry scene short-circuits in `water_depth_at` (no volumes),
        // so the pre-WT walk path runs unperturbed.
        let frac = self.submerged_fraction(scene);
        // BOTH thresholds are clamped around the no-stroke bobbing
        // equilibrium (gravity/buoyancy) so the resting point always
        // lies INSIDE the hysteresis band and the flag keeps tracking
        // the truth for extreme tunings: release below the
        // equilibrium (0.9× — a cork bobbing at 0.3 must not release
        // at swim_exit_frac = 0.35), engage no higher than just above
        // it (1.1× — a cork's bob never reaches the default 0.6).
        // The band alone can't prevent waterline strobing, though —
        // that is the passive-force continuity's job (see the
        // integration below). The default tuning (equilibrium 0.75)
        // leaves both knobs untouched: 0.9·0.75 > 0.35 and
        // 1.1·0.75 > 0.6.
        let equilibrium = if self.def.buoyancy > 0.0 {
            self.def.gravity / self.def.buoyancy
        } else {
            f64::INFINITY
        };
        let exit = self.def.swim_exit_frac.min(0.9 * equilibrium);
        let enter = self
            .def
            .swim_enter_frac
            .min(1.1 * equilibrium)
            .max(exit + 0.01);
        if self.swimming {
            if frac < exit {
                self.swimming = false;
            }
        } else if frac >= enter {
            self.swimming = true;
        }
        if self.swimming {
            self.swim(scene, dt, input, frac);
            return;
        }
        self.breach_latched = false; // walking re-arms the breach

        // -- integrate velocity ------------------------------------
        let accel = if self.on_ground {
            self.def.accel_ground
        } else {
            self.def.accel_air
        };
        self.steer_horizontal(input.wish, self.def.walk_speed, accel, dt);

        // WT.1 — the PASSIVE water forces (buoyancy + drag, both
        // scaled by the submerged fraction) apply in BOTH states; the
        // swim flag gates only the CONTROLS (strokes, speeds, coyote).
        // This continuity is load-bearing: if the walking body felt
        // dry gravity inside water, the force would jump by
        // `buoyancy · frac` at every engage/release crossing — a
        // relay oscillator whose hysteresis loop pumps energy each
        // cycle, so a buoyant body strobes swim → walk at the
        // waterline forever instead of settling (drag alone cannot
        // outrun the pump; measured before this fix). Besides
        // stability it is also the right feel — wading is floaty,
        // a splashing landing is cushioned. `frac == 0` reduces to
        // exactly the pre-WT integration (bit-identical, pinned).
        self.vel.z = (self.vel.z + (self.def.gravity - self.def.buoyancy * frac) * dt)
            .min(self.def.max_fall_speed);
        if frac > 0.0 {
            self.vel.z -= self.vel.z * (self.def.water_drag * frac * dt).min(1.0);
        }

        // -- jump: buffered press + coyote window ------------------
        if input.jump {
            self.jump_buffer_left = self.def.jump_buffer;
        }
        let can_jump = self.on_ground || self.since_grounded <= self.def.coyote_time;
        if self.jump_buffer_left > 0.0 && can_jump {
            self.vel.z = -self.def.jump_speed;
            self.jump_buffer_left = 0.0;
            // Consume the coyote window — no double jumps off it.
            self.since_grounded = f64::INFINITY;
            self.on_ground = false;
        }
        self.jump_buffer_left = (self.jump_buffer_left - dt).max(0.0);

        // -- move --------------------------------------------------
        if self.slide_move(scene, dt, true) {
            // Stuck escape ran: no contact state this frame (and no
            // coyote jumps off the inside of a wall).
            self.since_grounded = f64::INFINITY;
            return;
        }

        // -- ground flag + coyote clock ----------------------------
        self.on_ground = self.ground_probe(scene);
        if self.on_ground {
            self.since_grounded = 0.0;
        } else {
            self.since_grounded += dt;
        }
    }

    /// WT.1 — swimming: buoyancy scaled by the submerged fraction
    /// fights gravity (equilibrium bobbing at the surface), vertical
    /// drag caps every speed, `jump`/`sink` stroke up/down, and a
    /// jump with the head above the surface breaches into a real
    /// jump (one-shot — release the jump input to re-arm). Collision
    /// is the same slide as walking — pool walls and floor still
    /// block (step-up assists a grounded wade out).
    fn swim(&mut self, scene: &Scene, dt: f64, input: WalkInput, frac: f64) {
        // Horizontal: like walking, at swim speed/accel.
        self.steer_horizontal(input.wish, self.def.swim_speed, self.def.swim_accel, dt);

        // Breach FIRST (the stroke/drag it replaces would only be
        // overwritten): a jump with the head above the surface is a
        // real jump, not a stroke. ONE-SHOT via the latch — a held
        // jump must not re-impulse to full `-jump_speed` every frame
        // (the body would leave any pool at jump speed with no
        // ballistic decay and overshoot a normal jump's apex).
        let breach = input.jump && !self.breach_latched && !scene.in_water(self.head_pos());
        self.breach_latched = input.jump && (self.breach_latched || breach);
        if breach {
            self.vel.z = -self.def.jump_speed;
        } else {
            // Vertical (+z is DOWN): gravity pulls down (+), buoyancy
            // pushes up (−) in proportion to how much of the body is
            // under; a stroke adds on top. With no stroke the body
            // settles where gravity == buoyancy·frac — bobbing at the
            // surface, above the enter threshold at the defaults (and
            // the release threshold is clamped under the equilibrium
            // for any tuning — see `walk_grounded`).
            let stroke = f64::from(input.sink) - f64::from(input.jump);
            self.vel.z += (self.def.gravity - self.def.buoyancy * frac) * dt;
            self.vel.z += stroke * self.def.swim_accel * dt;
            // Exponential drag — the water is thick.
            self.vel.z -= self.vel.z * (self.def.water_drag * dt).min(1.0);
            // The dry terminal cap still binds: a legal weak-drag,
            // zero-buoyancy tuning must not sink faster than the walk
            // path is allowed to fall.
            self.vel.z = self.vel.z.min(self.def.max_fall_speed);
        }

        // Swimming neither grants coyote time nor buffers jumps
        // (jump means "stroke up" here; a press near the shore must
        // not fire a stale jump on landing).
        self.since_grounded = f64::INFINITY;
        self.jump_buffer_left = 0.0;

        if self.slide_move(scene, dt, true) {
            return; // stuck escape — no contact state this frame
        }
        self.on_ground = self.ground_probe(scene);
    }

    /// The walk/swim horizontal steer: clamp the wish's x/y to unit
    /// length, approach `wish · speed` at `accel` (also the friction
    /// rate — zero wish brakes).
    fn steer_horizontal(&mut self, wish: DVec3, speed: f64, accel: f64, dt: f64) {
        let wish = wish.truncate().clamp_length_max(1.0);
        let horizontal = move_toward(
            self.vel.truncate().extend(0.0),
            (wish * speed).extend(0.0),
            accel * dt,
        );
        self.vel.x = horizontal.x;
        self.vel.y = horizontal.y;
    }

    /// `Fly` / `Noclip`: the full 3D wish steers at `fly_speed`, no
    /// gravity, no jumping; `collide` picks slide-vs-ghost.
    fn fly(&mut self, scene: &Scene, dt: f64, input: WalkInput, collide: bool) {
        // WT.1 — the fly modes ignore water entirely.
        self.swimming = false;
        self.breach_latched = false;
        let wish = input.wish.clamp_length_max(1.0);
        self.vel = move_toward(self.vel, wish * self.def.fly_speed, self.def.fly_accel * dt);

        if collide {
            if !self.slide_move(scene, dt, false) {
                self.on_ground = self.ground_probe(scene);
            }
        } else {
            self.pos += self.vel * dt;
            self.on_ground = false;
        }
        self.since_grounded = f64::INFINITY;
        self.jump_buffer_left = 0.0;
    }

    /// The shared substepped per-axis mover; `step_up` enables the
    /// grounded auto-step retry on horizontal blocks. Returns `true`
    /// when the stuck-escape rule fired (the caller must not derive
    /// contact state from this frame).
    fn slide_move(&mut self, scene: &Scene, dt: f64, step_up: bool) -> bool {
        let mut disp = self.vel * dt;

        if self.blocked_at(scene, self.pos) {
            // Stuck escape: free move, no probes, flags cleared.
            self.pos += disp;
            self.on_ground = false;
            return true;
        }

        // At most half the box's width and its whole height, so that
        // consecutive poses leave no gap. The floor keeps a point-sized
        // body moving.
        let max_step = self.def.radius.min(self.def.height).clamp(0.01, 0.5);
        let longest = disp.abs().max_element();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let substeps = ((longest / max_step).ceil() as u32).clamp(1, MAX_SUBSTEPS);
        let max_disp = f64::from(MAX_SUBSTEPS) * max_step;
        if longest > max_disp {
            // Anti-hang truncation — keeps probes-per-cell dense.
            disp *= max_disp / longest;
        }
        let step = disp / f64::from(substeps);

        for _ in 0..substeps {
            for axis in 0..3 {
                if self.move_axis(scene, axis, step[axis]) {
                    if axis < 2
                        && step_up
                        && self.on_ground
                        && self.def.step_up > 0.0
                        && self.try_step_up(scene, axis, step[axis])
                    {
                        // Climbed the ledge — keep the velocity.
                        continue;
                    }
                    if axis == 2 && step.z < 0.0 {
                        self.hit_head = true;
                    }
                    self.vel[axis] = 0.0;
                }
            }
        }
        false
    }

    /// Auto-step (CC.2): lift by `step_up` (up = −z), redo the
    /// blocked horizontal move, then snap back down and require
    /// ground under the new spot. All-or-nothing: any stage failing
    /// reverts to the pre-step pose and the caller slides as usual.
    fn try_step_up(&mut self, scene: &Scene, axis: usize, delta: f64) -> bool {
        let saved = self.pos;

        let lifted = saved - DVec3::new(0.0, 0.0, self.def.step_up);
        if self.blocked_at(scene, lifted) {
            return false; // no headroom for the lifted body
        }
        let mut over = lifted;
        over[axis] += delta;
        if self.blocked_at(scene, over) {
            return false; // ledge taller than step_up (or a wall)
        }
        self.pos = over;

        // Snap down: must land within step_up, else it wasn't a
        // ledge (walking off into air is the normal fall path, not a
        // step). In moves of at most one voxel: `move_axis` clamps to
        // the plane the leading face crossed last, which is only the
        // surface when one plane was crossed, so a step_up above one
        // voxel would otherwise leave the body hovering over a lower
        // ledge.
        let mut left = self.def.step_up + SKIN;
        while left > 0.0 {
            let d = left.min(1.0);
            if self.move_axis(scene, 2, d) {
                return true;
            }
            left -= d;
        }
        self.pos = saved;
        false
    }

    /// Thin skin box just below the feet. After a landing clamp the
    /// feet rest SKIN off the surface plane, so a 2·SKIN deep probe
    /// reaches into the floor cell.
    fn ground_probe(&self, scene: &Scene) -> bool {
        let (bmin, bmax) = self.box_at(self.pos);
        box_overlaps_solid(
            scene,
            DVec3::new(bmin.x, bmin.y, bmax.z),
            DVec3::new(bmax.x, bmax.y, bmax.z + 2.0 * SKIN),
            self.def.solidity,
        )
    }

    /// Collision box corners for feet position `pos`.
    fn box_at(&self, pos: DVec3) -> (DVec3, DVec3) {
        let r = self.def.radius;
        (
            DVec3::new(pos.x - r, pos.y - r, pos.z - self.def.height),
            DVec3::new(pos.x + r, pos.y + r, pos.z),
        )
    }

    fn blocked_at(&self, scene: &Scene, pos: DVec3) -> bool {
        let (bmin, bmax) = self.box_at(pos);
        box_overlaps_solid(scene, bmin, bmax, self.def.solidity)
    }

    /// Move the feet along `axis` by `delta`. On a block, stop in contact:
    /// clear, but with something solid at most `2·SKIN` ahead, which is
    /// what [`Self::ground_probe`] reaches. Returns `true` if the axis was
    /// blocked.
    fn move_axis(&mut self, scene: &Scene, axis: usize, delta: f64) -> bool {
        if delta == 0.0 {
            return false;
        }
        let mut dir = DVec3::ZERO;
        dir[axis] = delta.signum();
        let start = self.pos;
        let blocked_after = |d: f64| self.blocked_at(scene, start + dir * d);
        if !blocked_after(delta.abs()) {
            self.pos[axis] += delta;
            return false;
        }

        // Most surfaces lie on whole world coordinates (unscaled grids at
        // whole positions): try `SKIN` off the cell plane that the leading
        // face crossed.
        let (box_min, box_max) = self.box_at(DVec3::ZERO);
        let clamped = if delta > 0.0 {
            let face = box_max[axis];
            (start[axis] + delta + face).floor() - SKIN - face
        } else {
            let face = box_min[axis];
            (start[axis] + delta + face).floor() + 1.0 + SKIN - face
        };
        // A body already closer than SKIN is moved back a little.
        let advance = (clamped - start[axis]) * dir[axis];
        if (-SKIN..=delta.abs()).contains(&advance)
            && !blocked_after(advance)
            && blocked_after(advance + 2.0 * SKIN)
        {
            self.pos[axis] = clamped;
            return true;
        }

        // Scaled, offset or rotated grid: close in on the surface.
        let (mut clear, mut blocked) = (0.0, delta.abs());
        while blocked - clear > SKIN {
            let mid = f64::midpoint(clear, blocked);
            if blocked_after(mid) {
                blocked = mid;
            } else {
                clear = mid;
            }
        }
        self.pos[axis] += dir[axis] * clear;
        true
    }
}

/// Move `from` toward `to` by at most `max_delta` (no overshoot, exact
/// arrival). Not glam's `move_towards`, which also jumps to `to` from
/// within `1e-4`, whatever `max_delta` is.
fn move_toward(from: DVec3, to: DVec3, max_delta: f64) -> DVec3 {
    let delta = to - from;
    let len = delta.length();
    if len <= max_delta || len < 1e-12 {
        to
    } else {
        from + delta * (max_delta / len)
    }
}

#[cfg(test)]
mod tests;
