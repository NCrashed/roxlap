//! Billboards with named states, view directions and their own clock.
use super::{BILLBOARD_UP, bb_norm, billboard_transform};
use crate::{
    BillboardActorId, BillboardLighting, BillboardMode, BillboardUp, Camera, DynSpriteTransform,
    LoopMode, Rgb, SceneRenderer, ShadowFlags, SpriteInstanceId, VoxelClipId,
    clips::{ClipClock, speed_to_q8},
};
use glam::{DVec3, Vec3};

/// One animation state of a [`BillboardActorDef`]: its name plus the clips
/// for each viewing direction. `dirs.len()` may be `1` (non-directional),
/// `8` (classic Doom rotations), or any `N` (uniform angular bins). Index 0
/// is the view-from-front (camera in the actor's facing direction),
/// increasing counter-clockwise.
pub struct ActorState {
    /// State name [`SceneRenderer::set_actor_state`] selects by
    /// (e.g. `"walk"`, `"attack"`). Owned since QE.7b, so actor
    /// definitions can come from data files (monster definitions
    /// loaded at runtime) without `Box::leak`.
    pub name: String,
    /// One clip per view direction, counter-clockwise from "facing the
    /// viewer" — 1 (billboard), 4, or 8 entries.
    pub dirs: Vec<VoxelClipId>,
}

/// Recipe for [`add_billboard_actor`](SceneRenderer::add_billboard_actor).
pub struct BillboardActorDef {
    /// Animation states (≥1, each with ≥1 directional clip). The first is
    /// the initial state.
    pub states: Vec<ActorState>,
    /// How the slab turns to face the camera (default [`BillboardMode::Cylindrical`]).
    pub mode: BillboardMode,
    /// Where the card's image vertical points, and the axis its directional
    /// sectors are measured about (BB.6; default [`BillboardUp::World`]).
    /// Change it live with [`SceneRenderer::set_actor_up`].
    pub up: BillboardUp,
    /// Shading-normal mode (BB.2b; default [`BillboardLighting::FaceNormal`]).
    pub lighting: BillboardLighting,
    /// Playback rate of the state animation (`1.0` = authored speed,
    /// negative = reverse). QE.7b — was Q8 fixed point (`speed_q8:
    /// 256`); migrate with `speed = speed_q8 as f32 / 256.0`.
    pub speed: f32,
    /// World units per slab voxel (`1.0` = classic 1:1). Applied to
    /// the instance basis every tick. Composes multiplicatively with
    /// the clip's own `voxel_world_size` (both backends honour both).
    pub scale: f32,
    /// Shadow participation for the actor's voxels.
    pub shadows: ShadowFlags,
}

impl Default for BillboardActorDef {
    fn default() -> Self {
        Self {
            states: Vec::new(),
            mode: BillboardMode::Cylindrical,
            up: BillboardUp::World,
            lighting: BillboardLighting::FaceNormal,
            speed: 1.0,
            scale: 1.0,
            shadows: ShadowFlags::default(),
        }
    }
}

/// Which way a [`BillboardActor`](SceneRenderer::add_billboard_actor) faces
/// — the reference the directional-sprite picker measures the camera's
/// bearing against (BB.6).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ActorFacing {
    /// World yaw in radians (the BB.4 spelling, and the default): `0` faces
    /// `+x`, increasing toward `+y`. Assumes the actor stands on a
    /// world-aligned floor.
    Yaw(f64),
    /// A **world-space direction vector**, projected into the actor's floor
    /// plane (the plane its [`BillboardUp`] axis is normal to).
    ///
    /// The spelling for an actor riding a moving body: hand over the body's
    /// nose in world space (its rotation applied to the local facing) and
    /// the sector is measured in the body's own frame. Composing a *yaw*
    /// instead would not survive a tilted rotation — rotate-then-flatten and
    /// flatten-then-rotate disagree, so the picked sprite drifts as the body
    /// turns.
    Dir([f32; 3]),
}

impl Default for ActorFacing {
    /// Yaw `0` — facing `+x` on a world-aligned floor.
    fn default() -> Self {
        Self::Yaw(0.0)
    }
}

/// A live directional billboard: one clip instance whose directional clip is
/// reselected by view angle and whose animation plays a named state.
pub(crate) struct BillboardActor {
    /// World units per slab voxel (from the def).
    scale: f32,
    inst: SpriteInstanceId,
    states: Vec<ActorState>,
    cur_state: usize,
    pos: [f32; 3],
    /// Which way the actor "faces"; the dir picker compares the camera's
    /// bearing against it, in the frame set by [`Self::up`].
    facing: ActorFacing,
    mode: BillboardMode,
    /// BB.6 — image vertical + the axis the directional sectors turn about.
    up: BillboardUp,
    clock: ClipClock,
    /// The directional clip currently shown, to avoid redundant clip swaps.
    showing: Option<VoxelClipId>,
    /// The def's playback rate, kept for state-switch clock rebuilds.
    speed: f32,
}

impl BillboardActor {
    /// This actor's slab transform for `camera`, scaled to world units.
    ///
    /// An actor poses itself from its OWN `mode` and `up`; it is not in the
    /// `billboards` list [`SceneRenderer::face_billboards_to`] walks. That
    /// is why [`SceneRenderer::set_actor_mode`] has to write this struct's
    /// field rather than route through
    /// [`set_billboard_mode`](SceneRenderer::set_billboard_mode), which
    /// would find no record and quietly change nothing.
    fn pose(&self, camera: &Camera) -> Option<DynSpriteTransform> {
        billboard_transform(self.pos, camera, self.mode, self.up).map(|mut xf| {
            for axis in [&mut xf.right, &mut xf.up, &mut xf.forward] {
                for c in axis.iter_mut() {
                    *c *= self.scale;
                }
            }
            xf
        })
    }

    /// Pick the directional clip index for a camera at `cam` (world). See
    /// [`dir_index`].
    fn pick_dir(&self, cam: [f64; 3]) -> usize {
        dir_index(
            self.pos,
            self.facing,
            actor_ground_axis(self.up),
            cam,
            self.states[self.cur_state].dirs.len(),
        )
    }
}

/// The axis an actor's directional sectors turn about (BB.6): its
/// [`BillboardUp::Axis`] when it has one, world up otherwise.
///
/// [`BillboardUp::Camera`] deliberately maps to **world** up: it is a
/// statement about the image's roll on screen, not about the floor the actor
/// stands on — binning sectors about the camera's own up would re-pick the
/// sprite as you pitch or roll the view. An actor on a moving deck wants
/// [`BillboardUp::Axis`], which does both.
fn actor_ground_axis(up: BillboardUp) -> [f32; 3] {
    match up {
        BillboardUp::World | BillboardUp::Camera => BILLBOARD_UP,
        BillboardUp::Axis(v) => bb_norm(v.into()).map_or(BILLBOARD_UP, |v| v.to_array()),
    }
}

/// Bin a camera's bearing (relative to an actor at `pos` facing `facing`,
/// standing on the floor `ground` is normal to) into one of `n`
/// viewing-direction sectors. Index 0 = viewed-from-front (camera in the
/// actor's facing direction), increasing counter-clockwise. `n <= 1` or a
/// camera directly above/below ⇒ 0.
///
/// `ground` must be **unit** — [`actor_ground_axis`] guarantees it.
fn dir_index(
    pos: [f32; 3],
    facing: ActorFacing,
    ground: [f32; 3],
    cam: [f64; 3],
    n: usize,
) -> usize {
    if n <= 1 {
        return 0;
    }
    let rel = match facing {
        // Fast path — a world-aligned floor and a yaw: the BB.4 expression,
        // unchanged (so every pre-BB.6 actor bins bit-for-bit as before).
        ActorFacing::Yaw(yaw) if ground == BILLBOARD_UP => {
            let flat = (DVec3::from_array(cam) - Vec3::from_array(pos).as_dvec3()).truncate();
            if flat.length_squared() < 1e-12 {
                return 0; // camera directly above/below → no horizontal bearing
            }
            (flat.y.atan2(flat.x) - yaw).rem_euclid(std::f64::consts::TAU)
        }
        // General frame: the signed angle from the facing to the camera,
        // both flattened into the actor's floor plane. Measured about
        // `-ground` (i.e. "down"), which is what makes the world case
        // above — where down is `+z` and the angle runs `+x` → `+y` — the
        // same convention.
        _ => {
            let u = Vec3::from_array(ground).as_dvec3();
            let f = match facing {
                ActorFacing::Yaw(yaw) => DVec3::new(yaw.cos(), yaw.sin(), 0.0),
                ActorFacing::Dir(d) => Vec3::from_array(d).as_dvec3(),
            };
            let t = DVec3::from_array(cam) - Vec3::from_array(pos).as_dvec3();
            let (fp, tp) = (f.reject_from_normalized(u), t.reject_from_normalized(u));
            if fp.length_squared() < 1e-12 || tp.length_squared() < 1e-12 {
                return 0; // camera on the up axis, or a facing along it
            }
            // sin·|fp||tp| = (fp × tp)·(−u), cos·|fp||tp| = fp·tp.
            let sin = -fp.cross(tp).dot(u);
            let cos = fp.dot(tp);
            sin.atan2(cos).rem_euclid(std::f64::consts::TAU)
        }
    };
    let sector = std::f64::consts::TAU / n as f64;
    (rel / sector).round() as usize % n
}

impl SceneRenderer {
    /// Register a high-level **directional billboard actor** (BB.4): the
    /// renderer owns one clip instance and, every
    /// [`update_billboard_actors`](Self::update_billboard_actors), picks the
    /// directional clip from the view angle, faces it to the camera, and
    /// advances its state animation. The convenience layer over
    /// [`add_billboard_instance`](Self::add_billboard_instance) +
    /// [`set_clip_instance_clip`](Self::set_clip_instance_clip) + the clip
    /// clock for Doom-style monsters.
    ///
    /// `pos` is the actor's world position; `facing_yaw` is the world yaw it
    /// faces (radians; the dir picker compares the camera's bearing to it).
    /// Returns `None` — spawning nothing — if `def` has no states / a
    /// state with no dirs, or the initial clip is stale (QE.1c;
    /// previously a silent sentinel id).
    pub fn add_billboard_actor(
        &mut self,
        def: BillboardActorDef,
        pos: [f32; 3],
        facing_yaw: f64,
    ) -> Option<BillboardActorId> {
        if def.states.iter().any(|s| s.dirs.is_empty()) {
            return None;
        }
        let clip = def.states.first()?.dirs[0];
        let inst = self.add_clip_instance_posed(clip, DynSpriteTransform::at(pos))?;
        self.set_sprite_instance_shadow_flags(inst, def.shadows);
        self.set_sprite_instance_lighting(inst, def.lighting);
        Some(self.actors.insert(BillboardActor {
            scale: def.scale,
            inst,
            states: def.states,
            cur_state: 0,
            pos,
            facing: ActorFacing::Yaw(facing_yaw),
            mode: def.mode,
            up: def.up,
            clock: self.clock_for_clip(clip, def.speed),
            showing: None,
            speed: def.speed,
        }))
    }

    /// Remove an actor and its clip instance. Returns `false` on a stale id.
    pub fn remove_billboard_actor(&mut self, id: BillboardActorId) -> bool {
        let Some(actor) = self.actors.remove(id) else {
            return false;
        };
        self.remove_sprite_instance(actor.inst);
        true
    }

    /// Drive every billboard actor by `dt` seconds (BB.4): for each, pick the
    /// directional clip from the camera bearing (swapping clips only on
    /// change), advance its state-animation clock, and face it to the camera.
    /// Call once per frame before `render` (the actor analogue of
    /// [`advance_voxel_clips`](Self::advance_voxel_clips) +
    /// [`face_billboards_to`](Self::face_billboards_to)). Actors whose
    /// instance was removed are pruned.
    pub fn update_billboard_actors(&mut self, camera: &Camera, dt: f64) {
        let mut actors = std::mem::take(&mut self.actors);
        actors.retain(|a| {
            if self.instances.index(a.inst).is_none() {
                return false;
            }
            let clip = a.states[a.cur_state].dirs[a.pick_dir(camera.pos)];
            let frame = a.clock.tick(dt);
            if a.showing != Some(clip) && self.set_clip_instance_clip(a.inst, clip) {
                a.showing = Some(clip);
            }
            // A new clip starts at frame 0, but a walk cycle should carry on
            // when the actor turns.
            self.set_clip_instance_frame(a.inst, frame);
            if let Some(xf) = a.pose(camera) {
                self.set_sprite_instance_transform(a.inst, xf);
            }
            true
        });
        self.actors = actors;
    }

    /// A clock at the start of `clip`, or one stuck at frame 0 if it's gone.
    fn clock_for_clip(&self, clip: VoxelClipId, speed: f32) -> ClipClock {
        let (durations, loop_mode) = self.clips.get(clip).map_or((&[][..], LoopMode::Loop), |c| {
            (&c.info.durations, c.info.loop_mode)
        });
        ClipClock::new(durations, loop_mode, speed_to_q8(speed), 0.0)
    }

    fn edit_actor(&mut self, id: BillboardActorId, edit: impl FnOnce(&mut BillboardActor)) -> bool {
        self.actors.get_mut(id).map(edit).is_some()
    }

    /// Call a sprite instance setter on the instance of an actor.
    fn with_actor_sprite(
        &mut self,
        id: BillboardActorId,
        set: impl FnOnce(&mut Self, SpriteInstanceId),
    ) -> bool {
        let inst = self.actors.get(id).map(|a| a.inst);
        inst.map(|inst| set(self, inst)).is_some()
    }

    /// Switch an actor to a named animation state, restarting its clock (the
    /// directional clip is reselected on the next
    /// [`update_billboard_actors`](Self::update_billboard_actors)). No-op on a
    /// stale id or an unknown state name.
    pub fn set_actor_state(&mut self, id: BillboardActorId, state: &str) -> bool {
        let Some(actor) = self.actors.get(id) else {
            return false;
        };
        let Some(index) = actor.states.iter().position(|s| s.name == state) else {
            return false;
        };
        let clock = self.clock_for_clip(actor.states[index].dirs[0], actor.speed);
        self.edit_actor(id, |a| {
            a.cur_state = index;
            a.clock = clock;
            a.showing = None; // pick a clip again in the next update
        })
    }

    /// Move/turn an actor on a world-aligned floor — the shorthand for
    /// [`set_actor_facing`](Self::set_actor_facing) with an
    /// [`ActorFacing::Yaw`]. Its orientation + directional clip update on the
    /// next [`update_billboard_actors`](Self::update_billboard_actors). No-op
    /// on a stale id.
    pub fn set_actor_transform(&mut self, id: BillboardActorId, pos: [f32; 3], facing_yaw: f64) {
        self.edit_actor(id, |a| {
            a.pos = pos;
            a.facing = ActorFacing::Yaw(facing_yaw);
        });
    }

    /// Turn an actor, in whatever frame it stands in (BB.6) — a world yaw,
    /// or a world-space direction for an actor riding a moving body.
    /// Returns `false` on a stale id.
    pub fn set_actor_facing(&mut self, id: BillboardActorId, facing: ActorFacing) -> bool {
        self.edit_actor(id, |a| a.facing = facing)
    }

    /// Change an actor's up axis at runtime (BB.6) — the per-actor
    /// counterpart to [`BillboardActorDef::up`]. Both the card's image
    /// vertical and the axis its directional sectors turn about. Returns
    /// `false` on a stale id.
    pub fn set_actor_up(&mut self, id: BillboardActorId, up: BillboardUp) -> bool {
        self.edit_actor(id, |a| a.up = up)
    }

    /// Position + facing + up axis in one call (BB.6) — the per-frame update
    /// for an actor riding a moving body, where all three change together:
    ///
    /// ```ignore
    /// // crew member standing on a tumbling ship's deck
    /// r.set_actor_pose(id, world_pos, ActorFacing::Dir(hull_rot * nose), BillboardUp::Axis(deck_up));
    /// ```
    ///
    /// Returns `false` on a stale id.
    pub fn set_actor_pose(
        &mut self,
        id: BillboardActorId,
        pos: [f32; 3],
        facing: ActorFacing,
        up: BillboardUp,
    ) -> bool {
        self.edit_actor(id, |a| {
            a.pos = pos;
            a.facing = facing;
            a.up = up;
        })
    }

    /// Change how an actor turns to face the camera at runtime (BB.7) — the
    /// per-actor counterpart to [`BillboardActorDef::mode`]. The setter a
    /// host needs to switch a scene between eye-facing and view-plane
    /// sprites without respawning every actor. Returns `false` on a stale
    /// id.
    ///
    /// Writes the actor's own `mode`, NOT
    /// [`set_billboard_mode`](Self::set_billboard_mode): an actor poses
    /// itself in [`update_billboard_actors`](Self::update_billboard_actors)
    /// from that field, and is not in the `billboards` list
    /// [`face_billboards_to`](Self::face_billboards_to) walks. Routing it
    /// through the instance setter compiles, finds no record, and silently
    /// does nothing.
    pub fn set_actor_mode(&mut self, id: BillboardActorId, mode: BillboardMode) -> bool {
        self.edit_actor(id, |a| a.mode = mode)
    }

    /// Change an actor's lighting mode at runtime (BB.2b) — the per-actor
    /// counterpart to [`BillboardActorDef::lighting`], routed to its clip
    /// instance via [`set_sprite_instance_lighting`](Self::set_sprite_instance_lighting).
    /// Returns `false` on a stale id.
    pub fn set_actor_lighting(&mut self, id: BillboardActorId, mode: BillboardLighting) -> bool {
        self.with_actor_sprite(id, |r, inst| r.set_sprite_instance_lighting(inst, mode))
    }

    /// Tint an actor at runtime — the per-actor counterpart to
    /// [`set_sprite_instance_tint`](Self::set_sprite_instance_tint), routed to
    /// its clip instance. `tint` is an `0x00RR_GGBB` colour multiply
    /// (`0x00FF_FFFF` = white = no-op). Returns `false` on a stale id.
    pub fn set_actor_tint(&mut self, id: BillboardActorId, tint: Rgb) -> bool {
        self.with_actor_sprite(id, |r, inst| r.set_sprite_instance_tint(inst, tint))
    }

    /// Set an actor's voxel-material id at runtime — the per-actor
    /// counterpart to
    /// [`set_sprite_instance_material`](Self::set_sprite_instance_material),
    /// routed to its clip instance. `0` (the default) is opaque. Returns
    /// `false` on a stale id.
    ///
    /// With [`set_actor_alpha`](Self::set_actor_alpha), what an app needs to
    /// draw an actor as a **preview**: a translucent copy of a character
    /// standing where one would be placed. Tint cannot do it — tint is
    /// colour, and a solid figure in a different colour reads as a
    /// character that is already there.
    ///
    /// Survives the directional clip swaps
    /// [`update_billboard_actors`](Self::update_billboard_actors) makes as
    /// the camera turns: an actor keeps one clip instance for its life, and
    /// a swap retargets that instance rather than replacing it.
    pub fn set_actor_material(&mut self, id: BillboardActorId, material: u8) -> bool {
        self.with_actor_sprite(id, |r, inst| r.set_sprite_instance_material(inst, material))
    }

    /// Set an actor's per-instance alpha multiplier at runtime, `0..=255`
    /// (`255` = unscaled) — the per-actor counterpart to
    /// [`set_sprite_instance_alpha`](Self::set_sprite_instance_alpha),
    /// routed to its clip instance. Returns `false` on a stale id.
    ///
    /// Scales the **material's** opacity, so it does nothing on an actor
    /// still wearing the opaque default: pair it with
    /// [`set_actor_material`](Self::set_actor_material) and a material
    /// declared `AlphaBlend`.
    pub fn set_actor_alpha(&mut self, id: BillboardActorId, alpha_mul: u8) -> bool {
        self.with_actor_sprite(id, |r, inst| r.set_sprite_instance_alpha(inst, alpha_mul))
    }

    /// Toggle an actor's shadow participation at runtime — the per-actor
    /// counterpart to
    /// [`set_sprite_instance_shadow_flags`](Self::set_sprite_instance_shadow_flags),
    /// routed to its clip instance. Returns `false` on a stale id.
    ///
    /// The third setter a preview needs. An actor that is not there yet must
    /// not darken the ground under it, or the preview reads as a character
    /// already standing on it -- which is the one thing it is not.
    pub fn set_actor_shadow_flags(&mut self, id: BillboardActorId, shadows: ShadowFlags) -> bool {
        self.with_actor_sprite(id, |r, inst| {
            r.set_sprite_instance_shadow_flags(inst, shadows);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{billboard::tests::*, handles::SlotHandle};

    #[test]
    fn dir_index_bins_view_angle_front_ccw() {
        let o = [0.0, 0.0, 0.0];
        let w = BILLBOARD_UP; // world-aligned floor
        let yaw = ActorFacing::Yaw;
        // N == 1 (non-directional) is always 0, regardless of camera.
        assert_eq!(dir_index(o, yaw(0.0), w, [5.0, 3.0, 0.0], 1), 0);
        // 8-way, actor facing +x (yaw 0). Camera in front (+x) = front = 0.
        assert_eq!(dir_index(o, yaw(0.0), w, [10.0, 0.0, 0.0], 8), 0);
        // Camera at +y (90° CCW from facing) → sector 2 (90° / 45°).
        assert_eq!(dir_index(o, yaw(0.0), w, [0.0, 10.0, 0.0], 8), 2);
        // Camera behind (−x, 180°) → sector 4.
        assert_eq!(dir_index(o, yaw(0.0), w, [-10.0, 0.0, 0.0], 8), 4);
        // Camera at −y (270°) → sector 6.
        assert_eq!(dir_index(o, yaw(0.0), w, [0.0, -10.0, 0.0], 8), 6);
        // Rotating the actor's facing rotates the picked sector: facing +y
        // (yaw 90°), camera at +y is now "front" → 0.
        let fy = std::f64::consts::FRAC_PI_2;
        assert_eq!(dir_index(o, yaw(fy), w, [0.0, 10.0, 0.0], 8), 0);
        // Camera straight overhead (no horizontal bearing) → 0.
        assert_eq!(dir_index(o, yaw(0.0), w, [0.0, 0.0, -10.0], 8), 0);
        // 4-way still bins front/left/back/right.
        assert_eq!(dir_index(o, yaw(0.0), w, [10.0, 0.0, 0.0], 4), 0);
        assert_eq!(dir_index(o, yaw(0.0), w, [0.0, 10.0, 0.0], 4), 1);
    }

    /// The bug the two tests above did not catch, because they exercised
    /// the maths and not the wiring.
    ///
    /// `set_actor_mode` first routed through `set_billboard_mode`, which
    /// searches the `billboards` list — and an actor is not in it. The call
    /// compiled, found nothing, returned, and the sprites never changed.
    /// So this asserts what an actor actually poses itself from.
    #[test]
    fn an_actor_poses_from_its_own_mode() {
        let cam = Camera::from_yaw_pitch([100.0, 0.0, 0.0], std::f64::consts::PI, 0.0);
        let mut actor = BillboardActor {
            scale: 1.0,
            inst: SpriteInstanceId::mint(0, 0),
            states: vec![ActorState {
                name: "idle".to_string(),
                dirs: Vec::new(),
            }],
            cur_state: 0,
            // Well off-axis, where the two models disagree at all.
            pos: [0.0, 100.0, 0.0],
            facing: ActorFacing::Yaw(0.0),
            mode: BillboardMode::Cylindrical,
            up: BillboardUp::World,
            clock: ClipClock::new(&[], LoopMode::Loop, 256, 0.0),
            showing: None,
            speed: 1.0,
        };

        let eye = actor.pose(&cam).expect("non-degenerate");
        actor.mode = BillboardMode::CylindricalViewPlane;
        let flat = actor.pose(&cam).expect("non-degenerate");
        assert!(
            !close(eye.up, flat.up),
            "the mode field has to reach the pose: {:?} vs {:?}",
            eye.up,
            flat.up,
        );

        // And it is the view-plane answer, not merely a different one.
        let view = to_f32([-cam.forward[0], -cam.forward[1], -cam.forward[2]]);
        assert!(close(flat.up, view));
    }

    #[test]
    fn actor_ground_axis_follows_only_an_explicit_axis() {
        // Camera-up is about the image's roll on screen, not the floor the
        // actor stands on: its sectors stay world-framed.
        assert_eq!(actor_ground_axis(BillboardUp::World), BILLBOARD_UP);
        assert_eq!(actor_ground_axis(BillboardUp::Camera), BILLBOARD_UP);
        assert_eq!(
            actor_ground_axis(BillboardUp::Axis([0.0, 0.0, -2.0])),
            BILLBOARD_UP,
            "normalized"
        );
        assert_eq!(
            actor_ground_axis(BillboardUp::Axis([0.0, 0.0, 0.0])),
            BILLBOARD_UP,
            "degenerate axis falls back"
        );
    }

    #[test]
    fn dir_index_dir_facing_matches_yaw_on_a_world_floor() {
        // The two spellings agree wherever both are meaningful (so moving a
        // world-floor actor onto `ActorFacing::Dir` changes nothing).
        let o = [0.0, 0.0, 0.0];
        for k in 0..24 {
            // Off the sector boundaries: the two paths are different
            // floating-point expressions, so a bearing landing exactly on a
            // `round()` tie is free to fall either way.
            let a = (f64::from(k) + 0.37) * std::f64::consts::TAU / 24.0;
            let cam = [30.0 * a.cos(), 30.0 * a.sin(), -4.0];
            for fk in 0..7 {
                let f = f64::from(fk) * 0.7;
                let by_yaw = dir_index(o, ActorFacing::Yaw(f), BILLBOARD_UP, cam, 8);
                let dir = to_f32([f.cos(), f.sin(), 0.0]);
                let by_dir = dir_index(o, ActorFacing::Dir(dir), BILLBOARD_UP, cam, 8);
                assert_eq!(by_yaw, by_dir, "yaw {f} vs dir at camera angle {a}");
            }
        }
    }

    #[test]
    fn dir_index_measures_the_bearing_in_the_actors_own_frame() {
        // The whole configuration — floor, facing, camera — rotated about a
        // TILTED axis (the ship's tumble). The sector must be invariant:
        // an actor standing still on a turning deck must not appear to spin.
        let axis = [0.6, 0.0, 1.0];
        let ang = 1.4;
        let up = to_f32(rot([0.0, 0.0, -1.0], axis, ang));
        let facing = to_f32(rot([1.0, 0.0, 0.0], axis, ang));
        let mut framed = Vec::new();
        let mut naive = Vec::new();
        for k in 0..64 {
            // Off the sector boundaries (see the note in the sibling test):
            // a tie is free to fall either way.
            let a = (f64::from(k) + 0.37) * std::f64::consts::TAU / 64.0;
            let flat = [30.0 * a.cos(), 30.0 * a.sin(), -6.0];
            let world = dir_index([0.0; 3], ActorFacing::Yaw(0.0), BILLBOARD_UP, flat, 8);
            // Same camera, seen in the rotated frame.
            let cam = rot(flat, axis, ang);
            framed.push((
                world,
                dir_index([0.0; 3], ActorFacing::Dir(facing), up, cam, 8),
            ));
            // What a consumer gets by composing a *world yaw* instead:
            // rotate-then-flatten ≠ flatten-then-rotate under a tilt.
            let yaw = f64::from(facing[1]).atan2(f64::from(facing[0]));
            naive.push(dir_index(
                [0.0; 3],
                ActorFacing::Yaw(yaw),
                BILLBOARD_UP,
                cam,
                8,
            ));
        }
        for (world, framed) in &framed {
            assert_eq!(world, framed, "sector is invariant under the deck's turn");
        }
        let drifted = framed
            .iter()
            .zip(naive.iter())
            .filter(|((_, f), n)| f != *n)
            .count();
        assert!(
            drifted >= 2,
            "the world-yaw spelling is what drifts — that is the bug this fixes \
         (framed {framed:?} vs naive {naive:?})"
        );
    }
}
