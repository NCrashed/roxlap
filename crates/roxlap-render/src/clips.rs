//! Animated voxel clips: flipbooks with every frame registered as a model.
//! [`streaming`] keeps only one frame, and [`players`] advance either kind.
use crate::{
    BackendImpl, DecodedClip, DynSpriteTransform, LoopMode, Rgb, SceneRenderer, SpriteInstanceId,
    VoxelClipId, VoxelFrame,
};
use players::find_player;
use roxlap_formats::voxel_clip::{duration_prefix_sums, frame_at_prefix};

pub(crate) mod players;
pub(crate) mod streaming;

/// Public metadata for a registered clip — the inspector view returned by
/// [`SceneRenderer::clip_metadata`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClipMetadata {
    /// Fixed bounding box (voxels).
    pub dims: [u32; 3],
    /// Model pivot (the kv6 pivot frames share).
    pub pivot: [f32; 3],
    /// Render scale (1 voxel = this many world units).
    pub voxel_world_size: f32,
    /// Playback wrap behaviour.
    pub loop_mode: LoopMode,
    /// Number of frames.
    pub frame_count: usize,
    /// Per-frame durations (ms), one per frame.
    pub durations: Vec<u32>,
    /// Total loop length (ms) — sum of `durations`.
    pub total_ms: u32,
}

pub(crate) struct RegisteredClip {
    pub(crate) info: ClipMetadata,
    material_map: Vec<(Rgb, u8)>,
}

/// Playback time on a clip's timeline.
pub(crate) struct ClipClock {
    /// When each frame ends, so finding one is a binary search.
    prefix: Vec<u64>,
    loop_mode: LoopMode,
    /// Playback rate, 256 = 1x.
    pub(crate) speed_q8: i32,
    /// Keeps its sign when a clip is rewound past its start.
    pub(crate) clock_ms: f64,
}

impl ClipClock {
    pub(crate) fn new(
        durations: &[u32],
        loop_mode: LoopMode,
        speed_q8: i32,
        clock_ms: f64,
    ) -> Self {
        Self {
            prefix: duration_prefix_sums(durations),
            loop_mode,
            speed_q8,
            clock_ms,
        }
    }

    /// The current frame, 0 before the start.
    pub(crate) fn frame(&self) -> u32 {
        frame_at_prefix(&self.prefix, self.loop_mode, self.clock_ms.max(0.0) as u32) as u32
    }

    /// Advance by `dt` seconds and return the new frame.
    pub(crate) fn tick(&mut self, dt: f64) -> u32 {
        self.clock_ms += dt * 1000.0 * f64::from(self.speed_q8) / 256.0;
        self.frame()
    }

    /// Restart on another timeline at the same speed.
    fn retarget(&mut self, durations: &[u32], loop_mode: LoopMode) {
        *self = Self::new(durations, loop_mode, self.speed_q8, 0.0);
    }
}

pub(crate) fn speed_to_q8(speed: f32) -> i32 {
    (speed * 256.0).round() as i32
}

impl SceneRenderer {
    /// Register an animated voxel clip ("GIF/MP4 for voxels"): decode all
    /// its frames and upload the flipbook to the active backend (GPU: one
    /// LOD chain per frame; CPU: a cached dense grid per frame). Returns a
    /// [`VoxelClipId`] to spawn instances of it via
    /// [`add_clip_instance_posed`](Self::add_clip_instance_posed).
    ///
    /// Build the [`DecodedClip`] from a `.rvc` via
    /// [`VoxelClip::decode`](roxlap_formats::voxel_clip::VoxelClip::decode).
    /// Like [`add_sprite_model`](Self::add_sprite_model), this works before
    /// any [`set_sprites`](Self::set_sprites); a later `set_sprites`
    /// **drops** all registered clips (re-register afterwards).
    pub fn add_voxel_clip(&mut self, clip: &DecodedClip) -> VoxelClipId {
        self.add_voxel_clip_with_materials(clip, &[])
    }

    /// Register a **mixed-material** animated voxel clip (TV.3): the clip
    /// analogue of
    /// [`add_sprite_model_with_materials`](Self::add_sprite_model_with_materials).
    /// `material_map` pairs a voxel RGB colour (`0xRRGGBB`) with a material id
    /// (defined via [`define_material`](Self::define_material)), classifying
    /// every frame's voxels so an animated clip can mix opaque and translucent
    /// voxels — an opaque torch handle around an additive flame, a spinning
    /// glass orb. Voxels whose colour isn't in the map stay opaque
    /// (material 0). Like [`add_voxel_clip`](Self::add_voxel_clip) otherwise.
    pub fn add_voxel_clip_with_materials(
        &mut self,
        clip: &DecodedClip,
        material_map: &[(Rgb, u8)],
    ) -> VoxelClipId {
        let index =
            on_backend!(&mut self.inner, b => b.add_voxel_clip_with_materials(clip, material_map));
        let clip = RegisteredClip {
            info: ClipMetadata {
                dims: clip.dims,
                pivot: clip.pivot,
                voxel_world_size: clip.voxel_world_size,
                loop_mode: clip.loop_mode,
                frame_count: clip.durations.len(),
                durations: clip.durations.clone(),
                total_ms: clip.durations.iter().fold(0, |a, &d| a.saturating_add(d)),
            },
            material_map: material_map.to_vec(),
        };
        self.clips.insert_at(index, clip)
    }

    /// Remove a registered clip, freeing its per-frame volumes. Instances
    /// of it linger but draw nothing until removed via
    /// [`remove_sprite_instance`](Self::remove_sprite_instance) or given
    /// another clip with
    /// [`set_clip_instance_clip`](Self::set_clip_instance_clip). Returns
    /// `false` if `id` is stale / already removed.
    pub fn remove_voxel_clip(&mut self, id: VoxelClipId) -> bool {
        let Some(index) = self.clips.index(id) else {
            return false;
        };
        on_backend!(&mut self.inner, b => b.remove_voxel_clip(index));
        // Its instances stay clip instances, so they can still be given
        // another clip.
        self.clips.remove(id).is_some()
    }

    /// Re-upload a **single** `frame` of registered clip `id` in place — the
    /// editor's one-voxel paint, O(1 frame) instead of `remove_voxel_clip` +
    /// `add_voxel_clip` (which rebuilds all N volumes). `vf` must fit the
    /// clip's fixed `dims`. Returns `false` on a stale `id`, an out-of-range
    /// `frame`, or a frame that fails the clip's layout (so it can't corrupt
    /// the flipbook).
    pub fn update_clip_frame(&mut self, id: VoxelClipId, frame: u32, vf: &VoxelFrame) -> bool {
        let Some(index) = self.clips.index(id) else {
            return false;
        };
        let Some(RegisteredClip { info, material_map }) = self.clips.at(index) else {
            return false;
        };
        // The frame keeps the clip's per-voxel materials.
        vf.validate(info.dims).is_ok()
            && on_backend!(&mut self.inner, b => b.update_clip_frame(
                index,
                frame as usize,
                vf,
                info.dims,
                info.pivot,
                info.voxel_world_size,
                material_map,
            ))
    }

    /// Frame count of a registered flipbook clip, or `None` if `id` is
    /// stale. (Same as `clip_metadata(id)?.frame_count`, without the clone.)
    #[must_use]
    pub fn clip_frame_count(&self, id: VoxelClipId) -> Option<usize> {
        Some(self.clips.get(id)?.info.frame_count)
    }

    /// Inspector metadata (dims / pivot / scale / loop mode / per-frame
    /// durations) of a registered flipbook clip, or `None` if `id` is stale
    /// — so an editor needn't shadow the source [`DecodedClip`].
    #[must_use]
    pub fn clip_metadata(&self, id: VoxelClipId) -> Option<ClipMetadata> {
        Some(self.clips.get(id)?.info.clone())
    }

    /// Spawn an instance of clip `clip`, posed by `xf`, starting on frame
    /// 0. Returns a [`SpriteInstanceId`] — a clip instance is a dynamic
    /// sprite instance, so move it with
    /// [`set_sprite_instance_transform`](Self::set_sprite_instance_transform),
    /// advance its frame with
    /// [`set_clip_instance_frame`](Self::set_clip_instance_frame), and drop
    /// it with [`remove_sprite_instance`](Self::remove_sprite_instance).
    /// Returns `None` — spawning nothing — on a stale/removed `clip`
    /// handle.
    ///
    /// This instance has **no playback clock**: drive its frame yourself via
    /// [`set_clip_instance_frame`](Self::set_clip_instance_frame) (frame-based
    /// scrubbing). For *clock*-based control — auto-advance, play/pause, or
    /// [`set_clip_instance_clock_ms`](Self::set_clip_instance_clock_ms)
    /// scrubbing — spawn with
    /// [`add_clip_instance_playing`](Self::add_clip_instance_playing) instead
    /// (the player-control methods no-op on an instance with no player).
    pub fn add_clip_instance_posed(
        &mut self,
        clip: VoxelClipId,
        xf: DynSpriteTransform,
    ) -> Option<SpriteInstanceId> {
        let clip = self.clips.index(clip)?;
        let index = on_backend!(&mut self.inner, b => b.add_clip_instance(clip, xf))?;
        self.state.dyn_clip.push(Some((clip, 0)));
        Some(self.instances.insert(index))
    }

    /// Select which frame a clip instance shows — the per-frame playback
    /// step. Cheap on both backends (GPU: swap the instance's model id;
    /// CPU: select the cached frame grid), with no volume re-upload. Drive
    /// it from a playback clock via
    /// [`DecodedClip::frame_at`](roxlap_formats::voxel_clip::DecodedClip::frame_at).
    /// A `frame` past the end shows the last one. No-op on a stale id or a
    /// non-clip instance.
    pub fn set_clip_instance_frame(&mut self, id: SpriteInstanceId, frame: u32) {
        let Some(index) = self.instances.index(id) else {
            return;
        };
        let Some((clip_index, current)) = &mut self.state.dyn_clip[index] else {
            return; // not a clip instance
        };
        let Some(clip) = self.clips.at(*clip_index) else {
            return; // the clip was removed
        };
        let frame = (frame as usize).min(clip.info.frame_count.saturating_sub(1));
        // A player ticking at render rate sets the same frame most of the time.
        if std::mem::replace(current, frame) == frame {
            return;
        }
        // The CPU reads the frame from `state.dyn_clip`. Only the GPU keeps a
        // copy (the instance's model id).
        if let BackendImpl::Gpu(g) = &mut self.inner {
            g.apply_clip_frame(index, *clip_index, frame);
        }
    }

    /// Retarget a live clip instance onto a **different** registered clip,
    /// restarting it at frame 0 while keeping its world transform and any
    /// auto-playback clock *policy* (speed / paused). The per-frame primitive
    /// for directional ("8-way") billboards and animation-state changes
    /// (idle → walk → attack): far cheaper than `remove_sprite_instance` +
    /// `add_clip_instance_*`, reusing the instance's existing GPU residency
    /// (just a model-id swap, no volume re-upload).
    ///
    /// If the instance has a playback clock
    /// ([`add_clip_instance_playing`](Self::add_clip_instance_playing)), its
    /// timeline is retargeted to the new clip (durations + loop mode) and the
    /// clock restarts at 0; the speed and paused state carry over.
    ///
    /// Returns `false` (a safe no-op) on a stale instance id, a stale `clip`,
    /// or a non-clip instance.
    pub fn set_clip_instance_clip(&mut self, id: SpriteInstanceId, clip: VoxelClipId) -> bool {
        let (Some(index), Some(clip_index)) = (self.instances.index(id), self.clips.index(clip))
        else {
            return false;
        };
        let Some(playing) = &mut self.state.dyn_clip[index] else {
            return false; // not a clip instance
        };
        // Only the GPU has a copy to update. It refuses a clip without frames.
        if let BackendImpl::Gpu(g) = &mut self.inner
            && !g.apply_clip_retarget(index, clip_index)
        {
            return false;
        }
        *playing = (clip_index, 0);
        // An auto-player restarts on the new timeline at its old speed.
        if let Some(clip) = self.clips.at(clip_index)
            && let Some(player) = find_player(&mut self.clip_players, id.into())
        {
            player
                .clock
                .retarget(&clip.info.durations, clip.info.loop_mode);
        }
        true
    }

    /// Which frame a clip instance is currently showing (the timeline
    /// scrubber's read-back), or `None` if `id` isn't a live clip instance.
    #[must_use]
    pub fn clip_instance_frame(&self, id: SpriteInstanceId) -> Option<u32> {
        let (clip, frame) = self.state.dyn_clip[self.instances.index(id)?]?;
        self.clips.at(clip)?;
        u32::try_from(frame).ok()
    }

    /// QE.7b — renamed: this was the only `get_`-prefixed method in
    /// the crate. Forwarding shim for one minor release.
    #[deprecated(since = "0.22.0", note = "renamed to `clip_instance_frame`")]
    #[must_use]
    pub fn get_clip_instance_frame(&self, id: SpriteInstanceId) -> Option<u32> {
        self.clip_instance_frame(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shared clip-playback clock (#6 / VCL.6): `tick` accumulates time
    /// at its Q8 speed, resolves the frame, honours `start_phase`, and reads
    /// a rewound (negative) clock as frame 0.
    #[test]
    fn clip_clock_tick_advances_and_resolves_frames() {
        // 3 frames, 100 ms each → total 300 ms, looping.
        let mut c = ClipClock::new(&[100, 100, 100], LoopMode::Loop, 256, 0.0); // 1×
        assert_eq!(c.tick(0.0), 0); // t=0 → frame 0
        assert_eq!(c.tick(0.10), 1); // t=100 → frame 1 (100 is not < 100)
        assert_eq!(c.clock_ms as u32, 100);
        assert_eq!(c.tick(0.15), 2); // t=250 → frame 2
        assert_eq!(c.tick(0.10), 0); // t=350 → 350%300=50 → frame 0
        // 0.5× speed advances half as fast.
        let mut slow = ClipClock::new(&[100, 100], LoopMode::Once, 128, 0.0); // 0.5×
        assert_eq!(slow.tick(0.20), 1); // 200ms wall → 100ms clock → frame 1
        assert!((slow.clock_ms - 100.0).abs() < 1e-6);
        // start_phase seeds the clock; negative clock reads as frame 0.
        // rewind at -1×, clock seeded mid frame 1
        let mut phased = ClipClock::new(&[50, 50, 50], LoopMode::Loop, -256, 50.0);
        assert_eq!(phased.tick(0.10), 0); // 50 - 100 = -50 → max(0)=0 → frame 0
        assert!(phased.clock_ms < 0.0); // kept signed
    }

    #[test]
    fn clip_clock_retarget_swaps_timeline_restarts_keeps_speed() {
        // BB.1: swapping a billboard's animation retargets the player's
        // timeline (durations + loop) and restarts the clock, but keeps the
        // playback rate (the clock policy).
        let mut c = ClipClock::new(&[100, 100, 100], LoopMode::Loop, 512, 250.0); // 2×
        c.retarget(&[50, 50], LoopMode::Once);
        assert_eq!(c.prefix, vec![50, 100]); // new clip's timeline (prefix sums)
        assert_eq!(c.loop_mode, LoopMode::Once); // new clip's loop mode
        assert!((c.clock_ms - 0.0).abs() < 1e-9); // restarted at frame 0
        assert_eq!(c.speed_q8, 512); // playback rate preserved
        // After retarget, ticking advances on the *new* timeline.
        assert_eq!(c.tick(0.0), 0);
        assert_eq!(c.tick(0.025), 1); // 25ms wall × 2× = 50ms → frame 1
    }
}
