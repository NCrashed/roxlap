//! Play a clip while holding a single reconstructed frame.

use super::{DecodeError, EncodedFrame, LoopMode, VoxelClip, VoxelFrame, WorkingFrame};
#[cfg(doc)]
use super::{DecodedClip, frame_at};

/// A seekable, **O(1-frame)-memory** cursor over a [`VoxelClip`]'s I/P
/// stream — the streaming alternative to [`DecodedClip`], which
/// materialises *every* frame (and which the GPU/CPU flipbook then holds N
/// volumes for). For a huge clip this keeps one reconstructed frame plus
/// the compact encoded stream instead of N full frames.
///
/// Seeking to a frame replays deltas from the nearest preceding keyframe;
/// stepping forward from the current frame is incremental. Drive it from
/// [`frame_at`] like the flipbook, then rebuild a single sprite model from
/// [`current_frame`](Self::current_frame) (+ [`current_dirs`](Self::current_dirs)
/// for the GPU) each time the frame changes — e.g. via
/// `roxlap_core::SpriteDense::from_voxel_frame` or
/// `SceneRenderer::refresh_sprite_model`.
#[derive(Debug, Clone)]
pub struct StreamingClip {
    dims: [u32; 3],
    pivot: [f32; 3],
    voxel_world_size: f32,
    loop_mode: LoopMode,
    /// Owned copy of the encoded I/P stream (the compact representation).
    frames: Vec<EncodedFrame>,
    durations: Vec<u32>,
    /// Ascending indices of the keyframes in `frames` (the seek points).
    keyframes: Vec<usize>,
    // --- cursor state ---
    work: WorkingFrame,
    /// Frame index currently reconstructed in the working set.
    current: usize,
    /// `work` holds frame `current`. A failed seek can leave it part way.
    in_sync: bool,
    cur_frame: VoxelFrame,
    cur_dirs: Vec<u32>,
}

impl StreamingClip {
    /// Build a streaming cursor over `clip` and reconstruct frame 0.
    ///
    /// # Errors
    /// [`DecodeError::DeltaBeforeKey`] if the stream is empty or doesn't
    /// start with a keyframe; otherwise the same per-frame errors as
    /// [`VoxelClip::decode`] (surfaced lazily while seeking).
    pub fn new(clip: &VoxelClip) -> Result<Self, DecodeError> {
        let work = WorkingFrame::new(&clip.frames, clip.dims)?;
        let keyframes = clip
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, f)| matches!(f, EncodedFrame::Key(_)).then_some(i))
            .collect();
        let mut s = Self {
            dims: clip.dims,
            pivot: clip.pivot,
            voxel_world_size: clip.voxel_world_size,
            loop_mode: clip.loop_mode,
            frames: clip.frames.clone(),
            durations: clip.resolved_durations(),
            keyframes,
            work,
            current: 0,
            in_sync: false,
            cur_frame: VoxelFrame {
                occupancy: Vec::new(),
                colors: Vec::new(),
                color_offsets: Vec::new(),
            },
            cur_dirs: Vec::new(),
        };
        s.reconstruct(0)?;
        Ok(s)
    }

    /// Number of frames in the encoded stream.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }
    /// The clip's fixed bounding box `[xsiz, ysiz, zsiz]`, in voxels.
    #[must_use]
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }
    /// The clip's pivot, in fractional voxel units from the box's
    /// minimum corner.
    #[must_use]
    pub fn pivot(&self) -> [f32; 3] {
        self.pivot
    }
    /// Render scale: 1 voxel = this many world units.
    #[must_use]
    pub fn voxel_world_size(&self) -> f32 {
        self.voxel_world_size
    }
    /// Playback wrap behaviour past the last frame.
    #[must_use]
    pub fn loop_mode(&self) -> LoopMode {
        self.loop_mode
    }
    /// Resolved per-frame durations (ms), one entry per frame.
    #[must_use]
    pub fn durations(&self) -> &[u32] {
        &self.durations
    }
    /// Frame index currently reconstructed.
    #[must_use]
    pub fn current_index(&self) -> usize {
        self.current
    }
    /// The currently-reconstructed frame.
    #[must_use]
    pub fn current_frame(&self) -> &VoxelFrame {
        &self.cur_frame
    }
    /// Per-voxel `dir` LUT indices for the current frame, parallel to
    /// `current_frame().colors` (for GPU sprite-model upload).
    #[must_use]
    pub fn current_dirs(&self) -> &[u32] {
        &self.cur_dirs
    }

    /// Seek to `frame` (clamped to the last frame) and return the
    /// reconstructed [`VoxelFrame`]. Forward seeks step incrementally;
    /// backward / random seeks replay from the nearest preceding keyframe.
    ///
    /// # Errors
    /// Per-frame [`DecodeError`]s from a malformed stream (out-of-range
    /// delta column, invalid reconstructed frame). The current frame stays,
    /// and later seeks still work.
    pub fn seek(&mut self, frame: usize) -> Result<&VoxelFrame, DecodeError> {
        let target = frame.min(self.frame_count() - 1);
        if target != self.current {
            self.reconstruct(target)?;
        }
        Ok(&self.cur_frame)
    }

    /// Largest keyframe index `<= target` (frame 0 is always a keyframe).
    fn keyframe_at_or_before(&self, target: usize) -> usize {
        let pp = self.keyframes.partition_point(|&k| k <= target);
        self.keyframes[pp - 1]
    }

    /// Rebuild the working set + materialised frame/dirs at `target`.
    fn reconstruct(&mut self, target: usize) -> Result<(), DecodeError> {
        // Step forward from the current frame when possible; otherwise reset
        // the working set to the nearest preceding keyframe and replay.
        let start = if target > self.current && self.in_sync {
            self.current + 1
        } else {
            let kf = self.keyframe_at_or_before(target);
            self.work.apply(&self.frames[kf])?;
            kf + 1
        };
        // Until all frames below have been applied.
        self.in_sync = false;
        for frame in &self.frames[start..=target] {
            self.work.apply(frame)?;
        }
        let frame = self.work.flatten();
        frame.validate(self.dims).map_err(DecodeError::Frame)?;
        self.cur_dirs = frame.dirs(self.dims);
        self.cur_frame = frame;
        self.current = target;
        self.in_sync = true;
        Ok(())
    }
}
