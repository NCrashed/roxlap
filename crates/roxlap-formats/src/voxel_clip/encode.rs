//! Encode full voxel frames using fixed or cost-based keyframe placement.

use super::{ColumnDelta, EncodedFrame, LoopMode, VoxelClip, VoxelFrame, occ_words_per_col};

enum Keyframes {
    Fixed(u32),
    Adaptive(u32),
}

impl VoxelClip {
    /// Encode a sequence of full frames into a clip. Frame 0 (and every
    /// `keyframe_interval`-th frame) is stored as a keyframe; the rest are
    /// diffed against the previous frame. `keyframe_interval == 0` ⇒ only
    /// frame 0 is a keyframe (smallest, but no mid-stream seek points).
    ///
    /// `durations` is per-frame ms; pass an empty slice for uniform
    /// `default_frame_ms`.
    ///
    /// # Panics
    /// If any frame fails [`VoxelFrame::validate`] for `dims`, or
    /// `durations` is non-empty but not `frames.len()` long.
    #[must_use]
    pub fn from_frames(
        dims: [u32; 3],
        pivot: [f32; 3],
        voxel_world_size: f32,
        loop_mode: LoopMode,
        frames: &[VoxelFrame],
        durations: &[u32],
        default_frame_ms: u32,
        keyframe_interval: u32,
    ) -> Self {
        Self::encode(
            dims,
            pivot,
            voxel_world_size,
            loop_mode,
            frames,
            durations,
            default_frame_ms,
            Keyframes::Fixed(keyframe_interval),
        )
    }

    /// Encode a sequence of full frames, **auto-choosing** keyframe vs. delta
    /// per frame (VCL.1) instead of a fixed interval — the codec's I-frame
    /// decision. A frame is stored as a keyframe when its delta would be
    /// large (a "scene change": at least `KEYFRAME_COST_PCT`% of the
    /// keyframe's size — a delta that big is barely a saving and a keyframe
    /// is independently seekable), or when `max_keyframe_gap` frames have
    /// passed since the last keyframe (a seekability cap; `0` = no cap, fully
    /// cost-driven). Frame 0 is always a keyframe. Otherwise identical to
    /// [`from_frames`](Self::from_frames).
    ///
    /// # Panics
    /// Same as [`from_frames`](Self::from_frames).
    #[must_use]
    pub fn from_frames_auto(
        dims: [u32; 3],
        pivot: [f32; 3],
        voxel_world_size: f32,
        loop_mode: LoopMode,
        frames: &[VoxelFrame],
        durations: &[u32],
        default_frame_ms: u32,
        max_keyframe_gap: u32,
    ) -> Self {
        Self::encode(
            dims,
            pivot,
            voxel_world_size,
            loop_mode,
            frames,
            durations,
            default_frame_ms,
            Keyframes::Adaptive(max_keyframe_gap),
        )
    }

    fn encode(
        dims: [u32; 3],
        pivot: [f32; 3],
        voxel_world_size: f32,
        loop_mode: LoopMode,
        frames: &[VoxelFrame],
        durations: &[u32],
        default_frame_ms: u32,
        keyframes: Keyframes,
    ) -> Self {
        for (i, f) in frames.iter().enumerate() {
            f.validate(dims)
                .unwrap_or_else(|e| panic!("frame {i} invalid: {e:?}"));
        }
        assert!(
            durations.is_empty() || durations.len() == frames.len(),
            "durations must be empty or one per frame",
        );
        Self {
            dims,
            pivot,
            voxel_world_size,
            loop_mode,
            default_frame_ms,
            frames: keyframes.encode_frames(dims, frames),
            durations: durations.to_vec(),
            extra_chunks: Vec::new(),
        }
    }
}

impl Keyframes {
    fn encode_frames(self, dims: [u32; 3], frames: &[VoxelFrame]) -> Vec<EncodedFrame> {
        let Some(first) = frames.first() else {
            return Vec::new();
        };
        let cols = (dims[0] as usize) * (dims[1] as usize);
        let owpc = occ_words_per_col(dims) as usize;
        let gap = match self {
            Self::Fixed(n) | Self::Adaptive(n) => n as usize,
        };
        let mut encoded = Vec::with_capacity(frames.len());
        encoded.push(EncodedFrame::Key(first.clone()));
        let mut since_key = 0;
        for [prev, frame] in frames.array_windows() {
            since_key += 1;
            // A forced keyframe needs no column diff, even in adaptive mode.
            if gap == 0 || since_key < gap {
                let changed = column_diff(prev, frame, cols, owpc);
                if matches!(self, Self::Fixed(_))
                    || delta_words(&changed) * 100 < key_words(frame) * KEYFRAME_COST_PCT
                {
                    encoded.push(EncodedFrame::Delta(changed));
                    continue;
                }
            }
            encoded.push(EncodedFrame::Key(frame.clone()));
            since_key = 0;
        }
        encoded
    }
}

/// When the auto-encoder ([`VoxelClip::from_frames_auto`]) stores a frame as
/// a keyframe instead of a delta: once the delta would be at least this
/// percentage of the keyframe's size. A delta that big is barely a saving
/// and a keyframe is independently seekable, so prefer the keyframe.
const KEYFRAME_COST_PCT: usize = 60;

/// Per-column diff of `frame` against `prev` (same `dims`): the columns whose
/// occupancy or colour run changed, as [`ColumnDelta`]s. Shared by the
/// interval + auto encoders.
fn column_diff(
    prev: &VoxelFrame,
    frame: &VoxelFrame,
    cols: usize,
    owpc: usize,
) -> Vec<ColumnDelta> {
    let mut changed = Vec::new();
    for col in 0..cols {
        if prev.column_occ(col, owpc) != frame.column_occ(col, owpc)
            || prev.column_colors(col) != frame.column_colors(col)
        {
            changed.push(ColumnDelta {
                col: col as u32,
                occ: frame.column_occ(col, owpc).to_vec(),
                colors: frame.column_colors(col).to_vec(),
            });
        }
    }
    changed
}

/// Serialised size (in u32 words) of `frame` stored as a keyframe.
fn key_words(frame: &VoxelFrame) -> usize {
    // occupancy + color_offsets + colors arrays, each with a length prefix.
    frame.occupancy.len() + frame.color_offsets.len() + frame.colors.len() + 3
}

/// Serialised size (in u32 words) of a `changed`-column delta.
fn delta_words(changed: &[ColumnDelta]) -> usize {
    // changed_count + per column: col + occ words + colour-run (len + data).
    1 + changed
        .iter()
        .map(|d| 2 + d.occ.len() + d.colors.len())
        .sum::<usize>()
}
