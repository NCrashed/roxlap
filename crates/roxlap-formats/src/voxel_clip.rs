//! Animated voxel-sprite clips (`.rvc`) — a "GIF/MP4 for voxel models".
//!
//! A [`VoxelClip`](crate::voxel_clip::VoxelClip) is a fixed-bounding-box sequence of voxel frames,
//! encoded as **keyframes + inter-frame diffs** (like video I/P frames),
//! for effects such as flame, spells, and muzzle flashes. See
//! `PORTING-VOXEL-CLIP.md` for the full design (stage VCL).
//!
//! ## Frame representation
//!
//! A frame is stored in the same **dense-column layout** the GPU sprite
//! model uses ([`roxlap-gpu`'s `SpriteModel`]): a per-`(x, y)`-column
//! occupancy bitmask plus per-column ascending-z colour runs. Columns
//! are indexed `col = x + y * dims[0]`; a column's occupancy is
//! [`occ_words_per_col`](crate::voxel_clip::VoxelClip::occ_words_per_col) u32 words, bit
//! `z & 31` of word `z >> 5`. This makes GPU upload a field move (no
//! bucket-sort) and makes diffs clean (per column). Surface-normal
//! `dir` indices are **recomputed at [`decode`](crate::voxel_clip::VoxelClip::decode)** from
//! the reconstructed occupancy, so the on-disk codec carries only
//! occupancy + colour.
//!
//! ## On-disk format (`.rvc`)
//!
//! ```text
//! magic   b"RVCL"
//! version u16 = 2
//! chunks  [tag(4) | flags(u8) | len(u32) | payload]  until EOF; unknown
//!         tags preserved. flags bit0 = payload is raw-deflated, stored as
//!         raw_len(u32) | deflate_bytes (and `len` counts that). Each chunk
//!         is deflated only when it shrinks; small ones stay raw.
//!   META : dims[3] u32, pivot[3] f32, voxel_world_size f32,
//!          loop_mode u8, default_frame_ms u32, frame_count u32
//!   FRMS : per frame: kind u8 {Key=0, Delta=1}; Key = full frame
//!          (occupancy + color_offsets + colors, each u32-len-prefixed);
//!          Delta = changed_count u32 + per changed column
//!          (col u32, occ_words_per_col × u32, color_run len+u32s)
//!   TIME : optional per-frame durations (frame_count × u32 ms)
//! ```
//!
//! Compression is per-chunk deflate (`miniz_oxide`): the occupancy
//! bitmasks + colour runs compress well, while `META` / small chunks stay
//! raw. **v1** (no `flags` byte, every payload raw) still parses.

use crate::bytes::OutOfBounds;
use crate::kv6::{Kv6, Voxel, set_bits, surface_dir};

mod clock;
mod codec;
mod encode;
mod stream;
#[cfg(test)]
mod tests;

pub use clock::{duration_prefix_sums, frame_at, frame_at_prefix};
pub use stream::StreamingClip;

/// How playback advances past the last frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopMode {
    /// Wrap back to frame 0 (the default for ambient effects).
    Loop,
    /// Hold the last frame (one-shot, e.g. a spell impact).
    Once,
    /// Bounce 0→N→0 (ping-pong).
    PingPong,
}

impl LoopMode {
    fn to_u8(self) -> u8 {
        match self {
            Self::Loop => 0,
            Self::Once => 1,
            Self::PingPong => 2,
        }
    }
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Loop),
            1 => Some(Self::Once),
            2 => Some(Self::PingPong),
            _ => None,
        }
    }
}

/// One fully-reconstructed frame in the dense-column layout. Field shapes
/// are validated against the clip's `dims` by [`VoxelFrame::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelFrame {
    /// Per-column occupancy bitmask, `dims[0] * dims[1] *
    /// occ_words_per_col` words. Bit `z & 31` of word
    /// `col * occ_words_per_col + (z >> 5)` is set iff voxel `(x, y, z)`
    /// is solid, where `col = x + y * dims[0]`.
    pub occupancy: Vec<u32>,
    /// Voxel colours (voxlap-packed `0x80RRGGBB`), ascending z within
    /// each column, columns in `col` order.
    pub colors: Vec<u32>,
    /// Prefix sums: `color_offsets[col]` is the first colour index of
    /// column `col`; length `dims[0] * dims[1] + 1`.
    pub color_offsets: Vec<u32>,
}

impl VoxelFrame {
    /// Build one dense-column [`VoxelFrame`] from a `.kv6` model — the
    /// authoring bridge from a voxel sprite to a clip frame. The frame's
    /// dims are the kv6's `[xsiz, ysiz, zsiz]`; the kv6's pivot +
    /// voxel-world-size travel at the clip level (see
    /// [`VoxelClip::from_kv6_frames`]).
    ///
    /// `.kv6` already stores surface voxels per `(x, y)` column in
    /// ascending z — the very layout a frame wants — so this is a re-index
    /// from the kv6's x-major column order (`x · ysiz + y`) to the frame's
    /// `col = x + y · xsiz`, packing each column's z's into the occupancy
    /// bitmask. Each column is sorted by z so the colour run is ascending
    /// even if the source isn't strictly ordered. For malformed input,
    /// voxels with `z >= zsiz` are dropped and the last of several voxels
    /// at one height wins.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_kv6(kv6: &Kv6) -> Self {
        let dims = [kv6.xsiz, kv6.ysiz, kv6.zsiz];
        let (nx, ny) = (dims[0] as usize, dims[1] as usize);
        let cols = nx * ny;
        let owpc = occ_words_per_col(dims) as usize;
        let zmax = dims[2];

        // Bucket the kv6's flat voxel stream into the frame's column index.
        // Defensive against a malformed (e.g. externally-parsed) kv6 whose
        // `ylen` / `voxels` don't agree with the header dims: every index is
        // bounds-checked, and only columns inside `dims` are mapped (the rest
        // are still consumed so the stream stays aligned).
        let mut per_col: Vec<Vec<(u16, u32)>> = vec![Vec::new(); cols];
        let mut vi = 0usize;
        for x in 0..nx {
            let col_counts = kv6.ylen.get(x).map_or(&[][..], Vec::as_slice);
            for (y, &cnt) in col_counts.iter().enumerate() {
                let start = vi.min(kv6.voxels.len());
                let end = (start + cnt as usize).min(kv6.voxels.len());
                if y < ny {
                    let col = x + y * nx; // frame ordering (x-fastest)
                    for v in &kv6.voxels[start..end] {
                        if u32::from(v.z) < zmax {
                            per_col[col].push((v.z, v.col));
                        }
                    }
                }
                vi = end;
            }
        }

        let mut occupancy = vec![0u32; cols * owpc];
        let mut colors = Vec::new();
        let mut color_offsets = Vec::with_capacity(cols + 1);
        color_offsets.push(0u32);
        for (col, run) in per_col.iter_mut().enumerate() {
            run.sort_by_key(|&(z, _)| z);
            for &(z, c) in run.iter() {
                let zi = z as usize;
                let word = &mut occupancy[col * owpc + zi / 32];
                let bit = 1u32 << (zi % 32);
                if *word & bit == 0 {
                    *word |= bit;
                    colors.push(c);
                } else if let Some(last) = colors.last_mut() {
                    // A repeated height overwrites, as in the sprite renderer.
                    *last = c;
                }
            }
            color_offsets.push(colors.len() as u32);
        }

        Self {
            occupancy,
            colors,
            color_offsets,
        }
    }

    /// Inverse of [`from_kv6`](Self::from_kv6): materialise this frame as a
    /// flat-lit `.kv6` model (every voxel `vis = 63`, `dir = 0` — voxel
    /// clips render full-bright, so per-face normals are unused). `dims` is
    /// the clip bounding box, `pivot` becomes the kv6 pivot. Lets a single
    /// streaming-clip frame drive `add_sprite_model` / `refresh_sprite_model`
    /// (one model re-uploaded per frame) instead of an N-frame flipbook.
    #[must_use]
    pub fn to_kv6(&self, dims: [u32; 3], pivot: [f32; 3]) -> Kv6 {
        let owpc = occ_words_per_col(dims) as usize;
        Kv6::from_columns(dims, pivot, |x, y, out| {
            // Clip columns have x as the fastest varying coordinate.
            let col = x as usize + y as usize * dims[0] as usize;
            let colors = self.column_colors(col);
            let occ = self.column_occ(col, owpc);
            for (i, z) in occupied_z(occ, dims[2]).enumerate() {
                out.push(Voxel::flat(z, colors[i]));
            }
        })
    }

    /// Per-voxel surface-normal LUT indices (`dir`), parallel to `colors`,
    /// recomputed from the occupancy — the same dirs [`decode`](VoxelClip::decode)
    /// caches per frame. The GPU sprite-model upload carries these; lets an
    /// in-place frame edit build a model identical to the register path
    /// (rather than flat zeros). The frame must be valid for `dims`.
    #[must_use]
    pub fn dirs(&self, dims: [u32; 3]) -> Vec<u32> {
        frame_dirs(self, dims, occ_words_per_col(dims) as usize)
    }

    /// Check the field shapes + per-column occupancy/colour agreement for
    /// the given clip `dims`.
    ///
    /// # Errors
    /// Returns the offending [`FrameError`] (wrong array length, broken
    /// prefix-sum bounds/monotonicity, or a column whose occupancy
    /// popcount disagrees with its colour-run length).
    pub fn validate(&self, dims: [u32; 3]) -> Result<(), FrameError> {
        let owpc = occ_words_per_col(dims) as usize;
        // `dims` can be hand-built past the parser's cap, so the sizes may
        // not fit a 32-bit `usize`.
        let cols = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .ok_or(FrameError::OccupancyLen)?;
        if cols.checked_mul(owpc) != Some(self.occupancy.len()) {
            return Err(FrameError::OccupancyLen);
        }
        if self.color_offsets.len() != cols + 1 {
            return Err(FrameError::OffsetsLen);
        }
        if self.color_offsets[0] != 0
            || *self.color_offsets.last().unwrap() as usize != self.colors.len()
        {
            return Err(FrameError::OffsetsBounds);
        }
        for (col, &[lo, hi]) in self.color_offsets.array_windows().enumerate() {
            let run = hi.checked_sub(lo).ok_or(FrameError::OffsetsMonotonic)? as usize;
            let popcount: usize = self
                .column_occ(col, owpc)
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum();
            if popcount != run {
                return Err(FrameError::OccupancyColorMismatch(col));
            }
        }
        Ok(())
    }

    /// The colours of column `col` (`colors[color_offsets[col]..[col+1]]`).
    fn column_colors(&self, col: usize) -> &[u32] {
        &self.colors[self.color_offsets[col] as usize..self.color_offsets[col + 1] as usize]
    }

    /// The occupancy words of column `col`.
    fn column_occ(&self, col: usize, owpc: usize) -> &[u32] {
        &self.occupancy[col * owpc..(col + 1) * owpc]
    }
}

/// Visit set bits in colour-run order, ignoring padding in the last word.
fn occupied_z(words: &[u32], depth: u32) -> impl Iterator<Item = u32> + '_ {
    words
        .iter()
        .enumerate()
        .flat_map(|(i, &word)| {
            let base = i as u32 * u32::BITS;
            set_bits(word).map(move |bit| base + bit)
        })
        .take_while(move |&z| z < depth)
}

/// A per-column overwrite in a delta (P-) frame: the column's new
/// occupancy words + new ascending-z colour run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDelta {
    /// Column index (`x + y * dims[0]`); must be `< dims[0] * dims[1]`.
    pub col: u32,
    /// The column's replacement occupancy bitmask — exactly
    /// `occ_words_per_col` words, bit `z & 31` of word `z >> 5`.
    pub occ: Vec<u32>,
    /// The column's replacement colour run (voxlap-packed `0x80RRGGBB`),
    /// ascending z; length must equal the popcount of `occ`.
    pub colors: Vec<u32>,
}

/// One frame as stored in a [`VoxelClip`]: a full keyframe or a diff
/// against the previous reconstructed frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodedFrame {
    /// Full frame (I-frame).
    Key(VoxelFrame),
    /// Sparse list of changed columns relative to the previous frame.
    Delta(Vec<ColumnDelta>),
}

/// On-disk animated voxel clip. Construct via [`VoxelClip::from_frames`]
/// (the encoder) or [`VoxelClip::parse`]; expand to a runtime flipbook
/// via [`VoxelClip::decode`].
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelClip {
    /// Fixed bounding box `[xsiz, ysiz, zsiz]` every frame shares, in
    /// voxels (each axis `1..=4096`, see `MAX_CLIP_DIM`).
    pub dims: [u32; 3],
    /// Model pivot in fractional voxel units from the box's minimum
    /// corner — the kv6 pivot the frames share.
    pub pivot: [f32; 3],
    /// Render scale: 1 voxel of this clip spans this many world units
    /// (`1.0` = engine-native; `.kv6` carries no scale of its own).
    pub voxel_world_size: f32,
    /// How playback advances past the last frame.
    pub loop_mode: LoopMode,
    /// Frame duration used when `durations` is empty.
    pub default_frame_ms: u32,
    /// I/P frame stream. The first frame must be a `Key`.
    pub frames: Vec<EncodedFrame>,
    /// Per-frame durations (ms); empty ⇒ uniform `default_frame_ms`.
    pub durations: Vec<u32>,
    /// Unknown top-level chunks, preserved verbatim for forward-compat.
    pub extra_chunks: Vec<([u8; 4], Vec<u8>)>,
}

/// A decoded clip: every frame expanded to a full [`VoxelFrame`] plus its
/// recomputed `dirs` (parallel to `frames[i].colors`) and resolved
/// durations. The runtime flipbook.
#[derive(Debug, Clone)]
pub struct DecodedClip {
    /// Fixed bounding box `[xsiz, ysiz, zsiz]` in voxels, copied from
    /// the source [`VoxelClip`].
    pub dims: [u32; 3],
    /// Model pivot in fractional voxel units from the box's minimum
    /// corner, copied from the source clip.
    pub pivot: [f32; 3],
    /// Render scale (1 voxel = this many world units), copied from the
    /// source clip.
    pub voxel_world_size: f32,
    /// u32 occupancy words per column: `ceil(dims[2] / 32)`.
    pub occ_words_per_col: u32,
    /// Playback wrap behaviour, copied from the source clip.
    pub loop_mode: LoopMode,
    /// Every frame fully reconstructed (deltas applied), in playback
    /// order.
    pub frames: Vec<VoxelFrame>,
    /// Per-frame surface-normal LUT indices, parallel to
    /// `frames[i].colors`.
    pub dirs: Vec<Vec<u32>>,
    /// Resolved per-frame durations (ms) — always one entry per frame
    /// (uniform `default_frame_ms` when the clip stored none).
    pub durations: Vec<u32>,
}

impl DecodedClip {
    /// Number of frames in the clip (≥ 1 for a decodable clip).
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Total loop length in ms (sum of frame durations), saturating rather
    /// than overflowing for absurdly long clips.
    #[must_use]
    pub fn total_ms(&self) -> u32 {
        self.durations
            .iter()
            .fold(0u32, |acc, &d| acc.saturating_add(d))
    }

    /// Padding diagnostics — declared `dims` vs. the tight content bbox
    /// across all frames (R3). See [`pad_stats`] / [`PadStats`].
    #[must_use]
    pub fn pad_stats(&self) -> PadStats {
        pad_stats(self.dims, &self.frames)
    }

    /// The frame index to show after `elapsed_ms` of playback, honouring
    /// the clip's [`LoopMode`] and per-frame durations. Pure — the host
    /// (or the facade's clip-instance clocks) drives `set_clip_instance_frame`
    /// from this. Empty clip ⇒ `0`.
    ///
    /// - [`LoopMode::Loop`]: wraps modulo the total length.
    /// - [`LoopMode::Once`]: holds the last frame past the end.
    /// - [`LoopMode::PingPong`]: bounces `0→N-1→0` over `2·total`.
    #[must_use]
    pub fn frame_at(&self, elapsed_ms: u32) -> usize {
        frame_at(&self.durations, self.loop_mode, elapsed_ms)
    }
}

/// u32 occupancy words per `(x, y)` column for a clip of `dims`.
#[must_use]
pub fn occ_words_per_col(dims: [u32; 3]) -> u32 {
    dims[2].div_ceil(32).max(1)
}

/// Padding diagnostics for a clip (R3): a clip is a *fixed* bounding box, so
/// every frame's occupancy bitmask is sized for `dims` even when its content
/// only fills a corner — a clip with one big frame over-allocates the rest.
/// [`pad_stats`] reports the declared `dims` vs. the tight `content_dims`;
/// callers can warn (the encoder stays side-effect-free):
///
/// ```
/// # use roxlap_formats::voxel_clip::{VoxelClip, LoopMode};
/// # let frames = vec![];
/// # let dims = [1, 1, 1];
/// let stats = roxlap_formats::voxel_clip::pad_stats(dims, &frames);
/// if stats.is_wasteful() {
///     eprintln!("clip wastes padding: dims {:?} but content fits {:?} ({:.1}× volume)",
///         stats.dims, stats.content_dims, stats.pad_ratio());
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadStats {
    /// The clip's declared bounding box.
    pub dims: [u32; 3],
    /// Tight bounding box (extent) of all solid voxels across every frame —
    /// the smallest dims that would still hold the content. `[0; 3]` for an
    /// empty clip.
    pub content_dims: [u32; 3],
    /// Solid voxels summed across all frames (context for a warning).
    pub solid_voxels: u64,
}

impl PadStats {
    /// Voxel-volume ratio of the declared bbox to the tight content bbox:
    /// `1.0` = perfectly tight, `8.0` = the declared box holds 8× the
    /// content's span (⅞ of every frame's occupancy is pure padding). `1.0`
    /// for an empty clip.
    #[must_use]
    pub fn pad_ratio(&self) -> f32 {
        let content = vol(self.content_dims);
        if content == 0 {
            1.0
        } else {
            vol(self.dims) as f32 / content as f32
        }
    }

    /// Whether the clip wastes significant space on padding — the declared
    /// bbox is `≥ 2×` the content's span, so re-bounding the frames to
    /// `content_dims` would at least halve the per-frame occupancy storage.
    #[must_use]
    pub fn is_wasteful(&self) -> bool {
        self.pad_ratio() >= 2.0
    }
}

fn vol(d: [u32; 3]) -> u64 {
    u64::from(d[0]) * u64::from(d[1]) * u64::from(d[2])
}

/// Compute [`PadStats`] for a clip's `dims` + its full `frames` (the encoder
/// has these before diffing; see also [`DecodedClip::pad_stats`]). Walks the
/// occupancy of every frame to find the tightest content bbox. Empty columns
/// are skipped, so it's cheap for sparse clips.
#[must_use]
pub fn pad_stats(dims: [u32; 3], frames: &[VoxelFrame]) -> PadStats {
    let owpc = occ_words_per_col(dims) as usize;
    let [mx, my, mz] = dims;
    let mut min = [u32::MAX; 3];
    let mut max = [0u32; 3];
    let mut solid_voxels = 0u64;

    for f in frames {
        for y in 0..my {
            for x in 0..mx {
                let base = (x + y * mx) as usize * owpc;
                let Some(occ) = f.occupancy.get(base..base + owpc) else {
                    continue; // malformed column
                };
                for z in occupied_z(occ, mz) {
                    solid_voxels += 1;
                    for (axis, v) in [x, y, z].into_iter().enumerate() {
                        min[axis] = min[axis].min(v);
                        max[axis] = max[axis].max(v);
                    }
                }
            }
        }
    }

    let content_dims = if solid_voxels == 0 {
        [0; 3]
    } else {
        std::array::from_fn(|axis| max[axis] - min[axis] + 1)
    };
    PadStats {
        dims,
        content_dims,
        solid_voxels,
    }
}

impl VoxelClip {
    /// u32 occupancy words per column for this clip.
    #[must_use]
    pub fn occ_words_per_col(&self) -> u32 {
        occ_words_per_col(self.dims)
    }

    /// Number of encoded frames (keyframes + deltas combined).
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Build a clip from a sequence of `.kv6` frames sharing one
    /// `[xsiz, ysiz, zsiz]` — the authoring path from animated voxel
    /// sprites to a `.rvc` clip. Each kv6 becomes a [`VoxelFrame`] via
    /// [`VoxelFrame::from_kv6`], then the lot is encoded with
    /// [`VoxelClip::from_frames`] (frame 0 + every `keyframe_interval`-th a
    /// keyframe; `0` ⇒ only frame 0). The pivot comes from the first
    /// frame's kv6; `voxel_world_size` is the render scale (`.kv6` carries
    /// none). `durations` is per-frame ms (empty ⇒ uniform
    /// `default_frame_ms`).
    ///
    /// # Errors
    /// [`Kv6ImportError::Empty`] if `frames` is empty;
    /// [`Kv6ImportError::DimsMismatch`] if any frame's dims differ from the
    /// first (clips are fixed-bbox).
    pub fn from_kv6_frames(
        frames: &[Kv6],
        voxel_world_size: f32,
        loop_mode: LoopMode,
        durations: &[u32],
        default_frame_ms: u32,
        keyframe_interval: u32,
    ) -> Result<Self, Kv6ImportError> {
        let (dims, pivot, vframes) = Self::kv6_frames_prepare(frames)?;
        Ok(Self::from_frames(
            dims,
            pivot,
            voxel_world_size,
            loop_mode,
            &vframes,
            durations,
            default_frame_ms,
            keyframe_interval,
        ))
    }

    /// Like [`from_kv6_frames`](Self::from_kv6_frames) but **auto-chooses**
    /// keyframe vs. delta per frame via
    /// [`from_frames_auto`](Self::from_frames_auto) (VCL.1) — the turnkey
    /// "import `.kv6` frames into a well-encoded clip" path. `max_keyframe_gap`
    /// caps keyframe spacing (`0` = fully cost-driven).
    ///
    /// # Errors
    /// Same as [`from_kv6_frames`](Self::from_kv6_frames).
    pub fn from_kv6_frames_auto(
        frames: &[Kv6],
        voxel_world_size: f32,
        loop_mode: LoopMode,
        durations: &[u32],
        default_frame_ms: u32,
        max_keyframe_gap: u32,
    ) -> Result<Self, Kv6ImportError> {
        let (dims, pivot, vframes) = Self::kv6_frames_prepare(frames)?;
        Ok(Self::from_frames_auto(
            dims,
            pivot,
            voxel_world_size,
            loop_mode,
            &vframes,
            durations,
            default_frame_ms,
            max_keyframe_gap,
        ))
    }

    /// Validate a `.kv6` frame sequence (non-empty + uniform dims) and map it
    /// to `(dims, pivot, frames)` for the import encoders.
    #[allow(clippy::type_complexity)]
    fn kv6_frames_prepare(
        frames: &[Kv6],
    ) -> Result<([u32; 3], [f32; 3], Vec<VoxelFrame>), Kv6ImportError> {
        let Some(first) = frames.first() else {
            return Err(Kv6ImportError::Empty);
        };
        let dims = [first.xsiz, first.ysiz, first.zsiz];
        for (i, k) in frames.iter().enumerate() {
            let d = [k.xsiz, k.ysiz, k.zsiz];
            if d != dims {
                return Err(Kv6ImportError::DimsMismatch {
                    frame: i,
                    dims: d,
                    expected: dims,
                });
            }
        }
        let pivot = [first.xpiv, first.ypiv, first.zpiv];
        let vframes = frames.iter().map(VoxelFrame::from_kv6).collect();
        Ok((dims, pivot, vframes))
    }

    /// Expand the I/P stream to full frames, compute per-frame `dirs`, and
    /// resolve durations — the runtime flipbook.
    ///
    /// # Errors
    /// [`DecodeError::DeltaBeforeKey`] if the stream doesn't start with a
    /// keyframe; [`DecodeError::ColumnOutOfRange`] if a delta names a
    /// column outside `dims`; [`DecodeError::Frame`] if a reconstructed
    /// frame fails validation.
    pub fn decode(&self) -> Result<DecodedClip, DecodeError> {
        let mut frames = Vec::with_capacity(self.frames.len());
        if !self.frames.is_empty() {
            let mut work = WorkingFrame::new(&self.frames, self.dims)?;
            for frame in &self.frames {
                work.apply(frame)?;
                frames.push(work.flatten());
            }
        }

        // Per-frame dirs from the reconstructed occupancy.
        let mut dirs = Vec::with_capacity(frames.len());
        for f in &frames {
            f.validate(self.dims).map_err(DecodeError::Frame)?;
            dirs.push(f.dirs(self.dims));
        }

        Ok(DecodedClip {
            dims: self.dims,
            pivot: self.pivot,
            voxel_world_size: self.voxel_world_size,
            occ_words_per_col: self.occ_words_per_col(),
            loop_mode: self.loop_mode,
            frames,
            dirs,
            durations: self.resolved_durations(),
        })
    }

    /// One duration per frame, whether or not the clip stores them.
    fn resolved_durations(&self) -> Vec<u32> {
        if self.durations.is_empty() {
            vec![self.default_frame_ms; self.frames.len()]
        } else {
            self.durations.clone()
        }
    }
}

// ---- decode helpers ------------------------------------------------------

/// The frame being reconstructed, kept per column so that a delta only
/// rewrites what changed. Shared by [`VoxelClip::decode`] and
/// [`StreamingClip`].
#[derive(Debug, Clone)]
struct WorkingFrame {
    dims: [u32; 3],
    owpc: usize,
    occupancy: Vec<u32>,
    columns: Vec<Vec<u32>>,
}

impl WorkingFrame {
    /// Start from the first frame, which must be a keyframe.
    ///
    /// `dims` alone can ask for about 8 GiB, so the keyframe is validated
    /// first: the allocation then tracks data that is actually present.
    fn new(frames: &[EncodedFrame], dims: [u32; 3]) -> Result<Self, DecodeError> {
        let Some(EncodedFrame::Key(first)) = frames.first() else {
            return Err(DecodeError::DeltaBeforeKey);
        };
        first.validate(dims).map_err(DecodeError::Frame)?;
        let columns = dims[0] as usize * dims[1] as usize;
        Ok(Self {
            dims,
            owpc: occ_words_per_col(dims) as usize,
            occupancy: vec![0; first.occupancy.len()],
            columns: vec![Vec::new(); columns],
        })
    }

    /// A keyframe replaces everything, a delta only its changed columns.
    fn apply(&mut self, frame: &EncodedFrame) -> Result<(), DecodeError> {
        match frame {
            EncodedFrame::Key(frame) => {
                frame.validate(self.dims).map_err(DecodeError::Frame)?;
                self.occupancy.copy_from_slice(&frame.occupancy);
                for (i, column) in self.columns.iter_mut().enumerate() {
                    column.clear();
                    column.extend_from_slice(frame.column_colors(i));
                }
            }
            EncodedFrame::Delta(changed) => {
                for d in changed {
                    let i = d.col as usize;
                    let Some(column) = self.columns.get_mut(i).filter(|_| d.occ.len() == self.owpc)
                    else {
                        return Err(DecodeError::ColumnOutOfRange(d.col));
                    };
                    self.occupancy[i * self.owpc..][..self.owpc].copy_from_slice(&d.occ);
                    column.clear();
                    column.extend_from_slice(&d.colors);
                }
            }
        }
        Ok(())
    }

    fn flatten(&self) -> VoxelFrame {
        let mut color_offsets = Vec::with_capacity(self.columns.len() + 1);
        let mut colors = Vec::with_capacity(self.columns.iter().map(Vec::len).sum());
        color_offsets.push(0);
        for column in &self.columns {
            colors.extend_from_slice(column);
            color_offsets.push(colors.len() as u32);
        }
        VoxelFrame {
            occupancy: self.occupancy.clone(),
            colors,
            color_offsets,
        }
    }
}

/// Per-voxel `dir` (surface-normal LUT index) for every voxel of `frame`,
/// ascending-z within each column — parallel to `frame.colors`.
fn frame_dirs(frame: &VoxelFrame, dims: [u32; 3], owpc: usize) -> Vec<u32> {
    let [mx, my, mz] = dims.map(i64::from);
    let solid = |x: i64, y: i64, z: i64| -> bool {
        if !(0..mx).contains(&x) || !(0..my).contains(&y) || !(0..mz).contains(&z) {
            return false;
        }
        let col = (x + y * mx) as usize;
        let word = frame.occupancy[col * owpc + (z >> 5) as usize];
        (word >> (z & 31)) & 1 != 0
    };
    let mut dirs = Vec::with_capacity(frame.colors.len());
    for y in 0..my {
        for x in 0..mx {
            let col = (x + y * mx) as usize;
            for z in occupied_z(frame.column_occ(col, owpc), dims[2]) {
                let dir = surface_dir(&solid, x, y, i64::from(z));
                dirs.push(u32::from(dir));
            }
        }
    }
    dirs
}

// ---- errors --------------------------------------------------------------

/// Why [`VoxelClip::from_kv6_frames`] could not build a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kv6ImportError {
    /// No frames were supplied.
    Empty,
    /// A frame's dims differ from the first frame's (clips are fixed-bbox).
    DimsMismatch {
        /// Index of the offending frame in the input slice.
        frame: usize,
        /// That frame's `[xsiz, ysiz, zsiz]`.
        dims: [u32; 3],
        /// The first frame's dims, which every frame must match.
        expected: [u32; 3],
    },
}

/// Why a [`VoxelFrame`] failed validation against a clip's `dims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    /// `occupancy.len()` ≠ `dims[0] * dims[1] * occ_words_per_col`.
    OccupancyLen,
    /// `color_offsets.len()` ≠ `dims[0] * dims[1] + 1`.
    OffsetsLen,
    /// `color_offsets` doesn't start at 0 or doesn't end at
    /// `colors.len()`.
    OffsetsBounds,
    /// `color_offsets` decreases somewhere (a negative colour-run
    /// length).
    OffsetsMonotonic,
    /// Column index whose occupancy popcount ≠ its colour-run length.
    OccupancyColorMismatch(usize),
}

/// Why [`VoxelClip::parse`] rejected a `.rvc` byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// First 4 bytes are not the `b"RVCL"` magic.
    BadMagic {
        /// The 4 bytes actually found.
        got: [u8; 4],
    },
    /// The version word is neither v1 (legacy, raw chunks) nor the
    /// current v2.
    UnsupportedVersion(u16),
    /// A read ran past the end of the file (or of a chunk payload).
    Truncated,
    /// A required chunk (`META` or `FRMS`) was absent.
    MissingChunk([u8; 4]),
    /// `META`'s `loop_mode` byte is not a known [`LoopMode`] (0..=2).
    BadLoopMode,
    /// A `FRMS` frame `kind` byte is neither `Key` (0) nor `Delta` (1).
    BadFrameKind(u8),
    /// A `CHUNK_FLAG_DEFLATED` payload failed to inflate, or its inflated
    /// length disagreed with the stored `raw_len`.
    BadDeflate,
    /// QE.6b - a META chunk with a zero or > 4096 dimension (bounds
    /// every dims-derived allocation; see `MAX_CLIP_DIM`).
    BadDims {
        /// The declared `[xsiz, ysiz, zsiz]`, in voxels.
        dims: [u32; 3],
    },
}

impl From<OutOfBounds> for ParseError {
    fn from(_: OutOfBounds) -> Self {
        ParseError::Truncated
    }
}

/// Why [`VoxelClip::decode`] failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The frame stream began with a delta frame.
    DeltaBeforeKey,
    /// A delta named a column ≥ `dims[0]*dims[1]` or wrong occ length.
    ColumnOutOfRange(u32),
    /// A reconstructed frame failed validation.
    Frame(FrameError),
}
