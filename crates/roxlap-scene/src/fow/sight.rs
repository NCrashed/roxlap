//! Line of sight: a shadowcast over the opacity of the grid's columns.

use std::ops::RangeInclusive;

use glam::{IVec2, IVec3, UVec3, Vec2};

use super::mask::{FastMap, FastSet, TILE_CELLS, split_cell};
use super::{DeckBand, LightGate};
#[cfg(doc)]
use super::{DeckLayer, FowObserver, VisionConfig};
use crate::addr::{voxel_global, voxel_split};
use crate::{CHUNK_SIZE_XY, CHUNK_SIZE_Z, Grid};

pub(super) const TILE_WORDS: usize = TILE_CELLS / 64;

/// Half-height of the eye-level opacity band around [`FowObserver::eye_z`]
/// (cells). A voxel blocks LOS when it lies within `±EYE_HALF` of the
/// observer's eye — thin, so the character sees OVER low obstacles
/// (crates, rubble) at eye level rather than being walled in by them.
pub(super) const EYE_HALF: i32 = 2;

/// What the grid says about one mask cell.
#[derive(Clone, Copy)]
pub(super) struct Sample {
    /// Something solid at eye level: sight stops here.
    blocked: bool,
    /// Passes the light gate.
    lit: bool,
}

/// Lazily-computed [`Sample`]s for one XY tile, a bit per cell, keyed by
/// the chunk-version mix so edits invalidate it.
pub(super) struct OpacityTile {
    key: u64,
    computed: Box<[u64; TILE_WORDS]>,
    blocked: Box<[u64; TILE_WORDS]>,
    lit: Box<[u64; TILE_WORDS]>,
}

impl OpacityTile {
    pub(super) fn new(key: u64) -> Self {
        let bits = || Box::new([0; TILE_WORDS]);
        Self {
            key,
            computed: bits(),
            blocked: bits(),
            lit: bits(),
        }
    }

    fn sample(&mut self, idx: usize, compute: impl FnOnce() -> Sample) -> Sample {
        let (w, shift) = (idx / 64, idx % 64);
        if self.computed[w] >> shift & 1 == 0 {
            let s = compute();
            self.computed[w] |= 1 << shift;
            self.blocked[w] |= u64::from(s.blocked) << shift;
            self.lit[w] |= u64::from(s.lit) << shift;
            return s;
        }
        Sample {
            blocked: self.blocked[w] >> shift & 1 != 0,
            lit: self.lit[w] >> shift & 1 != 0,
        }
    }
}

/// The column a mask cell is sampled at: its middle.
///
/// **The middle, not the corner.** A block's occlusion has to stand for
/// the whole of it, and a corner sample reads the seam between two cells
/// -- a wall drawn along a cell edge would block the block it is not in
/// and pass the one it is.
#[inline]
pub(super) fn centre_column(cell: IVec2, span_shift: u32) -> IVec2 {
    let half = (1 << span_shift) >> 1;
    (cell << span_shift) + IVec2::splat(half)
}

#[inline]
pub(super) fn fnv(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

/// Mix one chunk's change-signature: the edit version AND its
/// materialisation state. Presence matters because a generated /
/// streamed-in chunk keeps `chunk_version == 0` (same as absent) —
/// keying on the version alone would reuse a stale "all air" opacity
/// tile after the chunk appears (walls behind the fresh geometry stay
/// visible). Folding presence in flips the key on the absent→present
/// transition too.
#[inline]
pub(super) fn mix_chunk_sig(h: &mut u64, grid: &Grid, idx: IVec3) {
    fnv(h, grid.chunk_version(idx));
    fnv(h, u64::from(grid.chunk(idx).is_some()));
}

/// The chunk layers a z range passes through.
pub(super) fn chunk_layers(z: &RangeInclusive<i32>) -> RangeInclusive<i32> {
    let size = CHUNK_SIZE_Z as i32;
    z.start().div_euclid(size)..=z.end().div_euclid(size)
}

/// The z extent one observer's scan reads.
#[derive(Clone, Copy)]
pub(super) struct SightBand {
    deck: DeckBand,
    /// Eye-level opacity band `[eye_lo, eye_hi]`: the observer's
    /// `eye_z ± EYE_HALF`, not the deck.
    eye_lo: i32,
    eye_hi: i32,
}

impl SightBand {
    pub(super) fn new(deck: DeckBand, eye_z: i32) -> Self {
        Self {
            deck,
            eye_lo: eye_z - EYE_HALF,
            eye_hi: eye_z + EYE_HALF,
        }
    }

    /// The deck and the eye band together.
    fn z_range(&self) -> RangeInclusive<i32> {
        self.deck.z_top.min(self.eye_lo)..=self.deck.z_bottom.max(self.eye_hi)
    }

    /// Mix of the signatures of every chunk in the XY index box `lo..=hi`
    /// that this band passes through.
    fn chunks_key(&self, grid: &Grid, config_gen: u64, lo: IVec2, hi: IVec2) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv(&mut h, config_gen);
        for z in chunk_layers(&self.z_range()) {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    mix_chunk_sig(&mut h, grid, IVec3::new(x, y, z));
                }
            }
        }
        h
    }
}

/// Key of one XY opacity tile: every chunk it samples, the config
/// generation and the eye band, so edits, light-gate retunes and
/// eye-height changes all re-sample.
///
/// A tile is `TILE` MASK cells across, which is `TILE << span_shift`
/// columns -- one chunk column at span 1, and a square of them above
/// that, all of which have to be in the key or an edit in the tile's
/// far corner would not invalidate its samples.
pub(super) fn tile_key(
    grid: &Grid,
    band: SightBand,
    config_gen: u64,
    span_shift: u32,
    tile: IVec2,
) -> u64 {
    // `TILE` is the chunk width, so a tile is `1 << span_shift` chunks wide.
    let lo = tile << span_shift;
    let hi = lo + IVec2::splat((1 << span_shift) - 1);
    let mut h = band.chunks_key(grid, config_gen, lo, hi);
    fnv(&mut h, band.eye_lo as u64);
    fnv(&mut h, band.eye_hi as u64);
    h
}

/// Key of every chunk a scan from column `origin` can touch within
/// `radius` columns. Keys the LOS recompute on edits *within view* only —
/// far-side debris / streaming elsewhere on the ship no longer forces a
/// full radius-96 shadowcast every frame (the old key hung on the
/// grid-wide `mutation_counter`).
pub(super) fn local_edit_key(
    grid: &Grid,
    band: SightBand,
    config_gen: u64,
    origin: IVec2,
    radius: i32,
) -> u64 {
    let chunk = IVec2::splat(CHUNK_SIZE_XY as i32);
    let lo = (origin - radius).div_euclid(chunk);
    let hi = (origin + radius).div_euclid(chunk);
    band.chunks_key(grid, config_gen, lo, hi)
}

pub(super) fn normalize_facing(f: Vec2) -> Option<Vec2> {
    let len = f.length();
    if len.is_finite() && len >= 1e-6 {
        Some(f / len)
    } else {
        None
    }
}

/// Facing quantised to one of 2048 buckets `[0, 2048)`, or `i32::MIN`
/// for "no facing" (peripheral-only). The sentinel sits outside the
/// bucket range so a near-zero-angle facing (e.g. `(1, -0.003)`) can
/// never alias it — aliasing froze the cone on/off across the
/// facing↔zero transition. The `rem_euclid` also folds the ±π wrap
/// (bucket 2048 ≡ 0) so opposite-signed representations of the same
/// heading share a bucket.
pub(super) fn quantize_facing(f: Vec2) -> i32 {
    match normalize_facing(f) {
        None => i32::MIN,
        Some(n) => {
            let ang = f64::from(n.y).atan2(f64::from(n.x));
            let raw = (ang / std::f64::consts::TAU * 2048.0).round() as i32;
            raw.rem_euclid(2048)
        }
    }
}

/// The deck's opacity and light, cached per tile in its [`DeckLayer`].
pub(super) struct CellSampler<'a> {
    pub(super) grid: &'a Grid,
    pub(super) gate: Option<&'a LightGate>,
    pub(super) band: SightBand,
    pub(super) config_gen: u64,
    /// `log2` of the mask's cell span: what turns a mask cell into the
    /// column the grid is actually sampled at.
    pub(super) span_shift: u32,
    pub(super) opacity: &'a mut FastMap<IVec2, OpacityTile>,
    /// Last (tile, tile_key) — shadowcasting has strong tile locality, so
    /// this reuses the FNV mix across the run of cells in the same tile
    /// instead of rehashing every chz version per cell.
    pub(super) key_memo: Option<(IVec2, u64)>,
}

impl CellSampler<'_> {
    fn sample(&mut self, cell: IVec2) -> Sample {
        let (at, idx) = split_cell(cell);
        let key = match self.key_memo {
            Some((t, k)) if t == at => k,
            _ => {
                let k = tile_key(self.grid, self.band, self.config_gen, self.span_shift, at);
                self.key_memo = Some((at, k));
                k
            }
        };
        let tile = self
            .opacity
            .entry(at)
            .or_insert_with(|| OpacityTile::new(key));
        if tile.key != key {
            *tile = OpacityTile::new(key);
        }
        tile.sample(idx, || {
            sample_column(
                self.grid,
                self.band,
                self.gate,
                centre_column(cell, self.span_shift),
            )
        })
    }
}

/// One LOS recompute: recursive shadowcasting (the classic RogueBasin
/// 8-octant algorithm) over the deck's opacity, collecting every
/// LOS-clear cell inside the cone or the peripheral radius that passes
/// the light gate.
///
/// Distances are in MASK cells — [`VisionConfig`]'s own reaches are
/// columns, and dividing them once per scan keeps the span out of the
/// per-cell arithmetic.
pub(super) struct LosScan<'a> {
    pub(super) samples: CellSampler<'a>,
    pub(super) range: f32,
    pub(super) peripheral: f32,
    pub(super) cone_half_angle: f32,
    /// The longer of the two reaches, rounded up.
    pub(super) radius: i32,
    pub(super) origin: IVec2,
    pub(super) facing: Option<Vec2>,
    pub(super) out: &'a mut FastSet<IVec2>,
}

/// Octant transforms: the rows of a matrix from scan to grid offsets.
pub(super) const OCTANTS: [[IVec2; 2]; 8] = [
    [IVec2::X, IVec2::Y],
    [IVec2::Y, IVec2::X],
    [IVec2::NEG_Y, IVec2::X],
    [IVec2::NEG_X, IVec2::Y],
    [IVec2::NEG_X, IVec2::NEG_Y],
    [IVec2::NEG_Y, IVec2::NEG_X],
    [IVec2::Y, IVec2::NEG_X],
    [IVec2::X, IVec2::NEG_Y],
];

impl LosScan<'_> {
    pub(super) fn run(&mut self) {
        // The observer's own cell is always visible (gate-exempt: you
        // know where you stand even in the dark).
        self.out.insert(self.origin);
        for octant in OCTANTS {
            self.cast(1, 1.0, 0.0, octant);
        }
    }

    /// Is a cell at `offset` from the origin (never zero) inside the
    /// facing cone or the peripheral radius?
    fn in_view(&self, offset: IVec2) -> bool {
        let d = offset.as_dvec2().length() as f32;
        if d < self.peripheral {
            return true;
        }
        let Some(facing) = self.facing else {
            return false;
        };
        d < self.range && {
            let cos = (offset.as_vec2() / d).dot(facing);
            cos.clamp(-1.0, 1.0).acos() < self.cone_half_angle
        }
    }

    /// One octant of recursive shadowcasting.
    fn cast(&mut self, row: i32, mut start: f64, end: f64, octant: [IVec2; 2]) {
        if start < end {
            return;
        }
        let r2 = i64::from(self.radius) * i64::from(self.radius);
        let mut new_start = start;
        let mut blocked = false;
        for j in row..=self.radius {
            let dy = -j;
            for dx in -j..=0 {
                let l_slope = (f64::from(dx) - 0.5) / (f64::from(dy) + 0.5);
                let r_slope = (f64::from(dx) + 0.5) / (f64::from(dy) - 0.5);
                if start < r_slope {
                    continue;
                }
                if end > l_slope {
                    break;
                }
                let d = IVec2::new(dx, dy);
                let offset = IVec2::new(d.dot(octant[0]), d.dot(octant[1]));
                let cell = self.origin + offset;
                let here = self.samples.sample(cell);
                // A seen cell counts in full: scaling it toward the cone's
                // rim only left gradient streaks in the memory it became.
                if here.lit && d.as_i64vec2().length_squared() <= r2 && self.in_view(offset) {
                    self.out.insert(cell);
                }
                if blocked {
                    if here.blocked {
                        new_start = r_slope;
                    } else {
                        blocked = false;
                        start = new_start;
                    }
                } else if here.blocked && j < self.radius {
                    blocked = true;
                    self.cast(j + 1, start, l_slope, octant);
                    new_start = r_slope;
                }
            }
            if blocked {
                break;
            }
        }
    }
}

/// Scan one grid column:
/// - **blocked** — any solid voxel in the eye band `[eye_lo, eye_hi]`
///   (LOS occlusion; the band rides the observer's eye, not the deck);
///   a ceiling / floor voxel outside the band never blocks.
/// - **lit** — with a gate, whether it passes the **floor** surface:
///   the first solid at or below `eye_lo` scanning down to the deck
///   floor (a ceiling plate above the eye is NOT the surface — reading
///   its dark underside kept fully-lit rooms permanently unseen). An
///   emissive colour key ANYWHERE in the scanned span counts as lit
///   (ceiling lamps light their cell) without marking it blocked. No
///   gate ⇒ always lit; no floor found under a gate ⇒ dark.
///
/// Borrows the chunk once per z-layer (`chz`) rather than a per-voxel
/// grid probe — a first-fill of a 128² tile was ~340k `voxel_split` +
/// HashMap lookups.
pub(super) fn sample_column(
    grid: &Grid,
    band: SightBand,
    gate: Option<&LightGate>,
    column: IVec2,
) -> Sample {
    let mut blocked = false;
    let mut surface: Option<u8> = None;
    let mut emissive = false;

    let zs = band.z_range();
    for chunk_z in chunk_layers(&zs) {
        let (idx, at) = voxel_split(column.extend(chunk_z * CHUNK_SIZE_Z as i32));
        let Some(vxl) = grid.chunk(idx) else {
            continue;
        };
        let top = voxel_global(idx, UVec3::ZERO).z;
        for z in top.max(*zs.start())..=(top + CHUNK_SIZE_Z as i32 - 1).min(*zs.end()) {
            let iz = (z - top) as u32;
            if !Grid::chunk_voxel_solid(vxl, at.with_z(iz)) {
                continue;
            }
            blocked |= (band.eye_lo..=band.eye_hi).contains(&z);
            if let Some(g) = gate {
                let color = vxl.voxel_color(at.x, at.y, iz);
                emissive |= color.is_some_and(|c| g.emissive_colors.contains(&c.rgb_part()));
                // Floor surface = first solid at or below eye level; skip
                // the ceiling region above the eye.
                if surface.is_none() && z >= band.eye_lo {
                    surface = Some(color.map_or(0x80, |c| (c.0 >> 24) as u8));
                }
            } else if blocked {
                // No gate: once the eye band is occluded there is nothing
                // more to learn from this column.
                return Sample { blocked, lit: true };
            }
        }
    }

    let lit = gate.is_none_or(|g| emissive || surface.is_some_and(|b| g.lit_factor(b) > 0.0));
    Sample { blocked, lit }
}
