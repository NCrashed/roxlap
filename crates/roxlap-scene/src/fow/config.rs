//! The tuning of a fog of war: decks, vision reach, light gate and fades.

use roxlap_formats::color::Rgb;

#[cfg(doc)]
use super::{FogOfWar, FowObserver};
use crate::CHUNK_SIZE_XY;

/// One deck's z extent, grid-local, inclusive, z-down (`z_top` is the
/// ceiling — numerically the smallest z). The caller derives these
/// from the same levels as CA's deck clips. The eye-level opacity band
/// is NOT here — it rides the observer ([`FowObserver::eye_z`]) so LOS
/// tracks the character's real eye over uneven ground (stairs, ramps,
/// boulders, furniture) instead of a fixed floor-relative slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeckBand {
    /// Ceiling z (inclusive, smallest value).
    pub z_top: i32,
    /// Floor z (inclusive, largest value) — the light gate scans down
    /// to here for the surface brightness sample.
    pub z_bottom: i32,
}

impl DeckBand {
    /// Does grid-local `z` fall inside this deck's `[z_top, z_bottom]`?
    #[must_use]
    pub fn contains_z(&self, z: i32) -> bool {
        (self.z_top..=self.z_bottom).contains(&z)
    }
}

/// Decision 5 — light gates vision: a cell is Visible only when
/// [`Self::lit_factor`] of its surface is above zero. Samples the **baked** brightness
/// byte (colour high byte) of the first solid voxel scanning down from
/// `eye_top` to the deck floor; emissive colour keys count as fully
/// lit anywhere in that scan. Dynamic point lights are not sampled in
/// v1.
#[derive(Debug, Clone, PartialEq)]
pub struct LightGate {
    /// Baked-brightness byte at/above which the cell is fully lit
    /// (bakes centre around `0x80` neutral).
    pub lit_brightness: u8,
    /// Soft knee below the threshold: brightness in
    /// `[lit_brightness - softness, lit_brightness]` scales visibility
    /// linearly. `0` = hard cut.
    pub softness: u8,
    /// Colour keys (brightness-stripped, the engine's colour→material
    /// map convention) treated as self-lit — emissive strips keep
    /// their cell visible in a pitch-dark corridor.
    pub emissive_colors: Vec<Rgb>,
}

impl LightGate {
    /// Visibility factor `0..=1` for a surface of baked brightness
    /// `b`.
    #[must_use]
    pub fn lit_factor(&self, b: u8) -> f32 {
        if b >= self.lit_brightness {
            return 1.0;
        }
        if self.softness == 0 {
            return 0.0;
        }
        let knee = self.lit_brightness.saturating_sub(self.softness);
        if b <= knee {
            return 0.0;
        }
        f32::from(b - knee) / f32::from(self.softness)
    }
}

/// All FW tuning in one place. Geometry fields are in cells (mip-0
/// voxels) and radians; rates are intensity units (`0..=63`) per
/// second. The styling knobs at the bottom are read by the renderers
/// from FW.2 on — unread in FW.0.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// Half-angle of the facing cone, radians.
    pub cone_half_angle: f32,
    /// Angular taper band inside the half-angle, radians. Has no effect:
    /// a seen cell is always recorded at full intensity.
    pub cone_taper: f32,
    /// Facing-cone reach, cells.
    pub range: f32,
    /// 360° close-range vision, cells (an observer is never blind in
    /// their own back at arm's length).
    pub peripheral_range: f32,
    /// Radial taper band inside heard-blob radii, cells.
    pub edge_taper: f32,
    /// The decks, index-aligned with [`FowObserver::deck`] and every
    /// per-deck query. Must stay the same length across
    /// [`FogOfWar::set_config`] calls (layers are keyed by index).
    pub decks: Vec<DeckBand>,
    /// How many grid columns one mask cell spans, per axis. `1` (the
    /// default) is a mask cell per column — what a hull wants, where a
    /// voxel is about ten centimetres and a crewman peers round a
    /// doorframe.
    ///
    /// **What the fog can resolve, told apart from what the grid can.**
    /// A strategy map's voxels are a texture, not a unit of thought: an
    /// outdoor grid at sixteen columns to the cell asks the shadowcast
    /// for two hundred and fifty six times the cells it needs, and
    /// recomputes the lot whenever an observer crosses a *column* —
    /// sixteen times per cell walked. Both of those are the span, not
    /// the sight radius, and both come back by a factor of `span²`.
    ///
    /// Every coordinate crossing this module's surface stays a grid
    /// column — the span is a resolution, not a change of frame — so a
    /// caller sets it and nothing else moves. What it costs is the
    /// obvious thing: the fog's edge steps in blocks of `span`, and a
    /// column's state is its block's.
    ///
    /// Rounded down to a power of two in `1..=`[`CHUNK_SIZE_XY`], so a
    /// mask cell never straddles two chunks.
    ///
    /// [`CHUNK_SIZE_XY`]: crate::CHUNK_SIZE_XY
    pub cell_span: u32,
    /// Whether never-seen ground on the observer's OWN deck is drawn as
    /// opaque black instead of being treated as air.
    ///
    /// Default `false`, which is the first-person reading: you are inside
    /// a hull, so unexplored floor is a hole and the ray carries on to the
    /// wall behind it. Seen from above and outdoors that same hole shows
    /// the **sky** through the ground, which reads as missing terrain
    /// rather than as unknown terrain. A strategy map wants the other
    /// answer — Warcraft III's black mask — and gets it by setting this.
    ///
    /// Unseen ground on a deck *below* the observer is already occluded
    /// this way regardless, for the same reason at a smaller scale: it
    /// stops a stairwell being a bright hole down through the floor.
    pub unseen_occludes: bool,
    /// Decision 5 — `None` = geometric visibility only.
    pub light_gate: Option<LightGate>,
    /// Intensity rise rate toward a Heard target. Visible cells snap to
    /// full.
    pub fade_in: f32,
    /// Intensity fall rate when leaving sight, down to
    /// `memory_intensity`.
    pub fade_out: f32,
    /// Where a freshly-demoted Memory cell settles before slow decay.
    pub memory_intensity: u8,
    /// Decision 7 — slow decay rate from `memory_intensity` toward
    /// `memory_floor`. `0` = memories never fade.
    pub memory_decay: f32,
    /// Decayed-memory minimum intensity — old memories stay barely
    /// readable rather than vanishing back to Unseen.
    pub memory_floor: u8,
    /// Heard-blob radius in cells per unit of loudness.
    pub heard_radius: f32,
    /// Seconds a heard blob stays live before fading out.
    pub heard_duration: f32,
    /// FW.2+ styling: Memory/Heard brightness multiplier.
    pub memory_dim: f32,
    /// FW.2+ styling: Memory/Heard desaturation amount `0..=1`.
    pub memory_desaturate: f32,
}

impl VisionConfig {
    /// Defaults tuned for ship scale (~1 voxel ≈ 10 cm): a 120° cone
    /// reaching 96 cells, 12-cell peripheral, light gate off.
    #[must_use]
    pub fn for_decks(decks: Vec<DeckBand>) -> Self {
        Self {
            cone_half_angle: 1.05,
            cone_taper: 0.12,
            range: 96.0,
            peripheral_range: 12.0,
            edge_taper: 4.0,
            decks,
            cell_span: 1,
            unseen_occludes: false,
            light_gate: None,
            fade_in: 240.0,
            fade_out: 120.0,
            memory_intensity: 26,
            memory_decay: 0.8,
            memory_floor: 10,
            heard_radius: 10.0,
            heard_duration: 1.5,
            memory_dim: 0.45,
            memory_desaturate: 0.6,
        }
    }

    /// Index of the deck whose `[z_top, z_bottom]` contains grid-local
    /// `z` (the head-follow deck pick, CA round-3 convention: feed the
    /// HEAD z, not the feet).
    #[must_use]
    pub fn deck_for_z(&self, z: i32) -> Option<usize> {
        self.decks.iter().position(|d| d.contains_z(z))
    }
}

/// The validated [`VisionConfig::cell_span`] as a shift.
///
/// Rounded DOWN to a power of two and capped at the chunk width, so a
/// mask cell is always a whole number of columns and never straddles two
/// chunks -- the twin's copy list and the opacity tiles both index by
/// chunk, and a cell across a seam would belong to two of them.
pub(super) fn span_shift_of(config: &VisionConfig) -> u32 {
    let span = config.cell_span.clamp(1, CHUNK_SIZE_XY);
    // `ilog2` of a non-power-of-two rounds down, which is the clamp.
    span.ilog2()
}
