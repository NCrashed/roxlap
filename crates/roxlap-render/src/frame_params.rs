//! What one frame is rendered with.
use crate::{AerialFog, LightRig, OpticastSettings, RenderOptions, Rgb, Sky, VolumetricLight};

/// Per-frame inputs both backends consume. The host builds the
/// [`OpticastSettings`] (it owns scan distance, projection etc.); the
/// facade does everything else (pool config, sky fill, render,
/// present).
///
/// **Both backends derive their projection from
/// [`settings`](Self::settings)** (QE.2a): the vertical field of view
/// is `2·atan(yres/2 / hz)` and the GPU outer-DDA step budget follows
/// [`OpticastSettings::max_scan_dist`], so the two backends can no
/// longer disagree about what they show. Pick an explicit FOV with
/// [`OpticastSettings::with_fov_y`].
///
/// `#[non_exhaustive]`: construct with [`FrameParams::new`] and
/// override fields — a future field addition is then not a breaking
/// change (pre-QE.2, every added field broke every host's struct
/// literal).
#[non_exhaustive]
pub struct FrameParams<'a> {
    /// Render settings both backends share: framebuffer geometry +
    /// projection (`hx`/`hy`/`hz`), scan distances, and the mip
    /// ladder. (Named for the CPU renderer it configured first; the
    /// GPU backend derives its FOV + step budget from it too.)
    pub settings: &'a OpticastSettings,
    /// Packed engine sky colour: the CPU sky-miss fill + skycast, and
    /// the clear colour if no scene renders.
    pub sky_color: Rgb,
    /// Optional sky panorama for the CPU rasterizer's sky sampling.
    pub sky: Option<&'a Sky>,
    /// Packed distance fog colour, also the downward colour of aerial fog.
    pub fog_color: Rgb,
    /// Full-fog distance (world voxels). Non-positive disables fog.
    pub fog_max_scan_dist: i32,
    /// Optional sky and height profile. `None` preserves linear constant-colour fog.
    pub aerial_fog: Option<AerialFog>,
    /// Optional world-space solar shadow pair for non-emissive terrain.
    pub projected_sun: Option<roxlap_core::projected_sun::ProjectedSun<'a>>,
    /// CPU: treat z=255 as air (avoids the S1.X bedrock path for
    /// out-of-bounds cameras).
    pub treat_z_max_as_air: bool,
    /// Whether to draw the renderer's sprites this frame. Both backends
    /// draw KV6 sprites flat-lit (the clean-room DDA sprite raycaster on
    /// CPU; uploaded model colours on GPU), so no host-supplied lighting
    /// is needed — this is just the on/off opt-in. `false` skips sprite
    /// drawing.
    pub draw_sprites: bool,
    /// Per-face directional shading for the voxel grids — voxlap's
    /// `setsideshades(top, bot, left, right, up, down)`, the grid-scan
    /// analogue of [`draw_sprites`](Self::draw_sprites). Each
    /// entry darkens the faces pointing that way; the host typically
    /// passes its engine's `side_shades()`. The default `[0; 6]` keeps
    /// `sideshademode` off (no per-side shading), so existing hosts and
    /// the oracle goldens are unaffected. Applied each frame by **both**
    /// backends: the CPU rasteriser via `gcsub`, and the GPU scene-DDA
    /// pass by darkening a hit voxel's brightness by the hit face's
    /// shade (the face taken from the DDA's last-stepped axis).
    pub side_shades: [i8; 6],
    /// Dynamic lighting (stages DL + SL) — runtime sun + point + spot
    /// lights + stylized shadows, applied by **both** backends (GPU
    /// shaders since DL; the CPU renderer since CPU.1/CPU.2). `None`
    /// (the default for hosts that don't set it) ⇒ exactly the pre-DL
    /// render, both backends. The baked brightness byte is
    /// reinterpreted as the ambient/AO channel; direct light composites
    /// on top (`albedo*ambient + Σ direct`).
    pub lights: Option<LightRig<'a>>,
    /// Optional underwater projection for lit terrain and sprites.
    /// Requires a light rig, which may be [`LightRig::default()`].
    pub caustics: Option<roxlap_core::Caustics>,
    /// GPU scattering in air from shadow-casting lights. Disabled by default.
    pub volumetric_light: Option<VolumetricLight>,
    /// WT.2 — full-screen colour tint ([`Tint`]), applied by **both**
    /// backends in the resolve step at the logical resolution: after
    /// the SSAA downfilter, BEFORE posterize (grade first, quantize
    /// after — the reduced palette stays palette-shaped under the
    /// tint). The canonical use is the underwater look — lerp toward
    /// a deep blue-green while
    /// [`CharacterBody::eye_in_water`](roxlap_scene::CharacterBody::eye_in_water)
    /// — but it is a general grade hook (damage flash, night vision).
    /// `None` (the default) is byte-identical to the pre-WT.2 output.
    pub tint: Option<Tint>,
    /// OC.0 — camera-relative occlusion cutout ([`ViewCutout`]) for
    /// third-person play: walls between the camera and a world-space
    /// **focus point** (the controlled character) become air inside a
    /// screen-space circular keyhole around the projected focus, its
    /// rim a smooth deterministic funnel — the classic BG3/Divinity
    /// cutout. Both backends. Per-frame VIEW state (follows the
    /// camera), unlike the
    /// grid-state deck clip (`Grid::z_clip`, stage CA): primary rays
    /// only — the cut wall keeps casting shadows, keeps blocking
    /// audio/pathing/gameplay raycasts, keeps its collision. Composes
    /// with the deck clip. `None` (the default) is byte-identical to
    /// the pre-OC output.
    pub view_cutout: Option<ViewCutout>,
    /// FW.2 — fog-of-war styling for one grid (the known twin): its
    /// [`GridId`](roxlap_scene::GridId) plus the
    /// [`FogOfWar`](roxlap_scene::FogOfWar) mask to style it with. Only that grid's
    /// hits are dimmed / desaturated / hidden by the observer's
    /// knowledge; every other grid renders normally. CPU path (stage
    /// FW.2); the GPU path lands in FW.3. `None` (the default) is
    /// byte-identical.
    pub fow: Option<(roxlap_scene::GridId, &'a roxlap_scene::FogOfWar)>,
}

impl<'a> FrameParams<'a> {
    /// Frame params with sensible defaults for everything except
    /// [`settings`](Self::settings) (which the host owns): the default
    /// sky colour ([`RenderOptions::clear_sky`]'s default), no
    /// panorama, CPU fog off, sprites on, no per-side shading, no
    /// dynamic lights. Both backends' projection comes from
    /// `settings` (see the struct docs).
    ///
    /// `treat_z_max_as_air` defaults to `true` (what every demo passes;
    /// out-of-bounds cameras skip the bedrock path). Hosts that want
    /// the pre-QE literal-struct behaviour set it back to `false`.
    ///
    /// Every field stays public — construct with `new` and override
    /// what differs:
    ///
    /// ```ignore
    /// let mut fp = FrameParams::new(&settings);
    /// fp.sky = Some(&sky);
    /// fp.lights = Some(rig);
    /// ```
    #[must_use]
    pub fn new(settings: &'a OpticastSettings) -> Self {
        let default_sky = RenderOptions::default().clear_sky;
        Self {
            settings,
            sky_color: default_sky,
            sky: None,
            fog_color: default_sky,
            fog_max_scan_dist: 0,
            aerial_fog: None,
            projected_sun: None,
            treat_z_max_as_air: true,
            draw_sprites: true,
            side_shades: [0; 6],
            lights: None,
            caustics: None,
            volumetric_light: None,
            tint: None,
            view_cutout: None,
            fow: None,
        }
    }

    /// The vertical field of view both backends render `settings`
    /// with: `2·atan(yres/2 / hz)` — resolution-independent, so it
    /// holds at any window / logical size.
    // Screen dims cast to f32 are bounded by realistic resolutions.
    #[must_use]
    pub fn fov_y_rad(&self) -> f32 {
        2.0 * ((self.settings.yres as f32) * 0.5 / self.settings.hz).atan()
    }

    /// The GPU outer-DDA step budget (chunks) derived from
    /// [`OpticastSettings::max_scan_dist`]: enough chunk steps to cover
    /// the scan distance, plus slack for the entry/exit chunks.
    #[must_use]
    pub fn gpu_outer_steps(&self) -> u32 {
        (self.settings.max_scan_dist.max(1) as u32) / roxlap_scene::CHUNK_SIZE_XY + 4
    }
}

/// OC.0 — a camera-relative "keyhole" through front geometry (stage
/// OC). A cell is hidden iff ALL of: its centre lies inside the view
/// cone that [`radius_px`](Self::radius_px) subtends around the
/// eye→[`focus_world`](Self::focus_world) axis (the reveal distance
/// tapers to zero across the feather band, closing the hole into a
/// smooth funnel), it is closer to the eye than the nearest point of
/// the character column at its own height minus
/// [`margin`](Self::margin), and its grid-local z is above the focus
/// plane (walls cut; the floor in front of the character stays).
///
/// The facade derives everything per frame inside the render call —
/// the pixel radius converts to a cone angle under the frame's own
/// projection, so the circle stays put under fixed-res / SSAA
/// (`radius_px` / `feather_px` are given in **logical** pixels; the
/// angles are resolution-invariant).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCutout {
    /// World-space focus point the keyhole opens around (typically the
    /// controlled character's chest/head). Projected each frame; a
    /// focus at/behind the near plane disables the cutout that frame.
    pub focus_world: [f32; 3],
    /// Keyhole radius in **logical** (post-resolve) pixels — the OUTER
    /// edge; nothing is cut past it.
    pub radius_px: f32,
    /// Width of the radial taper band INSIDE the radius, logical
    /// pixels: the reveal distance scales linearly from full at
    /// `radius − feather` to zero at `radius`, so the keyhole's rim is
    /// a deterministic geometric funnel (no dither — a stochastic edge
    /// read as a noise mosaic on every surface it crossed). Wider =
    /// softer, more conical rim. `<= 0` gives a hard edge.
    pub feather_px: f32,
    /// Reveal margin, world units: how far short of the character
    /// COLUMN the cut stops. The reveal surface hugs the column — the
    /// vertical segment at the focus xy between the focus plane (the
    /// feet) and its mirror above the focus (the head) — so an
    /// obstacle the character stands right behind melts down to the
    /// boots; `margin` keeps a thin shell around the body un-cut.
    pub margin: f32,
    /// Focus-plane bias, world units along grid-local z (z-down:
    /// positive lowers the cutting plane, hiding more; negative
    /// raises it). Tune so doorway lintels cut while the character's
    /// floor stays.
    pub z_bias: f32,
}

impl ViewCutout {
    /// A keyhole with the Boarding demo's tune around `focus_world`
    /// (radius 110 px, feather 24 px, margin 1.5), with the cutting
    /// plane placed just BELOW the focus (`z_bias` +0.5) — so pass a
    /// focus near the character's FEET and the plane lands at floor
    /// level, cutting front walls down to the boots while the floor
    /// stays. Focusing the chest instead needs a positive `z_bias` of
    /// the chest-to-feet distance (the demo: chest focus, bias +6.5);
    /// the original head-level plane left waist-high wall stumps in
    /// front of the character.
    #[must_use]
    pub fn new(focus_world: [f32; 3]) -> Self {
        Self {
            focus_world,
            radius_px: 110.0,
            feather_px: 24.0,
            margin: 1.5,
            z_bias: 0.5,
        }
    }
}

/// OC — the near-plane threshold both backends' cutout folds share
/// (the CPU projection's `NEAR_Z` value): a focus at/behind it
/// disables the keyhole for the frame.
pub(crate) const CUTOUT_NEAR_Z: f64 = 0.0625;

/// OC — the keyhole cone half-angle tangents from the pixel radius +
/// feather and the frame's focal length (all in the SAME pixel
/// units) — the ONE place the radius→angle shape lives; both backend
/// adapters call it, so a drifting hand-copy can't change the hole's
/// shape on one backend only. Returns `(tan_outer, tan_inner)`.
pub(crate) fn cutout_cone_tans(radius_px: f32, feather_px: f32, focal_px: f32) -> (f32, f32) {
    let tan_outer = radius_px.max(0.0) / focal_px;
    let tan_inner = ((radius_px - feather_px).max(0.0) / focal_px).min(tan_outer);
    (tan_outer, tan_inner)
}

/// WT.2 — a full-screen tint: every resolved pixel lerps toward
/// `color` by `strength`. See [`FrameParams::tint`] for where in the
/// pipeline it applies.
///
/// The blend is **integer**: `strength` quantizes to 8 bits and each
/// channel computes `(c·(255−s₈) + t·s₈ + 127) / 255` — the identical
/// arithmetic on both backends, so tinted frames are bit-exact across
/// CPU and GPU by construction (a float lerp + round pair provably
/// drifts ±1 from WGSL `mix` + `pack4x8unorm` on ~2.5% of byte
/// pairs, and driver float contraction is out of our control).
/// Strengths below `1/510` quantize to 0 = off.
///
/// Known seam: overlays ([`SceneRenderer::draw_lines`](crate::SceneRenderer::draw_lines) /
/// [`SceneRenderer::draw_images`](crate::SceneRenderer::draw_images)) rasterise before the resolve on
/// the CPU backend (they are graded with the scene) but after it on
/// the GPU (drawn over the grade at full brightness).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tint {
    /// Target colour, packed `0x00RRGGBB` like every facade colour.
    pub color: Rgb,
    /// Lerp factor, clamped to `0..=1` at use. `0.0` is an identity
    /// (byte-identical to `None`); `1.0` paints the frame flat.
    pub strength: f32,
}

impl Tint {
    /// The wire form both backends consume: packed colour + strength
    /// quantized to `0..=255`. A strength that quantizes to `0` folds
    /// to `None`, so the identity fast paths (skip the whole resolve
    /// pass) stay engaged — the ONE place this fold lives; both
    /// backend adapters call it.
    pub(crate) fn quantized(self) -> Option<(u32, u8)> {
        // Byte quantization of the clamped strength; `as u8` after
        // round is in range by construction.
        let s8 = (self.strength.clamp(0.0, 1.0) * 255.0).round() as u8;
        (s8 > 0).then_some((self.color.0, s8))
    }
}
