//! Occlusion: how much solid a sound crosses on its way to the listener.

use glam::{DVec3, IVec3};
use roxlap_scene::{FogOfWar, Grid, GridId, Rgb, Scene};

use crate::{OPEN_CUTOFF_HZ, material_value};

/// Tuning knobs for [`source_acoustics`]. The defaults are the cave-demo
/// tuning; every field is plain data so hosts can persist or lerp them.
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticsConfig {
    /// Jittered rays per source→listener query, **including** the direct
    /// ray. `1` = direct only; the default `9` (direct + an 8-point ring)
    /// matches the Sound Physics budget and gives soft doorway
    /// transitions. Clamped to at least 1.
    pub rays: u32,
    /// Radius (world/voxel units) of the jitter ring around the source,
    /// perpendicular to the source→listener axis. Roughly "how big is
    /// the emitter": bigger radii leak more around thin edges.
    pub jitter_radius: f64,
    /// Per-voxel absorption: a ray crossing `t` voxels of solid keeps
    /// `exp(-absorption · t)` of its energy. `0.25` ⇒ ~78% through a
    /// 1-voxel wall, ~29% through 5.
    pub absorption_per_voxel: f64,
    /// Lowpass cutoff at full transmission (unoccluded), Hz.
    pub open_cutoff_hz: f32,
    /// Lowpass cutoff at zero transmission (fully buried), Hz.
    pub occluded_cutoff_hz: f32,
    /// Gain applied at zero transmission, decibels (negative). Scales
    /// linearly with `1 - transmission`; distance attenuation is NOT
    /// included (that is the spatial backend's job).
    pub max_occlusion_db: f32,
    /// Fraction of the occlusion gain also applied to the reverb send —
    /// a buried source still excites the room, just less. `0.5` halves
    /// the dB loss on the send relative to the dry path.
    pub send_occlusion_frac: f32,
    /// Hard cap on the marched source→listener distance (world units);
    /// beyond it no rays are cast and the source reports
    /// [`SourceAcoustics::clear`] — distance attenuation is the spatial
    /// backend's job, and a far-away source in open air must NOT come
    /// back muffled. Bounds the DDA cost.
    pub max_distance: f64,
    /// AU2.0 — the host's colour→material terrain map (the SAME map the
    /// renderer's `set_terrain_materials` and the debris system's
    /// fracture tables take), classifying the voxels a thickness ray
    /// crosses. Only consulted when [`absorption`](Self::absorption) is
    /// non-empty.
    pub material_map: Vec<(Rgb, u8)>,
    /// AU2.0 — material id → **effective-thickness multiplier**: a ray
    /// crossing one voxel of a `0.35` material accumulates 0.35 voxels
    /// of muffling (glass/crystal), a `1.0` material the full voxel
    /// (stone — also the default for unmapped materials). **Empty
    /// (the default) keeps the exact legacy arithmetic** — bit-identical
    /// to pre-AU2 output. Interior cells carry no colour in the `.vxl`
    /// format; a ray reuses the last surface colour it crossed (1.0
    /// until the first) — in practice deep interiors are rock, so the
    /// default reads correctly.
    ///
    /// Note the engine-wide convention: colours absent from
    /// [`material_map`](Self::material_map) classify as material `0`,
    /// so an entry for id `0` here re-weights **every unmapped
    /// voxel** — a deliberate global-default knob, not an accident.
    pub absorption: Vec<(u8, f32)>,
}

impl Default for AcousticsConfig {
    fn default() -> Self {
        Self {
            rays: 9,
            jitter_radius: 1.5,
            absorption_per_voxel: 0.25,
            open_cutoff_hz: OPEN_CUTOFF_HZ,
            occluded_cutoff_hz: 800.0,
            max_occlusion_db: -24.0,
            send_occlusion_frac: 0.5,
            max_distance: 128.0,
            material_map: Vec::new(),
            absorption: Vec::new(),
        }
    }
}

/// Occlusion-driven playback parameters for one source→listener pair,
/// produced by [`source_acoustics`]. Feed them to the playback layer
/// with short tweens (~120 ms) — never as raw jumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceAcoustics {
    /// Average transmitted energy across the ray fan, `0..=1`
    /// (`1` = clear line of sound, `0` = buried).
    pub transmission: f32,
    /// Occlusion gain, decibels (`0` when clear, down to
    /// [`AcousticsConfig::max_occlusion_db`]). Excludes distance
    /// attenuation.
    pub gain_db: f32,
    /// Lowpass cutoff for the muffling filter, Hz (log-interpolated
    /// between the config's occluded and open cutoffs).
    pub lowpass_cutoff_hz: f32,
    /// Gain for this source's reverb send, decibels.
    pub reverb_send_db: f32,
}

impl SourceAcoustics {
    /// The parameters of a fully unoccluded source under `cfg`.
    #[must_use]
    pub fn clear(cfg: &AcousticsConfig) -> Self {
        Self {
            transmission: 1.0,
            gain_db: 0.0,
            lowpass_cutoff_hz: cfg.open_cutoff_hz,
            reverb_send_db: 0.0,
        }
    }
}

/// Total **solid path length** (world/voxel units) the straight segment
/// `a → b` crosses, summed over every grid in the scene. This is the
/// thickness building block under [`source_acoustics`]: exact per-cell
/// segment lengths from a voxel DDA against [`roxlap_scene::Grid::voxel_solid`]
/// (a diagonal crossing of a 1-voxel wall correctly reports ~√2).
///
/// Grid transforms — including per-grid `voxel_world_size` — are honoured
/// the same way `Scene::raycast` does it: the segment is rebased into each
/// grid's voxel frame (un-rotate, un-translate, divide by vws), the DDA
/// accumulates a voxel-unit solid length, and that is scaled back by vws to
/// a world length. So a coarse grid's thicker voxels muffle proportionally
/// more. Cost is O(segment length in voxels) per grid — audio queries are
/// short and infrequent, so no chunk-level skip is attempted (noted future
/// optimisation).
#[must_use]
pub fn path_thickness(scene: &Scene, a: DVec3, b: DVec3) -> f64 {
    path_thickness_impl(scene, a, b, None)
}

/// AU2.0 — [`path_thickness`] with **per-material weighting**: each
/// solid cell's segment length is multiplied by its material's
/// absorption factor (`material_map` classifies the cell's colour the
/// way the renderer's terrain map does; `absorption` maps material id
/// → multiplier, unmapped = `1.0`). One voxel of `0.35` glass muffles
/// like 0.35 voxels of stone. The `.vxl` format stores surface colours
/// only, so an interior cell reuses the last surface colour the ray
/// crossed in that grid (weight `1.0` before the first — deep
/// interiors read as rock, which is what they are).
///
/// With an empty `absorption` table this is exactly
/// [`path_thickness`] (same arithmetic, bit-identical).
#[must_use]
pub fn path_thickness_weighted(
    scene: &Scene,
    a: DVec3,
    b: DVec3,
    material_map: &[(Rgb, u8)],
    absorption: &[(u8, f32)],
) -> f64 {
    let weights = (!absorption.is_empty()).then_some(Weights {
        map: material_map,
        table: absorption,
    });
    path_thickness_impl(scene, a, b, weights)
}

/// FW.4 — reveal a heard sound source in the fog of war (decision 6):
/// hearing something behind the back or through a wall lights a temporary
/// "heard" pocket around it. Runs [`source_acoustics`] to measure how
/// much of the source reaches the listener through the geometry, scales
/// `base_loudness` by that transmission, and stamps a heard blob at the
/// source's fog cell via [`FogOfWar::hear_world`].
///
/// - `fog_grid` — the grid the mask is grid-local to (the real / twin
///   grid, which share coordinates); its transform + footprint place the
///   source in the mask.
/// - `base_loudness` — the source's intrinsic loudness: the heard-blob
///   radius a FULLY-audible source (`transmission == 1`) reveals, in the
///   [`FogOfWar`]'s `heard_radius` units.
/// - Returns the transmitted loudness (`base_loudness × transmission`),
///   before [`FogOfWar::hear`] caps the blob radius, so a very loud
///   source can reveal less than this. `0.0` when the source is
///   inaudible (buried, or beyond [`AcousticsConfig::max_distance`]),
///   OUTSIDE the grid footprint (a passing ship's noise doesn't reveal this grid — review #2), or too faint to cover
///   a cell (a barely-audible source reveals nothing rather than a
///   crisp live actor — review #5). A non-zero return means a reveal
///   happened, so a host can gate UI/logic on it (review #8).
///
/// A muffled source (thick wall between) reveals a smaller pocket; a
/// buried one reveals nothing. Distance attenuation is the host's job
/// (fold it into `base_loudness`); this uses occlusion transmission only.
pub fn hear_source(
    scene: &Scene,
    fow: &mut FogOfWar,
    fog_grid: GridId,
    source: DVec3,
    listener: DVec3,
    base_loudness: f32,
    cfg: &AcousticsConfig,
) -> f32 {
    let Some((transform, footprint)) = scene
        .grid(fog_grid)
        .and_then(|g| g.footprint_cells().map(|fp| (g.transform, fp)))
    else {
        return 0.0;
    };
    // `source_acoustics` reports such a source as clear without looking for
    // walls.
    if source.distance(listener) > cfg.max_distance {
        return 0.0;
    }
    let ac = source_acoustics(scene, source, listener, cfg);
    let loudness = base_loudness * ac.transmission;
    if loudness > 0.0 && fow.hear_world(&transform, footprint, source, loudness) {
        loudness
    } else {
        0.0
    }
}

/// Shared walk under [`path_thickness`] / [`path_thickness_weighted`].
fn path_thickness_impl(scene: &Scene, a: DVec3, b: DVec3, weights: Option<Weights<'_>>) -> f64 {
    // `query_grids` skips the fog-of-war twins, which would count walls twice.
    scene
        .query_grids()
        .map(|(_, grid)| {
            let la = grid.transform.world_to_local(a);
            let lb = grid.transform.world_to_local(b);
            // The walk measures in voxels, the total is in world units.
            grid_thickness(grid, la, lb, weights) * grid.transform.voxel_world_size
        })
        .sum()
}

/// The per-material weighting tables.
#[derive(Clone, Copy)]
struct Weights<'a> {
    map: &'a [(Rgb, u8)],
    table: &'a [(u8, f32)],
}

/// Solid path length of the grid-local segment `a → b` through one
/// grid: an Amanatides–Woo cell walk accumulating the in-cell segment
/// length wherever the voxel is solid. Consecutive steps share a
/// one-entry chunk borrow (one HashMap probe per crossed chunk, not
/// per voxel).
fn grid_thickness(grid: &Grid, a: DVec3, b: DVec3, weights: Option<Weights<'_>>) -> f64 {
    let seg = b - a;
    let len = seg.length();
    if len < 1e-9 {
        return 0.0;
    }
    let dir = seg / len;
    // Interior cells have no colour in the `.vxl` format, so they inherit
    // the weight of the last surface cell crossed in this grid.
    let mut weight = 1.0;

    // Ray distance at the next cell boundary, and per cell, on each axis.
    let mut cell = a.floor().as_ivec3();
    let step = dir.signum().as_ivec3();
    let moves = dir.abs().cmpge(DVec3::splat(1e-12));
    let ahead = DVec3::select(dir.cmpgt(DVec3::ZERO), DVec3::ONE, DVec3::ZERO);
    let mut t_max = DVec3::select(moves, (cell.as_dvec3() + ahead - a) / dir, DVec3::INFINITY);
    let t_delta = DVec3::select(moves, dir.abs().recip(), DVec3::INFINITY);

    let mut thickness = 0.0;
    let mut t_prev = 0.0;
    let mut chunk_idx = IVec3::MAX;
    let mut chunk = None;
    // A segment of length L crosses at most ~L+1 boundaries per axis. The
    // +8 absorbs rounding.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_steps = (len * 3.0) as u32 + 8;
    for _ in 0..max_steps {
        let axis = t_max.min_position();
        let t_next = t_max[axis].min(len);
        let (idx, voxel) = roxlap_scene::voxel_split(cell);
        if idx != chunk_idx {
            chunk_idx = idx;
            chunk = grid.chunk(idx);
        }
        if let Some(vxl) = chunk
            && Grid::chunk_voxel_solid(vxl, voxel)
        {
            if let Some(Weights { map, table }) = weights
                && let Some(color) = vxl.voxel_color(voxel.x, voxel.y, voxel.z)
            {
                weight = f64::from(material_value(map, table, color, 1.0));
            }
            // A cell only touched must not turn an infinite weight into NaN.
            if t_next > t_prev {
                thickness += (t_next - t_prev) * weight;
            }
        }
        if t_max[axis] >= len {
            break;
        }
        t_prev = t_next;
        cell[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }
    thickness
}

/// Occlusion parameters for one source heard from `listener`: a fan of
/// [`AcousticsConfig::rays`] thickness rays (the direct segment plus a
/// fixed jitter ring around the **source**, perpendicular to the
/// source→listener axis), each converted to transmitted energy
/// `exp(-absorption · thickness)` and averaged.
///
/// Deterministic — the ring is fixed 45° spokes, no RNG — and pure, so
/// hosts may round-robin sources across ticks freely (the entry doc's
/// ~4 Hz per source cadence).
#[must_use]
pub fn source_acoustics(
    scene: &Scene,
    source: DVec3,
    listener: DVec3,
    cfg: &AcousticsConfig,
) -> SourceAcoustics {
    let seg = listener - source;
    let dist = seg.length();
    // Beyond the march budget (or on top of the listener): report
    // CLEAR, not buried — the backend's distance attenuation owns far
    // sources, and clamping to "muffled" would put a step function at
    // the boundary (a far source in open air is quiet, not lowpassed).
    // A NaN position is clear too.
    if !(1e-9..=cfg.max_distance).contains(&dist) {
        return SourceAcoustics::clear(cfg);
    }
    let dir = seg / dist;

    // A stable perpendicular basis for the jitter ring.
    let helper = if dir.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let u = dir.cross(helper).normalize();
    let v = dir.cross(u);

    let rays = cfg.rays.max(1);
    let energy: f64 = (0..rays)
        .map(|i| {
            let origin = if i == 0 {
                source
            } else {
                let angle = std::f64::consts::TAU * f64::from(i - 1) / f64::from(rays - 1);
                source + (u * angle.cos() + v * angle.sin()) * cfg.jitter_radius
            };
            let thickness = path_thickness_weighted(
                scene,
                origin,
                listener,
                &cfg.material_map,
                &cfg.absorption,
            );
            // An infinite absorption times no solid would be NaN.
            if thickness == 0.0 {
                1.0
            } else {
                (-cfg.absorption_per_voxel * thickness).exp()
            }
        })
        .sum();
    #[allow(clippy::cast_possible_truncation)]
    let transmission = (energy / f64::from(rays)).clamp(0.0, 1.0) as f32;

    // Log-space cutoff interpolation: T = 1 ⇒ open, T = 0 ⇒ occluded.
    let ratio = cfg.open_cutoff_hz / cfg.occluded_cutoff_hz;
    let lowpass_cutoff_hz = cfg.occluded_cutoff_hz * ratio.powf(transmission);
    let gain_db = cfg.max_occlusion_db * (1.0 - transmission);
    SourceAcoustics {
        transmission,
        gain_db,
        lowpass_cutoff_hz,
        reverb_send_db: gain_db * cfg.send_occlusion_frac,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::{GridTransform, VoxColor};

    const STONE: VoxColor = VoxColor(0x80_66_77_88);

    /// A scene with one identity grid; `build` shapes it.
    fn scene_with(build: impl FnOnce(&mut Grid)) -> Scene {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        build(scene.grid_mut(id).expect("grid just added"));
        scene
    }

    /// A y/z-spanning wall of `thick` voxels starting at `x0`, with a
    /// generous extent so jitter rays can't slip around the edges.
    fn wall(grid: &mut Grid, x0: i32, thick: i32) {
        grid.set_rect(
            IVec3::new(x0, 0, 100),
            IVec3::new(x0 + thick - 1, 127, 180),
            Some(STONE),
        );
    }

    #[test]
    fn open_air_is_clear() {
        let scene = scene_with(|_| {});
        let cfg = AcousticsConfig::default();
        let a = source_acoustics(
            &scene,
            DVec3::new(10.0, 40.0, 140.0),
            DVec3::new(60.0, 40.0, 140.0),
            &cfg,
        );
        assert_eq!(a, SourceAcoustics::clear(&cfg));
    }

    /// FW.4 — `hear_source` reveals a heard pocket scaled by transmission:
    /// an open-air source is fully audible; a wall between it and the
    /// listener muffles the reveal; a fully buried source reveals nothing.
    #[test]
    fn hear_source_scales_reveal_by_transmission() {
        use roxlap_scene::{DeckBand, FogOfWar, VisionConfig};
        let deck = DeckBand {
            z_top: 90,
            z_bottom: 200,
        };
        let mk_fow = || FogOfWar::new(VisionConfig::for_decks(vec![deck]));
        let cfg = AcousticsConfig::default();
        let src = DVec3::new(20.5, 5.5, 140.5);
        let listener = DVec3::new(60.0, 5.0, 140.0);
        // A single-chunk footprint so `footprint_cells` covers the source
        // cell (20, 5).
        let footprint = |g: &mut Grid| g.gpu_residency_hint = Some(([0, 0, 0], [1, 1, 1]));

        // Open air → full transmission → full loudness, cell revealed.
        let mut open = Scene::new();
        let gid = open.add_grid(GridTransform::identity());
        footprint(open.grid_mut(gid).unwrap());
        let mut fow = mk_fow();
        let loud = hear_source(&open, &mut fow, gid, src, listener, 1.0, &cfg);
        assert!(loud > 0.0, "open-air source is audible ({loud})");
        // One tick turns the stamped blob into a Heard cell. Observer
        // faces AWAY so (20,5) is not Visible — the heard reveal wins.
        let grid = open.grids().next().expect("one grid").1;
        fow.update(
            grid,
            &roxlap_scene::FowObserver {
                cell: glam::IVec2::new(0, 0),
                facing: -glam::Vec2::X,
                deck: 0,
                eye_z: 102,
            },
            0.1,
        );
        assert_eq!(
            fow.state(0, glam::IVec2::new(20, 5)).0,
            roxlap_scene::CellState::Heard,
            "the heard source lights its cell"
        );

        // A wall between source and listener muffles the reveal.
        let mut walled = Scene::new();
        let wgid = walled.add_grid(GridTransform::identity());
        {
            let g = walled.grid_mut(wgid).unwrap();
            wall(g, 30, 8);
            footprint(g);
        }
        let mut fow2 = mk_fow();
        let loud2 = hear_source(&walled, &mut fow2, wgid, src, listener, 1.0, &cfg);
        assert!(loud2 < loud, "walled source is muffled: {loud2} vs {loud}");

        // A source OUTSIDE the footprint (cell 500, 500) stamps nothing.
        let mut fow3 = mk_fow();
        let out = hear_source(
            &open,
            &mut fow3,
            gid,
            DVec3::new(500.5, 500.5, 140.5),
            listener,
            1.0,
            &cfg,
        );
        assert_eq!(out, 0.0, "off-footprint source reveals nothing");
    }

    /// Beyond `max_distance` nothing is marched, so walls can't be ruled out.
    #[test]
    fn a_source_beyond_max_distance_is_not_heard() {
        use roxlap_scene::VisionConfig;
        let mut scene = scene_with(|g| wall(g, 30, 60));
        let id = scene.grids().next().expect("one grid").0;
        scene.grid_mut(id).expect("grid").gpu_residency_hint = Some(([0; 3], [1; 3]));
        let mut fow = FogOfWar::new(VisionConfig::for_decks(vec![roxlap_scene::DeckBand {
            z_top: 90,
            z_bottom: 200,
        }]));
        let cfg = AcousticsConfig::default();
        let source = DVec3::new(20.5, 5.5, 140.5);
        let mut hear = |distance| {
            let listener = source + DVec3::X * distance;
            hear_source(&scene, &mut fow, id, source, listener, 1.0, &cfg)
        };
        assert!(hear(cfg.max_distance - 1.0) < 1e-3, "buried");
        assert_eq!(hear(cfg.max_distance + 1.0), 0.0, "too far");
    }

    /// Infinite absorption means soundproof, not NaN where a ray crosses no
    /// solid.
    #[test]
    fn infinite_absorption_is_soundproof() {
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let everything = AcousticsConfig {
            absorption_per_voxel: f64::INFINITY,
            ..AcousticsConfig::default()
        };
        let glass = AcousticsConfig {
            material_map: vec![(GLASS.rgb_part(), GLASS_ID)],
            absorption: vec![(GLASS_ID, f32::INFINITY)],
            ..AcousticsConfig::default()
        };
        let open = scene_with(|_| {});
        let walled = scene_with(|g| {
            g.set_rect(
                IVec3::new(30, 0, 100),
                IVec3::new(33, 127, 180),
                Some(GLASS),
            );
        });
        for cfg in [everything, glass] {
            assert_eq!(source_acoustics(&open, src, dst, &cfg).transmission, 1.0);
            assert_eq!(source_acoustics(&walled, src, dst, &cfg).transmission, 0.0);
            // A ray leaving from the wall's surface only touches it.
            let touching = path_thickness_weighted(
                &walled,
                DVec3::new(30.0, 64.0, 140.5),
                src,
                &cfg.material_map,
                &cfg.absorption,
            );
            assert_eq!(touching, 0.0);
        }
        let lost = source_acoustics(&open, DVec3::NAN, dst, &AcousticsConfig::default());
        assert_eq!(lost.transmission, 1.0);
    }

    #[test]
    fn thickness_is_exact_for_perpendicular_and_diagonal_crossings() {
        let scene = scene_with(|g| wall(g, 30, 3));
        // Perpendicular: exactly the wall's 3 voxels.
        let t = path_thickness(
            &scene,
            DVec3::new(10.0, 40.5, 140.5),
            DVec3::new(60.0, 40.5, 140.5),
        );
        assert!((t - 3.0).abs() < 1e-6, "perpendicular thickness: {t}");
        // 45° in the xy plane: path length through 3 voxels of x-extent
        // is 3·√2.
        let t = path_thickness(
            &scene,
            DVec3::new(10.0, 20.5, 140.5),
            DVec3::new(60.0, 70.5, 140.5),
        );
        assert!((t - 3.0 * 2.0f64.sqrt()).abs() < 1e-6, "diagonal: {t}");
    }

    #[test]
    fn thicker_walls_muffle_monotonically() {
        let cfg = AcousticsConfig::default();
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let mut prev = 1.0f32;
        for thick in [1, 2, 5] {
            let scene = scene_with(|g| wall(g, 30, thick));
            let a = source_acoustics(&scene, src, dst, &cfg);
            assert!(
                a.transmission < prev,
                "{thick}-voxel wall must transmit less than the previous ({} vs {prev})",
                a.transmission
            );
            assert!(a.gain_db < 0.0 && a.gain_db >= cfg.max_occlusion_db);
            assert!(a.lowpass_cutoff_hz < cfg.open_cutoff_hz);
            assert!(a.lowpass_cutoff_hz > cfg.occluded_cutoff_hz);
            prev = a.transmission;
        }
    }

    #[test]
    fn doorway_leaks_more_than_sealed_wall() {
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let cfg = AcousticsConfig::default();

        let sealed = scene_with(|g| wall(g, 30, 2));
        let sealed_a = source_acoustics(&sealed, src, dst, &cfg);

        // Same wall with a slot punched just off the direct line. The
        // ring converges toward the listener, so at the wall plane
        // (40% of the way) the ±1.5 jitter has shrunk to ±0.9 voxels:
        // the slot at cell y=63 (z 139..141) is inside that reach for
        // the three −y spokes while the direct ray still hits rock.
        let doorway = scene_with(|g| {
            wall(g, 30, 2);
            g.set_rect(IVec3::new(30, 63, 139), IVec3::new(31, 63, 141), None);
        });
        let door_a = source_acoustics(&doorway, src, dst, &cfg);
        assert!(
            door_a.transmission > sealed_a.transmission,
            "doorway must leak: {} vs sealed {}",
            door_a.transmission,
            sealed_a.transmission
        );
        assert!(
            door_a.transmission < 1.0,
            "off-axis doorway is not fully clear"
        );
    }

    #[test]
    fn cross_chunk_wall_counts_once() {
        // Wall straddling the x = 128 chunk seam: thickness must not
        // double-count or drop the seam cell.
        let scene = scene_with(|g| {
            g.set_rect(
                IVec3::new(126, 0, 100),
                IVec3::new(129, 255, 180),
                Some(STONE),
            );
        });
        let t = path_thickness(
            &scene,
            DVec3::new(100.0, 64.5, 140.5),
            DVec3::new(160.0, 64.5, 140.5),
        );
        assert!((t - 4.0).abs() < 1e-6, "seam-straddling wall: {t}");
    }

    #[test]
    fn cross_grid_thickness_sums() {
        // Two grids, one wall each, both crossed by the same segment.
        let mut scene = Scene::new();
        let id_a = scene.add_grid(GridTransform::identity());
        wall(scene.grid_mut(id_a).expect("grid a"), 20, 2);
        let id_b = scene.add_grid(GridTransform::at(DVec3::new(20.0, 0.0, 0.0)));
        wall(scene.grid_mut(id_b).expect("grid b"), 20, 2); // world x = 40..42
        let t = path_thickness(
            &scene,
            DVec3::new(10.0, 64.5, 140.5),
            DVec3::new(60.0, 64.5, 140.5),
        );
        assert!((t - 4.0).abs() < 1e-6, "two 2-voxel walls: {t}");
    }

    #[test]
    fn beyond_max_distance_reports_clear_not_buried() {
        // Distance attenuation belongs to the spatial backend: past the
        // march budget a source must NOT come back muffled (that would
        // put a lowpass step function at the boundary).
        let scene = scene_with(|g| wall(g, 30, 5));
        let cfg = AcousticsConfig::default();
        let a = source_acoustics(
            &scene,
            DVec3::new(10.0, 64.0, 140.5),
            DVec3::new(10.0 + cfg.max_distance + 10.0, 64.0, 140.5),
            &cfg,
        );
        assert_eq!(a, SourceAcoustics::clear(&cfg));
    }

    #[test]
    fn rotated_grid_thickness_is_world_true() {
        use glam::{DQuat, DVec3};
        // A grid rotated 90° about world Z, placed so its local wall
        // (3 voxels along local x) lands across the world-Y axis: the
        // rebased segment must report the same world-true 3 voxels.
        let mut scene = Scene::new();
        let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let id = scene.add_grid(GridTransform {
            origin: DVec3::new(0.0, 0.0, 0.0),
            rotation: rot,
            voxel_world_size: 1.0,
        });
        wall(scene.grid_mut(id).expect("rotated grid"), 30, 3);
        // Local +x maps to world +y: the local x = 30..33 wall lies at
        // world y = 30..33 (local y spans map to world -x). Probe along
        // world +y through it; local y = 40 ⇒ world x = -40.
        let t = path_thickness(
            &scene,
            DVec3::new(-40.5, 10.0, 140.5),
            DVec3::new(-40.5, 60.0, 140.5),
        );
        assert!(
            (t - 3.0).abs() < 1e-6,
            "rotated-grid wall must stay 3 world voxels thick: {t}"
        );
        // Control: the same segment misses the wall in an identity grid.
        let control = scene_with(|g| wall(g, 30, 3));
        let t = path_thickness(
            &control,
            DVec3::new(-40.5, 10.0, 140.5),
            DVec3::new(-40.5, 60.0, 140.5),
        );
        assert!(t.abs() < 1e-9, "identity control must miss: {t}");
    }

    #[test]
    fn scaled_grid_thickness_is_world_scaled() {
        // SC — a vws=2.0 grid: its voxels are 2× the world size, so a wall of
        // 3 local voxels muffles 6 WORLD units of solid. Local x 30..32 → world
        // x 60..66; local y 0..127 → world y 0..254; local z 100..180 → world
        // z 200..360. A world +x probe through it must report 6, not 3.
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
        wall(scene.grid_mut(id).expect("scaled grid"), 30, 3);
        let t = path_thickness(
            &scene,
            DVec3::new(40.0, 80.0, 280.0),
            DVec3::new(140.0, 80.0, 280.0),
        );
        assert!(
            (t - 6.0).abs() < 1e-6,
            "vws=2 wall of 3 voxels must be 6 world units thick: {t}"
        );
    }

    #[test]
    fn empty_chunk_bottom_plane_is_acoustically_air() {
        // CT.2 — inverted from `bedrock_plane_counts_as_solid_documented`:
        // the z=255 bedrock placeholder is retired (empty chunks seed
        // as sentinel columns), so a ray along the old bedrock plane
        // accumulates NO thickness and the `grid_thickness` caveat is
        // gone.
        let scene = scene_with(|g| {
            g.ensure_chunk(IVec3::ZERO);
        });
        let t = path_thickness(
            &scene,
            DVec3::new(10.0, 64.0, 255.5),
            DVec3::new(20.0, 64.0, 255.5),
        );
        assert!(
            t.abs() < 1e-9,
            "empty chunk must be acoustically transparent, got thickness {t}"
        );
    }

    #[test]
    fn one_ray_through_a_wall_gives_exact_values() {
        let scene = scene_with(|g| wall(g, 30, 4));
        let cfg = AcousticsConfig {
            rays: 1,
            absorption_per_voxel: std::f64::consts::LN_2 / 4.0,
            ..AcousticsConfig::default()
        };
        let src = DVec3::new(10.0, 64.5, 140.5);
        let a = source_acoustics(&scene, src, src + DVec3::X * 50.0, &cfg);
        // Half of the energy is left; the cutoff is halfway in octaves.
        assert!((a.transmission - 0.5).abs() < 1e-6, "{a:?}");
        assert!((a.gain_db + 12.0).abs() < 1e-4, "{a:?}");
        assert!((a.reverb_send_db + 6.0).abs() < 1e-4, "{a:?}");
        assert!((a.lowpass_cutoff_hz - 4000.0).abs() < 0.1, "{a:?}");
    }

    /// A diagonal ray crosses more cells than its length in voxels.
    #[test]
    fn a_long_diagonal_reaches_the_wall_at_its_end() {
        let scene = scene_with(|g| {
            g.set_rect(IVec3::splat(190), IVec3::new(210, 210, 192), Some(STONE));
        });
        let t = path_thickness(&scene, DVec3::splat(1.5), DVec3::splat(200.5));
        assert!((t - 3.0 * 3.0f64.sqrt()).abs() < 1e-6, "{t}");
    }

    /// The drawn copy of a grid under fog of war is not a second wall.
    #[test]
    fn a_fog_of_war_twin_is_not_heard() {
        let mut scene = scene_with(|g| wall(g, 30, 3));
        let twin = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(twin).expect("twin");
        wall(grid, 30, 3);
        grid.presentation_only = true;
        let src = DVec3::new(10.0, 40.5, 140.5);
        let t = path_thickness(&scene, src, src + DVec3::X * 50.0);
        assert!((t - 3.0).abs() < 1e-6, "{t}");
    }

    #[test]
    fn deterministic() {
        let scene = scene_with(|g| wall(g, 30, 2));
        let cfg = AcousticsConfig::default();
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let a = source_acoustics(&scene, src, dst, &cfg);
        let b = source_acoustics(&scene, src, dst, &cfg);
        assert_eq!(a, b);
    }

    // ---------- AU2.0: per-material absorption ----------

    const GLASS: VoxColor = VoxColor(0x80_40_C0_E0);
    const GLASS_ID: u8 = 7;

    /// A thin (1-voxel-tall) wall at the ray height, `thick` voxels
    /// along x — every cell is a surface cell, so every crossing
    /// samples a colour (no carry-forward in play).
    fn thin_wall(grid: &mut Grid, x0: i32, thick: i32, c: VoxColor) {
        grid.set_rect(
            IVec3::new(x0, 0, 140),
            IVec3::new(x0 + thick - 1, 127, 140),
            Some(c),
        );
    }

    /// Empty tables route through the exact legacy arithmetic:
    /// `path_thickness_weighted` equals `path_thickness` bit-for-bit,
    /// and a config with a map but no absorption is byte-identical to
    /// the default.
    #[test]
    fn empty_tables_are_bit_identical() {
        let scene = scene_with(|g| wall(g, 30, 3));
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let plain = path_thickness(&scene, src, dst);
        let weighted =
            path_thickness_weighted(&scene, src, dst, &[(GLASS.rgb_part(), GLASS_ID)], &[]);
        assert_eq!(
            plain.to_bits(),
            weighted.to_bits(),
            "empty absorption = legacy path"
        );

        let cfg = AcousticsConfig {
            material_map: vec![(GLASS.rgb_part(), GLASS_ID)],
            ..AcousticsConfig::default()
        };
        let a = source_acoustics(&scene, src, dst, &AcousticsConfig::default());
        let b = source_acoustics(&scene, src, dst, &cfg);
        assert_eq!(a, b, "map without absorption changes nothing");
    }

    /// A glass wall muffles less than the same wall in stone: the
    /// weighted thickness scales by the absorption factor (all cells
    /// are surface cells here), and the transmission rises with it.
    #[test]
    fn glass_wall_transmits_more_than_stone() {
        let scene = scene_with(|g| thin_wall(g, 30, 4, GLASS));
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let map = [(GLASS.rgb_part(), GLASS_ID)];
        let table = [(GLASS_ID, 0.3f32)];

        let plain = path_thickness(&scene, src, dst);
        let weighted = path_thickness_weighted(&scene, src, dst, &map, &table);
        assert!((plain - 4.0).abs() < 1e-6, "4 voxels of wall: {plain}");
        assert!(
            (weighted - plain * 0.3).abs() < 1e-6,
            "glass counts at 0.3×: {weighted} vs {plain}"
        );

        let mut cfg = AcousticsConfig::default();
        let base = source_acoustics(&scene, src, dst, &cfg);
        cfg.material_map = map.to_vec();
        cfg.absorption = table.to_vec();
        let glass = source_acoustics(&scene, src, dst, &cfg);
        assert!(
            glass.transmission > base.transmission,
            "glass passes more sound: {} vs {}",
            glass.transmission,
            base.transmission
        );
        // An unmapped material keeps stone weight: same wall colour but
        // an absorption table for a DIFFERENT id changes nothing.
        cfg.absorption = vec![(GLASS_ID + 1, 0.3)];
        let unmapped = source_acoustics(&scene, src, dst, &cfg);
        assert_eq!(unmapped.transmission, base.transmission);
    }

    /// Manual perf probe (release, `--ignored --nocapture`) — the AU2
    /// profiling debt: the cost of `source_acoustics` and
    /// `probe_cavity` with the material tables ACTIVE vs empty, on a
    /// wall-heavy scene (the per-cell `voxel_color` slab walk is the
    /// suspect).
    #[test]
    #[ignore = "manual perf probe — cargo test -p roxlap-audio --release weighted_tables_probe -- --ignored --nocapture"]
    fn weighted_tables_probe() {
        let scene = scene_with(|g| {
            for x in [20, 30, 40, 50] {
                wall(g, x, 3);
            }
        });
        let src = DVec3::new(10.0, 64.0, 140.5);
        let dst = DVec3::new(60.0, 64.0, 140.5);
        let plain_cfg = AcousticsConfig::default();
        let glass_cfg = AcousticsConfig {
            material_map: vec![(GLASS.rgb_part(), GLASS_ID)],
            absorption: vec![(GLASS_ID, 0.35)],
            ..AcousticsConfig::default()
        };
        const N: u32 = 1_000;
        let time = |cfg: &AcousticsConfig| {
            let t0 = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(source_acoustics(&scene, src, dst, cfg));
            }
            t0.elapsed() / N
        };
        eprintln!(
            "source_acoustics, 4 walls, tables empty:  {:?}",
            time(&plain_cfg)
        );
        eprintln!(
            "source_acoustics, 4 walls, tables ACTIVE: {:?}",
            time(&glass_cfg)
        );

        let cav_plain = crate::CavityConfig::default();
        let cav_glass = crate::CavityConfig {
            material_map: vec![(GLASS.rgb_part(), GLASS_ID)],
            damping_override: vec![(GLASS_ID, 0.1)],
            ..crate::CavityConfig::default()
        };
        let listener = DVec3::new(25.0, 64.0, 140.5);
        let time_cav = |cfg: &crate::CavityConfig| {
            let t0 = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(crate::probe_cavity(&scene, listener, cfg));
            }
            t0.elapsed() / N
        };
        eprintln!("probe_cavity, tables empty:  {:?}", time_cav(&cav_plain));
        eprintln!("probe_cavity, tables ACTIVE: {:?}", time_cav(&cav_glass));
    }

    /// A ray descending through a tall run: only the run's surface
    /// cells carry colour (`.vxl` stores surface lists); the interior
    /// inherits the last surface colour crossed — a glass monolith
    /// stays glass all the way down.
    #[test]
    fn interior_inherits_surface_colour() {
        let scene = scene_with(|g| {
            g.set_rect(
                IVec3::new(40, 60, 100),
                IVec3::new(44, 68, 180),
                Some(GLASS),
            );
        });
        // Precondition: mid-run cells really are colour-less interior.
        let g = scene.grids().next().expect("one grid").1;
        assert_eq!(
            g.voxel_color(IVec3::new(42, 64, 140)),
            None,
            "test premise: interior cells carry no colour"
        );

        let src = DVec3::new(42.5, 64.5, 90.0); // above the monolith
        let dst = DVec3::new(42.5, 64.5, 140.0); // buried inside it
        let map = [(GLASS.rgb_part(), GLASS_ID)];
        let table = [(GLASS_ID, 0.3f32)];
        let plain = path_thickness(&scene, src, dst);
        let weighted = path_thickness_weighted(&scene, src, dst, &map, &table);
        assert!((plain - 40.0).abs() < 1e-6, "40 buried voxels: {plain}");
        assert!(
            (weighted - plain * 0.3).abs() < 1e-6,
            "interior inherited the glass surface weight: {weighted}"
        );
    }
}
