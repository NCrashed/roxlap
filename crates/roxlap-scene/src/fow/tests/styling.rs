//! What the renderers get from the mask.

use super::*;

/// A span is a power of two and no wider than a chunk, so a mask
/// cell never straddles the seam a chunk index is taken at. What a
/// caller writes is rounded down to one.
/// Renderers re-upload the mask and re-cull sprites only when these
/// counters move, so a restyle on a quiet frame has to move them.
#[test]
fn set_config_invalidates_renderer_caches() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let obs = observer(IVec2::new(64, 64), Vec2::X);
    fow.update(&g, &obs, 0.0);
    let before = (fow.mask_version(), fow.sprite_epoch());
    let mut restyled = cfg();
    restyled.memory_dim = 0.1;
    fow.set_config(restyled);
    fow.update(&g, &obs, 0.0);
    assert_ne!(fow.mask_version(), before.0);
    assert_ne!(fow.sprite_epoch(), before.1);
}

#[test]
fn mask_version_tracks_changes() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let v0 = fow.mask_version();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let v1 = fow.mask_version();
    assert!(v1 > v0);
    // Same pose, settled fades: nothing changes.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 1.0);
    assert_eq!(fow.mask_version(), v1);
}

#[test]
fn fow_render_verdict_maps_states() {
    use roxlap_core::dda::{FowStyler, FowVerdict};
    let g = open_room();
    let mut fow = seeing_fow();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let styler = FowRender::new(&fow);
    let zc = FLOOR_Z - 1; // inside the deck band, above the floor

    // Seen ahead → Show, dynamic on, full (t == 1 at cone centre).
    match styler.verdict(20, 0, zc) {
        FowVerdict::Show {
            dynamic,
            dim,
            desaturate,
        } => {
            assert!(dynamic);
            assert!((dim - 1.0).abs() < 1e-6, "cone-centre dim {dim}");
            assert!(desaturate.abs() < 1e-6);
        }
        FowVerdict::Hide => panic!("expected Show at the cone centre, got Hide"),
    }
    // Never seen behind → Hide.
    assert_eq!(styler.verdict(-30, 0, zc), FowVerdict::Hide);
}

#[test]
fn fow_render_memory_is_baked_and_dim() {
    use roxlap_core::dda::{FowStyler, FowVerdict};
    let g = open_room();
    let mut fow = seeing_fow();
    let zc = FLOOR_Z - 1;
    // See cell (20,0), then turn away so it becomes Memory.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.5);
    let styler = FowRender::new(&fow);
    match styler.verdict(20, 0, zc) {
        FowVerdict::Show {
            dynamic,
            dim,
            desaturate,
        } => {
            assert!(!dynamic, "memory must skip the dynamic rig");
            assert!(dim < 1.0, "memory must be dimmed, got {dim}");
            assert!(desaturate > 0.0, "memory desaturated");
        }
        FowVerdict::Hide => panic!("expected Show(memory), got Hide"),
    }
}

/// FW.4 — `hides_sprite` shows sprites over Visible cells, hides over
/// Memory/Unseen, never touches off-footprint points (open space,
/// review #1), and uses the observer deck for off-deck z (review #6).
#[test]
fn hides_sprite_by_cell_state() {
    use glam::DVec3;
    let g = open_room();
    let mut fow = seeing_fow();
    let t = GridTransform::identity();
    let fp = (IVec2::new(-128, -128), IVec2::new(128, 128));
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let at = |x: f64, y: f64| DVec3::new(x, y, (FLOOR_Z - 1) as f64 + 0.5);
    // Seen cell ahead → shown.
    assert!(!fow.hides_sprite(&t, fp, at(20.5, 0.5)));
    // Never-seen cell behind (over the footprint) → hidden.
    assert!(fow.hides_sprite(&t, fp, at(-30.5, 0.5)));
    // OUTSIDE the footprint (open space) → NEVER hidden (review #1).
    assert!(!fow.hides_sprite(&t, fp, at(500.5, 0.5)));
    // Off-deck z over a Visible XY → observer-deck fallback → shown
    // (review #6, no pop-out mid-transit).
    assert!(!fow.hides_sprite(&t, fp, DVec3::new(20.5, 0.5, 300.5)));

    // Turn away: the seen cell becomes Memory → now hidden.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.5);
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Memory);
    assert!(
        fow.hides_sprite(&t, fp, at(20.5, 0.5)),
        "memory hides sprites"
    );
}

/// FW.4 perf #1 — `sprite_epoch` bumps when the Visible set changes
/// (a turn) but NOT on an intensity fade (a static settle), so the
/// GPU sprite cull isn't re-run every fade frame.
#[test]
fn sprite_epoch_tracks_visible_set_only() {
    let g = open_room();
    let mut fow = seeing_fow();
    // First sight populates the visible set → epoch moves.
    let e0 = fow.sprite_epoch();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.01);
    let e1 = fow.sprite_epoch();
    assert!(e1 > e0, "seeing new cells bumps sprite_epoch");
    // Same pose, another tick (intensities still fading) → the
    // Visible set is unchanged, so the epoch holds even though the
    // mask version keeps moving.
    let mv = fow.mask_version();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.01);
    assert_eq!(fow.sprite_epoch(), e1, "a fade must not bump sprite_epoch");
    assert!(
        fow.mask_version() >= mv,
        "mask_version still tracks the fade"
    );
    // Turning brings new cells into view → epoch moves again.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::Y), SETTLE);
    assert!(fow.sprite_epoch() > e1, "a turn bumps sprite_epoch");
}

/// FW.3 — `gpu_mask` flattens the sparse per-deck tiles into a dense
/// deck-major, row-major buffer over the requested rectangle; a seen
/// cell lands at the right offset, the rest stay Unseen (0).
#[test]
fn gpu_mask_flattens_seen_cells() {
    let g = open_room();
    let mut fow = seeing_fow();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    // A window covering cells [0,32)² on the single deck.
    let mask = fow.gpu_mask(IVec2::ZERO, 32, 32);
    assert_eq!(mask.decks.len(), 1);
    assert_eq!(mask.decks[0], [80, FLOOR_Z]); // band()'s z_top/z_bottom
    assert_eq!(mask.cells.len(), 32 * 32);
    // Cell (20,0) was seen (Visible) → state bits 6-7 == 2.
    // Index = deck 0 base + y*width + x = 0 + 0*32 + 20.
    assert_eq!(mask.cells[20] >> 6, 2, "seen cell is Visible");
    // Cell (5, 20) far off the +X cone → Unseen (0).
    assert_eq!(mask.cells[20 * 32 + 5], 0, "unseen cell is 0");
}

/// Visual-pass round 6 (#1) — the verdict classifies by the active
/// deck's Z WINDOW: its ceiling (`z_top`) down through the stair/hole
/// shaft (to the next deck's floor, or +∞ for the bottom deck). A
/// stair descending BELOW the band still reads on the deck you stand
/// on; but a voxel ABOVE the ceiling falls back to strict
/// `deck_for_z` (Hidden here, a one-deck config) so the column can't
/// leak. Untracked cells are still gated by the per-(x,y) state.
#[test]
fn fow_render_classifies_by_own_deck() {
    use roxlap_core::dda::{FowStyler, FowVerdict};
    let g = open_room();
    let mut fow = seeing_fow();
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let styler = FowRender::new(&fow);
    // (20, 0) is a seen cell on the single deck (band 80..=100): its
    // own-band z shows LIVE.
    assert!(matches!(
        styler.verdict(20, 0, 90),
        FowVerdict::Show { dynamic: true, .. }
    ));
    // z BELOW the deck floor (100) is a sub-floor shaft → occluded
    // opaque-dark (dim 0), NOT shown or made a sky-hole.
    assert_eq!(
        styler.verdict(20, 0, 200),
        FowVerdict::Show {
            dynamic: false,
            dim: 0.0,
            desaturate: 0.0
        }
    );
    // z ABOVE the deck ceiling (< z_top 80) is transparent (Hide).
    assert_eq!(styler.verdict(20, 0, 0), FowVerdict::Hide);
    // An unseen cell on the active deck is transparent, not occluded.
    assert_eq!(styler.verdict(5, 20, 90), FowVerdict::Hide);
}

/// Visual-pass round 9 (#1) — a deck BELOW the observer occludes
/// opaque-dark when unseen (you don't see through your floor); a deck
/// ABOVE stays transparent (so the deck you're under — the swim —
/// shows through).
#[test]
fn fow_render_below_occludes_above_transparent() {
    use roxlap_core::dda::{FowStyler, FowVerdict};
    let cfg = VisionConfig::for_decks(vec![
        DeckBand {
            z_top: 0,
            z_bottom: 20,
        },
        DeckBand {
            z_top: 30,
            z_bottom: 50,
        },
    ]);
    let mut fow = FogOfWar::new(cfg);
    // Observer on the TOP deck (0, the default), nothing explored.
    // A deck-1 voxel (z=40, BELOW) that's unseen occludes dark…
    assert_eq!(
        FowRender::new(&fow).verdict(0, 0, 40),
        FowVerdict::Show {
            dynamic: false,
            dim: 0.0,
            desaturate: 0.0
        }
    );
    // …while an unseen voxel on the active deck stays transparent.
    assert_eq!(FowRender::new(&fow).verdict(0, 0, 10), FowVerdict::Hide);

    // Descend to deck 1: a deck-0 voxel is now ABOVE → transparent,
    // so a deck overhead never walls the observer in.
    let g = Grid::new(GridTransform::identity());
    let mut obs = observer(IVec2::new(0, 0), Vec2::X);
    obs.deck = 1;
    obs.eye_z = 40;
    fow.update(&g, &obs, SETTLE);
    assert_eq!(FowRender::new(&fow).verdict(9, 9, 10), FowVerdict::Hide);
}

/// Review #5 — the Visible→Memory seam is continuous: a cell at full
/// brightness that just left the cone (state flips to Memory while
/// intensity is still high) must NOT jump straight to `memory_dim` —
/// its dim stays near 1.0 and only decays as intensity fades.
#[test]
fn fow_render_memory_seam_no_pop() {
    use roxlap_core::dda::{FowStyler, FowVerdict};
    let g = open_room();
    let mut fow = seeing_fow();
    let zc = FLOOR_Z - 1;
    let cell = (20, 0);
    // Fully seen (cone centre, intensity == max).
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let dim_visible = match FowRender::new(&fow).verdict(cell.0, cell.1, zc) {
        FowVerdict::Show { dim, .. } => dim,
        FowVerdict::Hide => panic!("seen cell hidden"),
    };
    assert!((dim_visible - 1.0).abs() < 1e-6);

    // Turn away ONE tiny frame: the cell flips to Memory, intensity
    // still high → dim must be ~continuous with the Visible value,
    // not collapsed to memory_dim.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.01);
    assert_eq!(
        fow.state(0, IVec2::new(cell.0, cell.1)).0,
        CellState::Memory
    );
    let dim_memory = match FowRender::new(&fow).verdict(cell.0, cell.1, zc) {
        FowVerdict::Show { dim, dynamic, .. } => {
            assert!(!dynamic, "memory skips the rig");
            dim
        }
        FowVerdict::Hide => panic!("just-seen memory hidden"),
    };
    let memory_dim = fow.config().memory_dim;
    assert!(
        dim_memory > f32::midpoint(1.0, memory_dim),
        "seam pop: dim dropped to {dim_memory} (memory_dim {memory_dim})"
    );
}

/// FW.2 review #8 — the composed `fow = Some` wiring must actually
/// style the twin: an all-Unseen fog HIDES the rendered twin (sky),
/// a fog that saw the room SHOWS it. (The old test compared two
/// identical `fow = None` renders and could never fail.)
#[test]
fn composed_render_fow_some_hides_unseen_shows_seen() {
    use crate::render::{ComposedFrameParams, SceneRenderScratch, render_scene_composed_frame};
    use roxlap_core::{Camera, OpticastSettings};

    // Real room + twin; sync so the twin actually holds the floor.
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut seen = seeing_fow();
    seen.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &seen));
    let twin_id = twin.twin();

    // Top-down camera over the seen floor cells (~x in 5..30).
    let camera = Camera {
        pos: [18.0, 0.0, 60.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    };
    let (w, h) = (48u32, 48u32);
    let settings = OpticastSettings::for_oracle_framebuffer(w, h);
    let render = |fow: Option<(GridId, &FogOfWar)>, scene: &mut Scene| {
        let mut fb = vec![0u32; (w * h) as usize];
        let mut zb = vec![f32::INFINITY; (w * h) as usize];
        let mut scratch = SceneRenderScratch::default();
        let mut params = ComposedFrameParams::new(&camera, &settings);
        params.fow = fow;
        let _ = render_scene_composed_frame(
            &mut fb,
            &mut zb,
            w as usize,
            w,
            h,
            scene,
            &params,
            &mut scratch,
        );
        fb
    };
    let non_sky = |fb: &[u32]| fb.iter().filter(|&&p| p != 0).count();

    // No fog → the twin's floor draws.
    let base = render(None, &mut scene);
    assert!(non_sky(&base) > 0, "the twin floor must render without fog");

    // Fog that saw this area → still drawn (Visible cells).
    let shown = render(Some((twin_id, &seen)), &mut scene);
    assert!(non_sky(&shown) > 0, "seen cells must stay visible");

    // A fresh, never-updated fog → every cell Unseen → Hide → sky.
    let blank = FogOfWar::new(seeing_fow().config().clone());
    let hidden = render(Some((twin_id, &blank)), &mut scene);
    assert_eq!(non_sky(&hidden), 0, "unseen cells must be hidden (sky)");
}
