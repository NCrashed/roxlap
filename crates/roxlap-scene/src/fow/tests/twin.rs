//! The known twin.

use super::*;

/// `attach` must flag the real grid render-excluded and the twin
/// presentation-only, so render/query iterators split them.
#[test]
fn attach_splits_render_and_query_grids() {
    let (mut scene, real) = scene_with_room();
    let twin = FowTwin::attach(&mut scene, real);
    assert!(scene.grid(real).unwrap().render_excluded);
    assert!(scene.grid(twin.twin()).unwrap().presentation_only);

    // Render sees the twin, not the real grid.
    let rendered: Vec<GridId> = scene.render_grids().map(|(id, _)| id).collect();
    assert!(rendered.contains(&twin.twin()));
    assert!(!rendered.contains(&real));

    // Queries see the real grid, not the twin.
    let queried: Vec<GridId> = scene.query_grids().map(|(id, _)| id).collect();
    assert!(queried.contains(&real));
    assert!(!queried.contains(&twin.twin()));
}

/// The real grid stays fully solid to raycasts even while excluded
/// from rendering (sim truth is unchanged).
#[test]
fn excluded_real_grid_still_raycasts() {
    let (mut scene, real) = scene_with_room();
    let _twin = FowTwin::attach(&mut scene, real);
    let hit = scene.raycast(
        DVec3::new(0.5, 0.5, FLOOR_Z as f64 - 5.0),
        DVec3::new(0.0, 0.0, 1.0),
        32.0,
    );
    assert!(hit.is_some(), "real grid must still answer raycasts");
}

/// Copy-on-first-seen: a chunk under a Visible cell is copied into
/// the twin; a never-seen chunk is not.
#[test]
fn sync_copies_only_seen_chunks() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = FogOfWar::new({
        let mut c = VisionConfig::for_decks(vec![fow_deck()]);
        c.range = 40.0;
        c.peripheral_range = 12.0;
        c
    });
    // Observer at origin (chunk 0,0,0) facing +X.
    let real_grid = scene.grid(real).unwrap();
    fow.update(real_grid, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert!(twin.sync(&mut scene, &fow));

    let twin_grid = scene.grid(twin.twin()).unwrap();
    // Seen chunk (0,0,0) copied → floor voxel present.
    assert!(twin_grid.voxel_solid(IVec3::new(20, 0, FLOOR_Z)));
    // A far chunk never in view was never copied.
    assert!(twin_grid.chunk(IVec3::new(4, 4, 0)).is_none());
}

/// Edit behind a wall (unseen chunk) must NOT reach the twin until
/// the observer walks over it.
#[test]
fn edit_behind_wall_invisible_until_seen() {
    let (mut scene, real) = scene_with_room();
    // Extend the floor into chunk (1,0,0) so there's geometry to see.
    scene.grid_mut(real).unwrap().set_rect(
        IVec3::new(128, -8, FLOOR_Z),
        IVec3::new(200, 8, FLOOR_Z),
        Some(VoxColor::rgb(120, 120, 120)),
    );
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = FogOfWar::new({
        let mut c = VisionConfig::for_decks(vec![fow_deck()]);
        c.range = 40.0;
        c
    });
    // See only chunk 0.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    assert!(
        scene
            .grid(twin.twin())
            .unwrap()
            .chunk(IVec3::new(1, 0, 0))
            .is_none()
    );

    // Edit the far (unseen) chunk. Still not in view → twin unchanged.
    scene.grid_mut(real).unwrap().set_voxel(
        IVec3::new(150, 0, FLOOR_Z - 1),
        Some(VoxColor::rgb(255, 0, 0)),
    );
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    assert!(
        scene
            .grid(twin.twin())
            .unwrap()
            .chunk(IVec3::new(1, 0, 0))
            .is_none(),
        "unseen edit must not reach the twin"
    );

    // Walk over so the far chunk is in view → now it copies.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(150, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    let tg = scene.grid(twin.twin()).unwrap();
    assert!(
        tg.voxel_solid(IVec3::new(150, 0, FLOOR_Z - 1)),
        "walked-over edit now seen"
    );
}

/// Re-baking / editing a chunk the observer no longer sees must stay
/// frozen in the twin (memory holds the last-seen look).
#[test]
fn memory_chunk_frozen_after_observer_leaves() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = FogOfWar::new({
        let mut c = VisionConfig::for_decks(vec![fow_deck()]);
        c.range = 40.0;
        c.peripheral_range = 4.0;
        c
    });
    let cell = IVec3::new(20, 0, FLOOR_Z);
    // See it, copy it.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    let seen_color = scene.grid(twin.twin()).unwrap().voxel_color(cell);
    assert!(seen_color.is_some());

    // Turn away (cell → Memory), then repaint the real voxel.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), -Vec2::X),
        0.05,
    );
    scene
        .grid_mut(real)
        .unwrap()
        .set_voxel(cell, Some(VoxColor::rgb(9, 9, 9)));
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), -Vec2::X),
        0.05,
    );
    assert!(twin.sync(&mut scene, &fow));

    // Twin still holds the ORIGINAL colour — the edit is unseen.
    assert_eq!(
        scene.grid(twin.twin()).unwrap().voxel_color(cell),
        seen_color,
        "memory geometry must stay frozen"
    );
}

/// Documents the accepted v1 leak (entry-doc decision 2): an edit in
/// the UNSEEN part of a partially-visible chunk reaches the twin,
/// because sync is chunk-granular.
#[test]
fn chunk_granular_sync_leaks_within_a_seen_chunk() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = FogOfWar::new({
        let mut c = VisionConfig::for_decks(vec![fow_deck()]);
        c.range = 20.0; // sees only part of chunk (0,0,0)
        c.peripheral_range = 4.0;
        c
    });
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));

    // Edit a cell in the SAME chunk but outside the 20-cell view.
    let unseen = IVec3::new(60, 60, FLOOR_Z - 1);
    assert_eq!(fow.state(0, IVec2::new(60, 60)).0, CellState::Unseen);
    scene
        .grid_mut(real)
        .unwrap()
        .set_voxel(unseen, Some(VoxColor::rgb(255, 0, 0)));
    // The chunk is still under visible cells → whole-chunk re-copy.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    assert!(
        scene.grid(twin.twin()).unwrap().voxel_solid(unseen),
        "v1 chunk-granular sync copies the whole chunk (accepted leak)"
    );
}

/// `detach` restores the real grid and removes the twin.
#[test]
fn detach_restores_real_and_removes_twin() {
    let (mut scene, real) = scene_with_room();
    let twin = FowTwin::attach(&mut scene, real);
    let twin_id = twin.twin();
    twin.detach(&mut scene);
    assert!(!scene.grid(real).unwrap().render_excluded);
    assert!(scene.grid(twin_id).is_none());
}

/// The twin is derived state — excluded from snapshots (no wire
/// change); the real grid persists.
#[test]
fn twin_excluded_from_snapshot() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = FogOfWar::new({
        let mut c = VisionConfig::for_decks(vec![fow_deck()]);
        c.range = 40.0;
        c
    });
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    let snap = scene.to_snapshot();
    // Only the real grid is in the snapshot.
    assert_eq!(snap.grids.len(), 1);
    assert_eq!(snap.grids[0].0, real);
}

/// Bug #1/#2 — `attach` sizes the twin's GPU residency hint to the
/// REAL grid's full chunk bbox (so the pool covers the whole ship,
/// and the twin registers even while empty).
#[test]
fn attach_sets_gpu_residency_hint_to_real_bbox() {
    let (mut scene, real) = scene_with_room();
    // Add a chunk on a higher deck so the bbox spans chz 0..1.
    scene
        .grid_mut(real)
        .unwrap()
        .set_voxel(IVec3::new(10, 10, 260), Some(VoxColor::rgb(1, 2, 3)));
    let twin = FowTwin::attach(&mut scene, real);
    let hint = scene.grid(twin.twin()).unwrap().gpu_residency_hint;
    // The room `[-64, 63]²` spans chunks (-1,-1)..(0,0); the extra
    // voxel at z=260 adds chunk (0,0,1). Bbox origin (-1,-1,0),
    // dims (2,2,2).
    assert_eq!(hint, Some(([-1, -1, 0], [2, 2, 2])));
}

/// Bug #3/#7 — evicting a real chunk under a live cell must NOT drop
/// it from the twin (memory holds the last-seen copy).
#[test]
fn real_eviction_keeps_twin_memory() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = seeing_fow();
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    assert!(
        scene
            .grid(twin.twin())
            .unwrap()
            .voxel_solid(IVec3::new(20, 0, FLOOR_Z))
    );

    // Evict the real chunk (streaming does exactly this: remove +
    // bump the mutation counter) while it's still in view.
    {
        let g = scene.grid_mut(real).unwrap();
        g.chunks.remove(&IVec3::new(0, 0, 0));
        g.note_chunk_set_changed();
    }
    assert!(twin.sync(&mut scene, &fow));
    assert!(
        scene
            .grid(twin.twin())
            .unwrap()
            .voxel_solid(IVec3::new(20, 0, FLOOR_Z)),
        "twin must keep the last-seen copy after real eviction"
    );
}

/// Bug #5 — a lost twin (post snapshot-load / rollback) makes sync
/// return `false` so the host knows to re-arm, instead of silently
/// no-op'ing.
#[test]
fn sync_signals_lost_twin() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let fow = seeing_fow();
    assert!(twin.sync(&mut scene, &fow));
    // Drop the twin grid (what to_snapshot + load does).
    scene.remove_grid(twin.twin());
    assert!(!twin.sync(&mut scene, &fow), "lost twin must signal re-arm");
}

/// Perf P2 — a quiet frame (no mask or real-grid change) does no
/// work: the twin is not re-bumped.
#[test]
fn quiet_frame_skips_resync() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = seeing_fow();
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    let after_first = scene.grid(twin.twin()).unwrap().mutation_counter();
    // Same settled pose → mask_version stable, no real edit.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        1.0,
    );
    assert!(twin.sync(&mut scene, &fow));
    assert_eq!(
        scene.grid(twin.twin()).unwrap().mutation_counter(),
        after_first,
        "quiet frame must not re-bump the twin"
    );
}

/// The quiet-frame early-out gates the chunk COPY, never the render
/// config: the twin is the only grid that draws, so re-posing or
/// clipping the real grid must reach it on any frame. Neither gate
/// notices such a change — re-posing is not a voxel edit and turns no
/// cell visible or dark — so a mirror behind the early-out freezes the
/// twin at its last busy frame: a rotating hull stalls on screen while
/// everything seated from its live transform slides off it, and a deck
/// cutaway raised while the mask is settled never opens.
#[test]
fn quiet_frame_still_mirrors_the_render_config() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = seeing_fow();
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));

    // Settle: the same pose again, so the next frame is quiet.
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        1.0,
    );
    let quiet_mask = fow.mask_version();
    let quiet_mut = scene.grid(real).unwrap().mutation_counter();

    // Re-pose and clip the real grid — config only, no voxel touched.
    let turned = glam::DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    {
        let g = scene.grid_mut(real).unwrap();
        g.transform.rotation = turned;
        g.transform.origin = DVec3::new(3.0, -7.0, 0.0);
        g.z_clip = Some(EYE_Z);
        g.render_sky = true;
    }
    assert!(twin.sync(&mut scene, &fow));

    // Guard the guard: if either gate moved, `sync` took the copy path
    // and this would pass without the fix.
    assert_eq!(fow.mask_version(), quiet_mask, "the mask must be settled");
    assert_eq!(
        scene.grid(real).unwrap().mutation_counter(),
        quiet_mut,
        "a config change must not count as a real-grid mutation"
    );

    let t = scene.grid(twin.twin()).unwrap();
    let probe = DVec3::new(1.0, 0.0, 0.0);
    assert!(
        (t.transform.rotation * probe - turned * probe).length() < 1e-9,
        "the twin must carry the real grid's rotation"
    );
    assert_eq!(t.transform.origin, DVec3::new(3.0, -7.0, 0.0));
    assert_eq!(
        t.z_clip,
        Some(EYE_Z),
        "the deck cutaway must reach the twin"
    );
    assert!(
        t.render_sky,
        "the whole mirrored set moves, not just the pose"
    );
}

/// Perf P1 — re-syncing an edited in-view chunk bumps the twin with
/// the edit's BBOX (incremental GPU upload), not a whole-chunk
/// `Full`.
#[test]
fn resync_bumps_twin_with_bbox_not_full() {
    let (mut scene, real) = scene_with_room();
    let mut twin = FowTwin::attach(&mut scene, real);
    let mut fow = seeing_fow();
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    // Clear the first-seen (Full) extent.
    let _ = scene
        .grid_mut(twin.twin())
        .unwrap()
        .take_chunk_dirty(IVec3::new(0, 0, 0));

    // A single-voxel edit in the seen chunk.
    scene.grid_mut(real).unwrap().set_voxel(
        IVec3::new(15, 3, FLOOR_Z - 1),
        Some(VoxColor::rgb(255, 0, 0)),
    );
    fow.update(
        scene.grid(real).unwrap(),
        &observer(IVec2::new(0, 0), Vec2::X),
        SETTLE,
    );
    assert!(twin.sync(&mut scene, &fow));
    let extent = scene
        .grid_mut(twin.twin())
        .unwrap()
        .take_chunk_dirty(IVec3::new(0, 0, 0));
    assert!(
        matches!(extent, Some(crate::DirtyExtent::Bbox(_, _))),
        "re-sync should bump a bbox extent, got {extent:?}"
    );
}

/// P3 — the exclusion predicates are single-sourced on `Grid`.
#[test]
fn exclusion_predicates() {
    let (mut scene, real) = scene_with_room();
    let twin = FowTwin::attach(&mut scene, real);
    assert!(!scene.grid(real).unwrap().renderable());
    assert!(scene.grid(real).unwrap().queryable());
    assert!(scene.grid(twin.twin()).unwrap().renderable());
    assert!(!scene.grid(twin.twin()).unwrap().queryable());
}
