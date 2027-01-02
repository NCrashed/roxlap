use crate::DirtyExtent;
use crate::{GridTransform, Scene, VoxColor};
use glam::IVec3;

#[test]
fn the_render_thread_receives_the_dynamic_colour_reserve() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.gpu_residency_hint = Some(([0; 3], [3, 1, 1]));
    g.gpu_color_words_per_chunk = 131_072;
    let (_, view) = scene.terrain_mirror([]).unwrap();
    assert_eq!(
        view.scene().grid(id).unwrap().gpu_color_words_per_chunk,
        131_072
    );
}

#[test]
fn keep_sparse_grid_ids_and_validate_in_order_before_changing_the_view() {
    let mut scene = Scene::new();
    let gone = scene.add_grid(GridTransform::identity());
    let id = scene.add_grid(GridTransform::identity());
    scene.remove_grid(gone);
    let (mut sync, mut view) = scene.terrain_mirror([]).unwrap();
    assert!(view.scene().grid(gone).is_none());
    assert!(view.scene().grid(id).is_some());
    let p = IVec3::new(1, 2, 3);
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(p, Some(VoxColor::rgb(5, 6, 7)));
    let first = sync.capture(&mut scene).unwrap();
    scene.grid_mut(id).unwrap().set_voxel(p, None);
    let second = sync.capture(&mut scene).unwrap();
    assert!(view.apply(second).is_err());
    assert!(!view.scene().grid(id).unwrap().voxel_solid(p));
    view.apply(first).unwrap();
    assert!(view.scene().grid(id).unwrap().voxel_solid(p));
    assert_ne!(scene.instance(), view.scene().instance());
}

#[test]
fn incompatible_layers_do_not_drain_the_pending_edit() {
    let mut s = Scene::new();
    let a = s.add_grid(GridTransform::identity());
    let b = s.add_grid(GridTransform::identity());
    assert!(s.terrain_mirror([(a, a)]).is_err());
    assert!(s.terrain_mirror([(a, b), (b, a)]).is_err());
    let (mut sync, mut view) = s.terrain_mirror([(a, b)]).unwrap();
    assert!(s.terrain_mirror([]).is_err());
    let p = IVec3::new(-1, 15, 3);
    s.grid_mut(b)
        .unwrap()
        .set_voxel(p, Some(VoxColor::rgb(1, 2, 3)));
    s.grid_mut(b).unwrap().transform.origin.x = 1.;
    assert!(sync.capture(&mut s).is_err());
    s.grid_mut(a).unwrap().transform.origin.x = 1.;
    let delta = sync.capture(&mut s).unwrap();
    assert_eq!(delta.chunk_count(), 1);
    view.apply(delta).unwrap();
    let g = view.scene().grid(a).unwrap();
    assert!(g.voxel_solid(p));
    assert_eq!(g.transform.origin.x, 1.);
    assert!(sync.capture(&mut s).unwrap().is_empty());
}

#[test]
fn rubble_and_terrain_share_one_render_grid_through_edits_and_eviction() {
    let mut scene = Scene::new();
    let base = scene.add_grid(GridTransform::identity());
    let pile = scene.add_grid(GridTransform::identity());
    let layers = Some((base, pile));
    let p = IVec3::new(-3, 4, 91);
    let rock = VoxColor::rgb(189, 97, 34);
    let leaf = VoxColor::rgb(20, 30, 40);
    scene
        .grid_mut(base)
        .unwrap()
        .set_rect(p, p + IVec3::Z * 5, Some(rock));
    scene
        .grid_mut(pile)
        .unwrap()
        .set_voxel(p - IVec3::Z, Some(leaf));
    let (mut sync, mut view) = scene.terrain_mirror(layers).unwrap();
    assert!(view.scene().grid(pile).unwrap().chunks.is_empty());
    assert_eq!(
        view.scene().grid(base).unwrap().voxel_color(p - IVec3::Z),
        Some(leaf)
    );
    assert_eq!(view.scene().grid(base).unwrap().voxel_color(p), Some(rock));
    assert!(!scene.grid(base).unwrap().voxel_solid(p - IVec3::Z));
    assert!(sync.capture(&mut scene).unwrap().is_empty());
    scene.grid_mut(base).unwrap().set_voxel(p, None);
    scene
        .grid_mut(pile)
        .unwrap()
        .set_voxel(p - IVec3::Z * 4, Some(leaf));
    let changes = sync.capture(&mut scene).unwrap();
    assert_eq!(changes.chunk_count(), 1);
    assert!(matches!(changes.chunks[0].extent,DirtyExtent::Bbox(a,b) if a.z<=87 && b.z>=91));
    view.apply(changes).unwrap();
    let g = view.scene().grid(base).unwrap();
    assert!(!g.voxel_solid(p));
    assert_eq!(g.voxel_color(p - IVec3::Z * 4), Some(leaf));
    assert!(!g.voxel_solid(p - IVec3::Z * 3));
    assert!(g.voxel_solid(p + IVec3::Z));
    for id in [pile, base] {
        let at = IVec3::NEG_X;
        let g = scene.grid_mut(id).unwrap();
        g.chunks.remove(&at).unwrap();
        g.bump_chunk_version(at);
        view.apply(sync.capture(&mut scene).unwrap()).unwrap();
        assert!(!view.scene().grid(base).unwrap().voxel_solid(p - IVec3::Z));
        assert_eq!(
            view.scene().grid(base).unwrap().voxel_solid(p + IVec3::Z),
            id == pile
        );
    }
}

#[test]
fn rubble_only_chunks_stay_visible_after_the_base_streams_out() {
    let mut scene = Scene::new();
    let base = scene.add_grid(GridTransform::identity());
    let pile = scene.add_grid(GridTransform::identity());
    let layers = Some((base, pile));
    let p = IVec3::new(1, 2, 3);
    scene
        .grid_mut(pile)
        .unwrap()
        .set_voxel(p, Some(VoxColor::rgb(20, 30, 40)));
    let (mut sync, mut view) = scene.terrain_mirror(layers).unwrap();
    assert!(view.scene().grid(base).unwrap().voxel_solid(p));
    scene
        .grid_mut(base)
        .unwrap()
        .set_voxel(p + IVec3::Z, Some(VoxColor::rgb(166, 177, 146)));
    scene
        .grid_mut(pile)
        .unwrap()
        .bump_chunk_version(IVec3::ZERO);
    let changes = sync.capture(&mut scene).unwrap();
    assert_eq!(changes.chunk_count(), 1);
    assert_eq!(changes.chunks[0].extent, DirtyExtent::Full);
    view.apply(changes).unwrap();
    assert!(view.scene().grid(base).unwrap().voxel_solid(p + IVec3::Z));
    let g = scene.grid_mut(base).unwrap();
    g.chunks.remove(&IVec3::ZERO);
    g.bump_chunk_version(IVec3::ZERO);
    view.apply(sync.capture(&mut scene).unwrap()).unwrap();
    let g = view.scene().grid(base).unwrap();
    assert_eq!(g.voxel_color(p), Some(VoxColor::rgb(20, 30, 40)));
    assert!(!g.voxel_solid(p + IVec3::Z));
}

#[test]
fn dirty_chunks_are_consumed_once_with_the_accumulated_bounds() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let a = IVec3::new(1, 2, 3);
    let b = a + IVec3::X * 9;
    let grid = scene.grid_mut(id).unwrap();
    grid.set_voxel(a, Some(VoxColor::rgb(20, 30, 40)));
    grid.set_voxel(-a, Some(VoxColor::rgb(20, 30, 40)));
    let (mut sync, mut render) = scene.terrain_mirror([]).unwrap();
    let copy = render.scene_mut().grid_mut(id).unwrap();
    assert!(copy.voxel_solid(a) && copy.voxel_solid(-a));
    assert_eq!(copy.take_chunk_dirty(IVec3::ZERO), Some(DirtyExtent::Full));
    assert!(sync.capture(&mut scene).unwrap().is_empty());

    let grid = scene.grid_mut(id).unwrap();
    grid.set_voxel(a, None);
    grid.set_voxel(b, Some(VoxColor::rgb(20, 30, 40)));
    assert!(copy.voxel_solid(a) && !copy.voxel_solid(b));
    let updates = sync.capture(&mut scene).unwrap();
    assert_eq!(updates.chunk_count(), 1);
    assert!(sync.capture(&mut scene).unwrap().is_empty());
    render.apply(updates).unwrap();
    let copy = render.scene_mut().grid_mut(id).unwrap();
    assert!(!copy.voxel_solid(a) && copy.voxel_solid(b) && copy.voxel_solid(-a));
    assert_eq!(
        copy.take_chunk_dirty(IVec3::ZERO),
        Some(DirtyExtent::Bbox(a - 1, b + 1))
    );
}

#[test]
fn a_streamed_chunk_leaves_the_render_mirror_and_can_return_at_the_same_key() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let at = IVec3::new(1, 2, 3);
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(at, Some(VoxColor::rgb(20, 30, 40)));
    let (mut sync, mut render) = scene.terrain_mirror([]).unwrap();
    let grid = scene.grid_mut(id).unwrap();
    let data = grid.chunks.remove(&IVec3::ZERO).unwrap();
    grid.bump_chunk_version(IVec3::ZERO);
    render.apply(sync.capture(&mut scene).unwrap()).unwrap();
    assert_eq!(render.scene().grid(id).unwrap().chunk_count(), 0);
    let grid = scene.grid_mut(id).unwrap();
    grid.chunks.insert(IVec3::ZERO, data);
    grid.bump_chunk_version(IVec3::ZERO);
    render.apply(sync.capture(&mut scene).unwrap()).unwrap();
    let g = render.scene().grid(id).unwrap();
    assert_eq!(g.voxel_color(at), Some(VoxColor::rgb(20, 30, 40)));
    assert!(g.chunk_version(IVec3::ZERO) >= 3);
    assert!(sync.capture(&mut scene).unwrap().is_empty());
}

#[test]
fn procedural_streaming_publishes_arrivals_and_forgets_evicted_addresses() {
    use crate::{StreamRadius, streaming::tests::StubGenerator};
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_generator(Some(std::sync::Arc::new(StubGenerator::new())));
    g.stream_radius = StreamRadius::new(1., 10.);
    let (mut sync, mut view) = scene.terrain_mirror([]).unwrap();
    for x in [0, 5, 0] {
        let p = IVec3::new(x, 0, 0);
        scene.pump_streaming_sync((p * 128 + 8).as_dvec3());
        let delta = sync.capture(&mut scene).unwrap();
        assert!(!delta.is_empty());
        view.apply(delta).unwrap();
        let grid = view.scene().grid(id).unwrap();
        assert_eq!(grid.chunk_count(), 1);
        assert!(grid.has_chunk(p));
        assert_eq!(grid.chunk_versions().len(), 1);
        assert_eq!(scene.grid(id).unwrap().chunk_version(p), 0);
        assert!(sync.capture(&mut scene).unwrap().is_empty());
    }
}

#[test]
fn archive_pages_stay_cold_and_have_an_independent_cache_until_an_edit() {
    let path = std::env::temp_dir().join(format!("roxlap-mirror-{}.rxp", std::process::id()));
    let mut source = crate::Grid::new(GridTransform::identity());
    let p = IVec3::Z * 5;
    source.set_voxel(p, Some(VoxColor::rgb(10, 20, 30)));
    source.compact_chunks();
    crate::archive::write_archive(&path, &source, |_| vec![1]).unwrap();
    let mut s = Scene::new();
    let id = s.add_grid(GridTransform::identity());
    s.grid_mut(id)
        .unwrap()
        .mount_archive(&path, IVec3::ZERO)
        .unwrap();
    let (mut sync, mut view) = s.terrain_mirror([]).unwrap();
    let g = view.scene().grid(id).unwrap();
    assert_eq!(g.archive_resident(), 0);
    assert!(g.voxel_solid(p));
    assert_eq!(g.archive_resident(), 1);
    assert_eq!(s.grid(id).unwrap().archive_resident(), 0);
    s.grid_mut(id).unwrap().set_voxel(p, None);
    view.apply(sync.capture(&mut s).unwrap()).unwrap();
    let g = view.scene().grid(id).unwrap();
    assert_eq!(g.archive_resident(), 0);
    assert!(!g.voxel_solid(p));
    assert!(g.archived_chunk(IVec3::ZERO).is_none());
    drop((s, view));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn foreign_scenes_and_lost_grids_cannot_receive_another_publishers_changes() {
    let mut a = Scene::new();
    let id = a.add_grid(GridTransform::identity());
    let (mut sync, mut view) = a.terrain_mirror([]).unwrap();
    let mut b = Scene::new();
    b.add_grid(GridTransform::identity());
    let (_, mut other) = b.terrain_mirror([]).unwrap();
    assert!(sync.capture(&mut b).is_err());
    assert!(other.apply(sync.capture(&mut a).unwrap()).is_err());
    let tmp = a.add_grid(GridTransform::identity());
    assert!(sync.capture(&mut a).is_err());
    a.remove_grid(tmp);
    a.grid_mut(id).unwrap().z_clip = Some(16);
    let delta = sync.capture(&mut a).unwrap();
    assert!(!delta.is_empty());
    assert_eq!(delta.chunk_count(), 0);
    view.scene_mut().remove_grid(id);
    assert!(view.apply(delta).is_err());
    drop(sync);
    assert!(a.terrain_mirror([]).is_ok());
}
