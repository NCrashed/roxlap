use glam::DQuat;

use super::*;

#[test]
fn empty_scene_has_no_grids() {
    let scene = Scene::new();
    assert_eq!(scene.grid_count(), 0);
    assert!(scene.grids().next().is_none());
}

#[test]
fn every_scene_is_a_new_instance() {
    let a = Scene::new();
    let b = Scene::default();
    assert_ne!(a.instance(), b.instance());
    // Same grids, same ids, still another scene.
    let mut c = Scene::new();
    let mut d = Scene::new();
    assert_eq!(
        c.add_grid(GridTransform::identity()),
        d.add_grid(GridTransform::identity())
    );
    assert_ne!(c.instance(), d.instance());
    assert_eq!(c.instance(), c.instance());
}

#[test]
#[cfg(debug_assertions)]
fn add_grid_rejects_a_bad_voxel_size() {
    for size in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let transform = GridTransform {
            voxel_world_size: size,
            ..GridTransform::identity()
        };
        let add = || Scene::new().add_grid(transform);
        assert!(std::panic::catch_unwind(add).is_err(), "size {size}");
    }
}

#[test]
fn add_grid_returns_fresh_ids() {
    let mut scene = Scene::new();
    let a = scene.add_grid(GridTransform::identity());
    let b = scene.add_grid(GridTransform::at(DVec3::new(100.0, 0.0, 0.0)));
    assert_ne!(a, b);
    assert_eq!(a.raw(), 0);
    assert_eq!(b.raw(), 1);
    assert_eq!(scene.grid_count(), 2);
}

#[test]
fn grid_lookup_round_trips() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(10.0, 20.0, 30.0)));
    let g = scene.grid(id).expect("grid registered");
    assert_eq!(g.transform.origin, DVec3::new(10.0, 20.0, 30.0));
    assert_eq!(g.transform.rotation, DQuat::IDENTITY);
    assert!(g.chunks.is_empty());
}

#[test]
fn remove_grid_drops_it_from_scene() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let removed = scene.remove_grid(id);
    assert!(removed.is_some());
    assert_eq!(scene.grid_count(), 0);
    assert!(scene.grid(id).is_none());
    // Re-adding does NOT reuse the dropped id.
    let id2 = scene.add_grid(GridTransform::identity());
    assert_ne!(id, id2);
    assert_eq!(id2.raw(), 1);
}

#[test]
fn remove_unknown_grid_is_none() {
    let mut scene = Scene::new();
    let bogus = GridId(999);
    assert!(scene.remove_grid(bogus).is_none());
}

#[test]
fn grid_mut_can_modify_transform() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene.grid_mut(id).unwrap().transform.origin = DVec3::new(1.0, 2.0, 3.0);
    assert_eq!(
        scene.grid(id).unwrap().transform.origin,
        DVec3::new(1.0, 2.0, 3.0)
    );
}
