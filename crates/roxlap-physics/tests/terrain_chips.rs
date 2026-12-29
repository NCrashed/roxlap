//! End-to-end terrain impacts and bounded material removal.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Body, Config, Impacts, PhysicsWorld, TerrainImpact};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};
use std::time::{Duration, Instant};

const ROCK: VoxColor = VoxColor(0x80cc_8844);

fn shoot(scene: &Scene, grid: GridId, local: DVec3) -> (PhysicsWorld, TerrainImpact) {
    shoot_in(
        PhysicsWorld::with_paged_terrain(Config::default()).unwrap(),
        scene,
        grid,
        local,
    )
}

fn shoot_in(
    mut world: PhysicsWorld,
    scene: &Scene,
    grid: GridId,
    local: DVec3,
) -> (PhysicsWorld, TerrainImpact) {
    let t = scene.grid(grid).unwrap().transform;
    let at = t.origin + t.rotation * (local * t.voxel_world_size);
    let mut ball = Body::ball(at - t.rotation * DVec3::Z * 0.8, 0.22, 2.);
    ball.velocity = t.rotation * DVec3::Z * 6.;
    let id = world.spawn(ball).unwrap();
    let mut hits = Impacts::default();
    let start = Instant::now();
    for _ in 0..20 {
        while !world
            .step_with_impacts(
                scene,
                &[Anchor {
                    center: at,
                    radius: 3.,
                }],
                &mut hits,
            )
            .unwrap()
            .advanced
        {
            assert!(hits.terrain().is_empty());
            assert!(start.elapsed() < Duration::from_secs(8));
            std::thread::sleep(Duration::from_millis(1));
        }
        if let Some(hit) = hits.terrain().first() {
            assert_eq!(hit.body, id);
            assert_eq!(hit.grid, grid);
            assert!(hit.impulse > 6.);
            assert!(hit.speed > 5.);
            assert_eq!(hit.normal, IVec3::NEG_Z);
            assert!(hit.point.distance(at) < 0.2, "{hit:?}");
            return (world, *hit);
        }
    }
    panic!("miss");
}

#[test]
fn terrain_side_uses_the_actual_grid_face_and_transform() {
    let mut scene = Scene::new();
    scene.add_grid(GridTransform::identity());
    let grid = scene.add_grid(GridTransform {
        origin: DVec3::new(1., -20., 3.),
        rotation: DQuat::from_rotation_y(0.74),
        voxel_world_size: 0.5,
    });
    scene.grid_mut(grid).unwrap().set_rect(
        IVec3::new(-8, 0, 10),
        IVec3::new(8, 15, 12),
        Some(ROCK),
    );
    let (_, hit) = shoot(&scene, grid, DVec3::new(-3.5, 4.5, 10.));
    assert_eq!(hit.chunk, IVec3::NEG_X);
    assert_eq!(hit.cell, IVec3::new(-4, 4, 10));
}

use roxlap_physics::{ChipMaterial, FractureAction, TerrainChipping, patterns};
const SAND: u8 = 3;
fn rules(id: u8) -> Option<ChipMaterial<'static>> {
    (id == SAND).then_some(ChipMaterial {
        threshold: 1.,
        radius: 5,
        joules_per_cell: 0.1,
        pattern: &patterns::spall,
    })
}
fn wall() -> (Scene, GridId) {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene.grid_mut(grid).unwrap().set_rect(
        IVec3::new(-16, 0, 10),
        IVec3::new(31, 15, 24),
        Some(ROCK),
    );
    (scene, grid)
}
fn ready(w: &mut PhysicsWorld, scene: &Scene, anchor: Anchor) {
    let start = Instant::now();
    while !w.pump(scene, &[anchor]).unwrap().is_ready() {
        assert!(start.elapsed() < Duration::from_secs(8));
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn one_chip_crosses_negative_chunks_and_only_patches_changed_pages() {
    let (mut scene, id) = wall();
    let (mut w, hit) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
    ready(
        &mut w,
        &scene,
        Anchor {
            center: hit.point,
            radius: 3.,
        },
    );
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    let before = scene.grid(id).unwrap().chunk_version(hit.chunk);
    let cut = chips
        .apply(&mut w, &mut scene, &[hit, hit], rules)
        .unwrap()
        .unwrap();
    assert_eq!(cut.dust.len(), 101);
    let g = scene.grid(id).unwrap();
    assert_eq!(g.chunk_version(hit.chunk), before + 1);
    assert_eq!(g.voxel_color(hit.cell + IVec3::Z * 3), Some(ROCK));
    let pivot = IVec3::splat(12);
    let (_, volume) = cut.pieces[0].to_volume(pivot);
    assert_eq!(volume.material(pivot), Some(SAND));
    assert_eq!(cut.pieces.len(), 1);
    assert_eq!(cut.pieces[0].cells.len(), 86);
    assert_eq!(cut.rebuilt_pages, 2);
    let mut removed = std::collections::HashSet::new();
    for v in cut.dust.iter().chain(&cut.pieces[0].cells) {
        assert!(removed.insert(v.at));
        assert_eq!(v.material, SAND);
        assert!(!scene.grid(id).unwrap().voxel_solid(v.at));
    }
    assert!(removed.contains(&IVec3::new(-1, 7, 10)));
    assert!(
        chips
            .apply(&mut w, &mut scene, &[hit], rules)
            .unwrap()
            .is_none()
    );
    assert!(
        w.step(
            &scene,
            &[Anchor {
                center: hit.point,
                radius: 3.
            }]
        )
        .unwrap()
        .advanced
    );
}
#[test]
fn damage_does_not_jump_air_or_reinforcement() {
    for gap in [true, false] {
        let (mut scene, id) = wall();
        let mut chips = TerrainChipping::default();
        chips.materials.set_default(id, SAND);
        let lo = IVec3::new(-16, 0, 11);
        let hi = IVec3::new(31, 15, 11);
        if gap {
            scene.grid_mut(id).unwrap().set_rect(lo, hi, None);
        } else {
            chips.materials.paint(id, lo, hi, 7);
        }
        let (mut w, h) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
        let cut = chips
            .apply(&mut w, &mut scene, &[h], rules)
            .unwrap()
            .unwrap();
        assert_eq!(cut.pieces[0].cells.len(), 44);
        assert!(
            !cut.pieces.iter().any(|piece| piece.loose),
            "a pit must not uproot an intact slab"
        );
        assert!(scene.grid(id).unwrap().voxel_solid(IVec3::new(0, 7, 12)));
        assert_eq!(
            scene.grid(id).unwrap().voxel_solid(IVec3::new(0, 7, 11)),
            !gap
        );
    }
}
#[test]
fn labelled_mask_preserves_separate_bodies_and_detaches_a_severed_cap() {
    let (mut scene, id) = wall();
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(IVec3::new(10, 6, 6), IVec3::new(10, 6, 9), Some(ROCK));
    g.set_rect(IVec3::new(9, 6, 5), IVec3::new(11, 6, 5), Some(ROCK));
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    let fresh = VoxColor(0x8055_7700);
    chips.materials.set_interior(SAND, fresh);
    let (mut w, hit) = shoot(&scene, id, DVec3::new(9.5, 7.5, 10.));
    let mask = |_: &TerrainImpact, p: IVec3| match (p.x, p.y, p.z) {
        (_, _, ..0) => FractureAction::Keep,
        (0, ..) => FractureAction::Crush,
        _ => FractureAction::Detach(1),
    };
    let cut = chips
        .apply(&mut w, &mut scene, &[hit], |_| {
            Some(ChipMaterial {
                radius: 2,
                pattern: &mask,
                ..rules(SAND).unwrap()
            })
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        scene.grid(id).unwrap().voxel_color(hit.cell + IVec3::Z * 3),
        Some(fresh)
    );
    assert!(cut.dust.iter().any(|v| v.color == fresh));
    assert_eq!(cut.pieces.iter().filter(|p| p.loose).count(), 1);
    assert_eq!(cut.pieces.iter().find(|p| p.loose).unwrap().cells.len(), 7);
    assert_eq!(cut.pieces.iter().filter(|p| !p.loose).count(), 2);
}

#[test]
fn threshold_work_and_structural_limits_are_independent() {
    let (mut scene, id) = wall();
    let (mut world, mut hit) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    chips.limits.loose = 4;
    for (threshold, joules_per_cell) in [(0., 1.), (1., 0.), (f64::NAN, 0.1)] {
        assert!(
            chips
                .apply(&mut world, &mut scene, &[hit], |_| Some(ChipMaterial {
                    threshold,
                    joules_per_cell,
                    ..rules(SAND).unwrap()
                }))
                .unwrap()
                .is_none()
        );
    }
    hit.impulse = 0.99;
    assert!(
        chips
            .apply(&mut world, &mut scene, &[hit], rules)
            .unwrap()
            .is_none()
    );
    hit.impulse = 1.;
    hit.speed = 0.6;
    assert!(
        chips
            .apply(&mut world, &mut scene, &[hit], |_| Some(ChipMaterial {
                joules_per_cell: 1.,
                ..rules(SAND).unwrap()
            }))
            .unwrap()
            .is_none()
    );
    hit.speed = 1.;
    let cut = chips
        .apply(&mut world, &mut scene, &[hit], rules)
        .unwrap()
        .unwrap();
    assert!(cut.pieces.is_empty());
    assert_eq!(cut.dust.len(), 5);
    assert!(scene.grid(id).unwrap().voxel_solid(hit.cell + IVec3::Z));
}

#[test]
fn cold_archive_seam_is_atomic_pinned_and_invalidated_by_edits() {
    let (mut src, id) = wall();
    let original = src.grid_mut(id).unwrap();
    original.compact_chunks();
    let path = std::env::temp_dir().join(format!("terrain-chips-{}.rxp", std::process::id()));
    roxlap_scene::archive::write_archive(&path, original, |_| vec![1]).unwrap();
    for stale in [false, true] {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        scene
            .grid_mut(id)
            .unwrap()
            .mount_archive(&path, IVec3::ZERO)
            .unwrap();
        let (mut world, hit) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
        ready(
            &mut world,
            &scene,
            Anchor {
                center: hit.point,
                radius: 3.,
            },
        );
        let g = scene.grid_mut(id).unwrap();
        g.retain_archive(|chunk| chunk.x >= 0);
        assert!(!g.archived_chunk(IVec3::NEG_X).unwrap().is_loaded());
        let mut chips = TerrainChipping::default();
        chips.materials.set_default(id, SAND);
        chips.limits.loose = 0;
        assert!(
            chips
                .apply(&mut world, &mut scene, &[hit], rules)
                .unwrap()
                .is_none()
        );
        assert_eq!(chips.pending(), 1);
        assert!(scene.grid(id).unwrap().voxel_solid(hit.cell));
        if stale {
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(IVec3::new(-8, 7, 10), None);
        }
        let start = Instant::now();
        let mut cuts = 0;
        while chips.pending() != 0 {
            assert!(start.elapsed() < Duration::from_secs(8));
            scene.grid_mut(id).unwrap().retain_archive(|_| false);
            if chips
                .apply(&mut world, &mut scene, &[], rules)
                .unwrap()
                .is_some()
            {
                cuts += 1;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cuts, usize::from(!stale));
        assert_eq!(scene.grid(id).unwrap().voxel_solid(hit.cell), stale);
        assert_eq!(
            scene.grid(id).unwrap().voxel_solid(IVec3::new(-1, 7, 10)),
            stale
        );
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn old_background_build_cannot_restore_a_chip() {
    let (mut scene, id) = wall();
    let (mut w, hit) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
    let anchor = Anchor {
        center: hit.point,
        radius: 3.,
    };
    ready(&mut w, &scene, anchor);
    w.pump(&scene, &[]).unwrap();
    assert_eq!(w.pump(&scene, &[anchor]).unwrap().in_flight, 2);
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    let cut = chips
        .apply(&mut w, &mut scene, &[hit], rules)
        .unwrap()
        .unwrap();
    assert_eq!(cut.rebuilt_pages, 0);
    ready(&mut w, &scene, anchor);
    assert!(w.step(&scene, &[anchor]).unwrap().advanced);
    let wall = w
        .ray(DVec3::new(-0.5, 7.5, 8.), DVec3::Z, 12., Some(hit.body))
        .unwrap();
    assert!((wall.point.z - 13.).abs() < 1e-6);
}

#[test]
fn exposing_a_passable_interior_updates_the_next_page() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(IVec3::new(0, 0, 13), IVec3::new(31, 31, 25), Some(ROCK));
    let water = VoxColor(0x8012_3456);
    let mut cfg = Config::default();
    cfg.solidity.passable = Some(|c| c == VoxColor(0x8012_3456));
    let (mut w, h) = shoot_in(
        PhysicsWorld::with_paged_terrain(cfg).unwrap(),
        &scene,
        id,
        DVec3::new(8.5, 8.5, 13.),
    );
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    chips.materials.set_interior(SAND, water);
    chips.limits.loose = 0;
    let cut = chips
        .apply(&mut w, &mut scene, &[h], rules)
        .unwrap()
        .unwrap();
    assert_eq!(cut.rebuilt_pages, 2);
    assert_eq!(
        scene.grid(id).unwrap().voxel_color(h.cell + 3 * IVec3::Z),
        Some(water)
    );
    w.step(
        &scene,
        &[Anchor {
            center: h.point,
            radius: 3.,
        }],
    )
    .unwrap();
    let wall = w
        .ray(DVec3::new(8.5, 8.5, 10.), DVec3::Z, 12., Some(h.body))
        .unwrap();
    assert!((wall.point.z - 17.).abs() < 1e-6);
}

#[test]
fn a_moved_grid_rejects_the_contact_and_moves_every_page_together() {
    let (mut scene, id) = wall();
    let (mut w, h) = shoot(&scene, id, DVec3::new(0.5, 7.5, 10.));
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    scene.grid_mut(id).unwrap().transform.origin.z += 1.;
    assert!(
        chips
            .apply(&mut w, &mut scene, &[h], rules)
            .unwrap()
            .is_none()
    );
    let anchor = Anchor {
        center: h.point,
        radius: 32.,
    };
    ready(&mut w, &scene, anchor);
    assert!(w.step(&scene, &[anchor]).unwrap().advanced);
    for x in [-2.5, 2.5, 18.5] {
        let front = w
            .ray(DVec3::new(x, 7.5, 8.), DVec3::Z, 12., Some(h.body))
            .unwrap();
        assert!((front.point.z - 11.).abs() < 1e-6);
    }
}

#[test]
fn a_solid_bottom_layer_allows_a_cut_across_stacked_chunks() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(IVec3::new(0, 0, 254), IVec3::new(15, 15, 262), Some(ROCK));
    let mut config = Config::default();
    config.solidity.bedrock_blocks = true;
    let (mut world, hit) = shoot_in(
        PhysicsWorld::with_paged_terrain(config).unwrap(),
        &scene,
        id,
        DVec3::new(7.5, 7.5, 254.),
    );
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(id, SAND);
    let cut = chips
        .apply(&mut world, &mut scene, &[hit], rules)
        .unwrap()
        .unwrap();
    assert_eq!(cut.pieces.len(), 1);
    let g = scene.grid(id).unwrap();
    for z in 254..=256 {
        assert!(!g.voxel_solid(IVec3::new(7, 7, z)));
    }
    assert!(g.voxel_solid(IVec3::new(7, 7, 257)));
}

#[test]
fn texture_follows_material_on_both_sides_of_a_cut_and_into_props() {
    use roxlap_physics::VoxelVolume;
    use roxlap_scene::Texture3D;
    let (mut scene, id) = wall();
    let (mut w, hit) = shoot(&scene, id, DVec3::new(5.5, 7.5, 10.));
    let mut chips = TerrainChipping::default();
    let grain = Texture3D::from_fn(|p| VoxColor::rgb(p.x as u8, p.y as u8, p.z as u8));
    chips.materials.set_default(id, SAND);
    chips.materials.set_interior(SAND, grain.clone());
    let g = scene.grid(id).unwrap();
    let prop = VoxelVolume::from_grid_with_interior(g, &grain);
    assert_eq!(prop.voxel_color(hit.cell), Some(ROCK));
    let inside = IVec3::new(-4, 7, 12);
    assert_eq!(g.voxel_color(inside), None);
    assert_eq!(VoxelVolume::from_grid(g).voxel_color(inside), Some(ROCK));
    assert_eq!(prop.voxel_color(inside), Some(grain.sample(inside)));
    let cut = chips
        .apply(&mut w, &mut scene, &[hit], rules)
        .unwrap()
        .unwrap();
    let g = scene.grid(id).unwrap();
    let fresh = hit.cell + IVec3::Z * 3;
    assert_eq!(g.voxel_color(fresh), Some(grain.sample(fresh)));
    let mut hidden = 0;
    for cell in &cut.pieces[0].cells {
        let p = cell.at;
        assert_eq!(Some(cell.color), prop.voxel_color(p));
        if cell.color == grain.sample(p) {
            hidden += 1;
        }
    }
    assert!(hidden > 0);
}

#[test]
fn texture_origin_and_paint_precedence_span_chunks() {
    use roxlap_scene::Texture3D;
    let (_, id) = wall();
    let mut m = roxlap_physics::TerrainMaterials::default();
    let lo = IVec3::splat(-7);
    let hi = IVec3::splat(7);
    m.set_interior(SAND, Texture3D::from_fn(|p| VoxColor(p.x as u32)));
    m.paint_textured(
        id,
        hi,
        lo,
        SAND,
        Texture3D::from_fn(|p| VoxColor(p.z as u32)),
    );
    for p in [lo, IVec3::ZERO, hi] {
        assert_eq!(m.interior_at(id, p, ROCK), VoxColor((p.z + 7) as u32));
    }
    m.paint(id, hi, hi, SAND);
    assert_eq!(m.interior_at(id, hi, ROCK), VoxColor(7));
    assert_eq!(m.interior_at(id, hi + IVec3::Z, ROCK), ROCK);
}
