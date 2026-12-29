use super::*;
use crate::architecture::paint;
use crate::edit::Volume;
use crate::sound::city::Effect;
use glam::{DQuat, IVec3};
use roxlap_physics::{Anchor, Config};
use roxlap_scene::{GridTransform, Scene};
use std::time::{Duration, Instant};

#[test]
fn the_weaker_surface_sets_the_response_in_either_order() {
    for (a, b, expect) in [
        (GRANITE, GRANITE, Some(Pair::Granite)),
        (SANDSTONE, SANDSTONE, Some(Pair::Sandstone)),
        (SANDSTONE, GRANITE, Some(Pair::Sandstone)),
        (SOIL, GRANITE, Some(Pair::Soil)),
        (SANDSTONE, SOIL, Some(Pair::Soil)),
        (TIMBER, GRANITE, Some(Pair::WoodStone)),
        (TIMBER, SANDSTONE, Some(Pair::WoodStone)),
        (TIMBER, SOIL, Some(Pair::WoodSoil)),
        (TIMBER, TIMBER, Some(Pair::WoodWood)),
        (CERAMIC, GRANITE, Some(Pair::CeramicStone)),
        (CERAMIC, SANDSTONE, Some(Pair::CeramicStone)),
        (GLASS, GRANITE, Some(Pair::GlassStone)),
        (CERAMIC, SOIL, Some(Pair::CeramicSoil)),
        (CERAMIC, TIMBER, Some(Pair::CeramicWood)),
        (CERAMIC, CERAMIC, Some(Pair::CeramicCeramic)),
        (GLASS, SANDSTONE, Some(Pair::GlassStone)),
        (GLASS, SOIL, Some(Pair::GlassSoil)),
        (GLASS, TIMBER, Some(Pair::GlassWood)),
        (GLASS, CERAMIC, Some(Pair::GlassCeramic)),
        (GLASS, GLASS, Some(Pair::GlassGlass)),
        (GLASS, 0, None),
        (CERAMIC, 0, None),
        (TIMBER, 255, None),
        (SOIL, SOIL, None),
    ] {
        assert_eq!(response(a, b), expect);
        assert_eq!(response(b, a), expect);
    }
}

fn stone(
    world: &mut PhysicsWorld,
    works: &mut Works,
    z: f64,
    speed: f64,
    material: u8,
    kg: f64,
) -> BodyId {
    let mut stone = Volume::new([2; 3], 1., kg, None, |grid| {
        grid.set_rect(
            PIVOT - IVec3::splat(2),
            PIVOT + IVec3::ONE,
            Some(paint(0xab_cd_ef)),
        );
    })
    .unwrap();
    stone.grid.fill_material(material);
    let id = world
        .spawn_voxels(
            DVec3::Z * z,
            DQuat::IDENTITY,
            DVec3::Z * speed,
            &stone.shape,
            stone.kg_per_cell,
        )
        .unwrap();
    works.add_fragment(Kind::DEBRIS, id, stone);
    id
}

// Exercise both streams from a real solver, including mirrored contact
// points and the separate (grid, cell) material lookup for terrain.
fn drop_on(moving: u8, target: u8, fixed: bool, kg: f64, speed: f64) -> Cue {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut chips = TerrainChipping::default();
    chips.materials.set_default(grid, SOIL);
    let mut world = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
    let mut works = Works::default();
    stone(&mut world, &mut works, 3., speed, moving, kg);
    let target_body = if fixed {
        let lo = IVec3::new(-8, -8, 8);
        let hi = IVec3::new(8, 8, 11);
        scene
            .grid_mut(grid)
            .unwrap()
            .set_rect(lo, hi, Some(paint(0xab_cd_ef)));
        chips.materials.paint(grid, lo, hi, target);
        None
    } else {
        Some(stone(&mut world, &mut works, 10., 0., target, kg))
    };
    let mut impacts = Impacts::default();
    let start = Instant::now();
    for _ in 0..60 {
        while !world
            .step_with_impacts(
                &scene,
                &[Anchor {
                    center: DVec3::Z * 8.,
                    radius: 25.,
                }],
                &mut impacts,
            )
            .unwrap()
            .advanced
        {
            assert!(start.elapsed() < Duration::from_secs(8));
            std::thread::sleep(Duration::from_millis(1));
        }
        if let Some(cue) = loudest(grid, &world, &works, &chips, &impacts) {
            let face = target_body.map_or(8., |id| world.body(id).unwrap().position.z - 2.);
            assert!((cue.at.z - face).abs() < 1.0, "{cue:?} vs {face}");
            return cue;
        }
    }
    panic!("no collision sound");
}

#[test]
fn actual_terrain_contacts_respect_paint_and_energy() {
    let paving = drop_on(GRANITE, GRANITE, true, 60., 8.);
    let hill = drop_on(GRANITE, SOIL, true, 60., 8.);
    let softer = drop_on(GRANITE, GRANITE, true, 60., 4.);
    assert_eq!(paving.effect, Effect::Contact(Pair::Granite, Size::Block));
    assert_eq!(hill.effect, Effect::Contact(Pair::Soil, Size::Block));
    assert!(paving.gain > softer.gain);
}

#[test]
fn two_flying_blocks_use_both_materials_and_reduced_mass() {
    let small = drop_on(GRANITE, SANDSTONE, false, 14., 10.);
    let large = drop_on(SANDSTONE, GRANITE, false, 100., 10.);
    assert_eq!(small.effect, Effect::Contact(Pair::Sandstone, Size::Chip));
    assert_eq!(large.effect, Effect::Contact(Pair::Sandstone, Size::Block));
    assert!(large.gain > small.gain);
}

#[test]
fn the_crust_is_hard_only_at_intact_paving() {
    let at = |x, y| IVec3::new(x, y, super::super::height(x, y));
    let square = at(33, 19);
    let stair = at(-180, 0);
    let sand = at(89, 326);
    let field = at(-201, -310);
    let avenue = at(88, 194);
    for p in [square, stair, avenue] {
        assert_eq!(floor(SOIL, p), GRANITE, "{p:?}");
        assert_eq!(floor(SOIL, p + IVec3::Z), SOIL);
        assert_eq!(floor(SANDSTONE, p), SANDSTONE);
    }
    assert_eq!(floor(SOIL, sand), SOIL);
    assert_eq!(floor(SOIL, field), SOIL);
}

#[test]
fn low_speed_or_unrelated_impacts_cannot_mask_an_audible_contact() {
    let mut best = Strongest::default();
    best.consider(1.8, 1000., || panic!("slow"));
    best.consider(8., 0.15, || panic!("too light"));
    best.consider(8., 1., || Some((Pair::Granite, 2., DVec3::Y)));
    assert!(best.cue.is_none());
    best.consider(10., 500., || None);
    best.consider(8., 17., || Some((Pair::Sandstone, 36., DVec3::X)));
    best.consider(8., 17., || panic!("mirror"));
    best.consider(9., 10., || panic!("weaker"));
    assert_eq!(best.cue.unwrap().at, DVec3::X);
}

#[test]
fn energy_thresholds_include_the_first_audible_contact() {
    for (pair, threshold) in [(Pair::Granite, 18.), (Pair::CeramicStone, 1.)] {
        let mut best = Strongest::default();
        let collision = || Some((pair, 1., DVec3::ZERO));
        best.consider(2., threshold - 0.01, collision);
        assert!(best.cue.is_none());
        best.consider(2., threshold, collision);
        assert_eq!(best.cue.unwrap().effect, Effect::Contact(pair, Size::Chip));
    }
}

#[test]
fn light_fragments_use_the_struck_surface() {
    for (a, b, fixed, pair) in [
        (GLASS, TIMBER, false, Pair::GlassWood),
        (TIMBER, SOIL, true, Pair::WoodSoil),
        (CERAMIC, SANDSTONE, true, Pair::CeramicStone),
    ] {
        let cue = drop_on(a, b, fixed, 1., 5.);
        assert_eq!(cue.effect, Effect::Contact(pair, Size::Chip));
    }
}
