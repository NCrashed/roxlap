use super::*;
use crate::architecture::block;
use roxlap_scene::GridTransform;

#[test]
fn the_same_hole_is_reported_once_and_the_next_cut_still_works() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let cells = [[0, 0, 0], [24, 28, 9]];
    for pos in cells.map(layout::origin) {
        block(grid, pos, pos, 0xff_ff_ff);
    }
    let mut world = FluidWorld::default();
    let mut walls = Stone::sample(id, grid, &mut world, false).unwrap();
    assert!(walls.holes(&scene).is_empty());
    for cell in cells {
        let pos = layout::origin(cell).into();
        scene.grid_mut(id).unwrap().set_rect(pos, pos, None);
        assert_eq!(walls.holes(&scene), vec![cell]);
        assert!(walls.holes(&scene).is_empty());
    }
}

#[test]
fn a_restore_cannot_discard_water_or_open_a_parked_cell() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let p = layout::origin([0; 3]);
    block(grid, p, p, 0xff_ff_ff);
    let mut world = FluidWorld::default();
    world.set_open([0; 3], true);
    world.add([0; 3], Species::Water, FULL);
    assert!(Stone::sample(id, grid, &mut world, false).is_err());
    assert_eq!(world.inventory().water, u64::from(FULL));
    assert!(world.park([0; 3]).unwrap());
    let (advance, result) = apply(&mut world, Command::Step(vec![[0; 3]]));
    assert!(!advance && result.is_err());
}

#[test]
fn the_reservoir_saves_its_fall_rule_even_before_the_first_cut() {
    let mut scene = Scene::new();
    scene.add_grid(GridTransform::identity());
    let mut basin = Basin::new(&scene, None).unwrap();
    let (_, record) = basin.save().unwrap();
    let (mut w, _) =
        FluidWorld::read_checkpoint(record.as_slice(), DOMAIN, 1, std::env::temp_dir()).unwrap();
    w.set_free_fall(true);
    assert_eq!(apply(&mut w, Command::Save).1.unwrap(), record);
}
