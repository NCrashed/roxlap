use super::*;
use crate::{RubbleBudget, VoxelShape};

struct Prop {
    id: BodyId,
    volume: VoxelVolume,
    shape: VoxelShape,
}

impl Prop {
    fn rebake(&mut self, world: &mut PhysicsWorld) {
        self.shape = self.volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        assert!(world.set_voxel_shape(self.id, &self.shape, 1.).unwrap());
        world.sim.bodies[self.id.0].sleep();
    }

    fn debris(&mut self) -> Debris<'_, ()> {
        Debris {
            body: self.id,
            volume: &mut self.volume,
            shape: &self.shape,
            kg_per_cell: 1.,
            tag: (),
        }
    }
}

impl Court {
    fn prop(&mut self, x: f64, z: f64) -> Prop {
        let (id, volume) = self.stone([x, 0., z].into(), DQuat::IDENTITY);
        let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        Prop { id, volume, shape }
    }

    fn next(&mut self, props: &mut [Prop]) -> Option<usize> {
        self.pile
            .pack_next(
                &mut self.world,
                &mut self.scene,
                &mut self.materials,
                props,
                |p| Some(p.debris()),
                |p| p.z == 12,
            )
            .unwrap()
    }
}

#[test]
fn scan_wraps_and_visits_the_swapped_in_prop_first() {
    let mut c = Court::new();
    let mut props = vec![c.prop(-6., 1.), c.prop(-2., 11.), c.prop(2., 11.)];
    c.pile.budget.scan = 1;
    assert_eq!(c.next(&mut []), None);
    assert_eq!(c.next(&mut props), None);
    assert_eq!(c.next(&mut props), Some(1));
    let merged = props.swap_remove(1);
    assert!(c.world.body(merged.id).is_none());
    assert_eq!(c.next(&mut props), Some(1));
    props.swap_remove(1);
    assert_eq!(c.next(&mut props), None);
    assert_eq!(c.pile.voxel_count(), 6);
}

#[test]
fn projection_limits_resume_at_the_first_untried_piece() {
    for (attempts, cells) in [(1, 100), (3, 5)] {
        let mut c = Court::new();
        let mut props = [c.prop(-6., 1.), c.prop(-2., 11.), c.prop(2., 11.)];
        c.pile.budget = RubbleBudget {
            attempts,
            cells,
            ..Default::default()
        };
        assert_eq!(c.next(&mut props), None);
        assert!(c.world.body(props[1].id).is_some());
        assert_eq!(c.next(&mut props), Some(1));
        assert!(c.world.body(props[2].id).is_some());
    }
}

#[test]
fn oversized_and_filtered_props_cannot_starve_the_next_stone() {
    let mut c = Court::new();
    let mut props = [c.prop(-6., 11.), c.prop(-2., 11.), c.prop(2., 11.)];
    let skip = props[1].id;
    let first = &mut props[0];
    first.volume.set_voxel(IVec3::Y, Some(RED));
    first.rebake(&mut c.world);
    c.pile.budget.cells = 3;
    let index = c
        .pile
        .pack_next(
            &mut c.world,
            &mut c.scene,
            &mut c.materials,
            &mut props,
            |p| (p.id != skip).then(|| p.debris()),
            |_| true,
        )
        .unwrap();
    assert_eq!(index, Some(2));
    assert!(c.world.body(skip).is_some());
}

#[test]
fn a_blocker_leaving_allows_another_attempt_after_the_delay() {
    let mut c = Court::new();
    let mut props = [c.prop(0.49, 11.)];
    let other = c.prop(-2.52, 11.);
    c.world.sim.bodies[props[0].id.0].sleep();
    c.pile.budget.retry_ticks = 3;
    assert_eq!(c.next(&mut props), None);
    assert!(c.world.remove(other.id));
    assert_eq!(c.next(&mut props), None);
    assert_eq!(c.next(&mut props), None);
    assert_eq!(c.next(&mut props), Some(0));
}

#[test]
fn new_policy_reconsiders_the_same_pose_immediately() {
    let mut c = Court::new();
    let mut props = [c.prop(0., 9.)];
    c.pile
        .set_policy(RubblePolicy {
            max_vertical_shift: 0,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(c.next(&mut props), None);
    c.pile.set_policy(RubblePolicy::default()).unwrap();
    assert_eq!(c.next(&mut props), Some(0));
}

#[test]
fn replacing_a_shape_with_the_same_cell_count_invalidates_a_failed_fit() {
    let mut c = Court::new();
    let mut props = [c.prop(0., 8.)];
    c.pile.budget.retry_ticks = 1;
    assert_eq!(c.next(&mut props), None);
    let p = &mut props[0];
    // Put the three cells in a column reaching the floor.
    for i in 1..=2 {
        p.volume.set_voxel(i * IVec3::X, None);
        p.volume.set_voxel(i * IVec3::Z, Some(RED));
    }
    p.rebake(&mut c.world);
    assert_eq!(c.next(&mut props), Some(0));
}

#[test]
fn unchanged_refusals_do_not_consume_the_projection_budget() {
    let mut c = Court::new();
    let mut props = [c.prop(0., 11.)];
    let checks = std::cell::Cell::new(0);
    let mut attempt = |c: &mut Court| {
        c.pile
            .pack_next(
                &mut c.world,
                &mut c.scene,
                &mut c.materials,
                &mut props,
                |p| Some(p.debris()),
                |_| {
                    checks.set(checks.get() + 1);
                    false
                },
            )
            .unwrap()
    };
    c.pile.budget.retry_ticks = 2;
    assert_eq!(attempt(&mut c), None);
    let first = checks.get();
    assert!(first > 0);
    for _ in 0..10 {
        assert_eq!(attempt(&mut c), None);
    }
    assert_eq!(checks.get(), first);
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_voxel(IVec3::new(7, 0, 12), None);
    assert_eq!(attempt(&mut c), None);
    assert_eq!(checks.get(), 2 * first);
    c.pile.budget.retry_ticks = 0;
    assert_eq!(attempt(&mut c), None);
    assert_eq!(checks.get(), 3 * first);
    c.pile.budget.retry_ticks = 1;
    assert_eq!(attempt(&mut c), None);
    assert_eq!(attempt(&mut c), None);
    assert_eq!(checks.get(), 4 * first);
}

#[test]
fn a_stationary_blocker_can_be_edited_in_place() {
    let mut c = Court::new();
    let mut props = [c.prop(0.49, 11.)];
    let mut other = c.prop(-2.52, 11.);
    c.world.sim.bodies[props[0].id.0].sleep();
    c.pile.budget.retry_ticks = 2;
    assert_eq!(c.next(&mut props), None);
    other.volume.set_voxel(IVec3::X * 2, None);
    other.rebake(&mut c.world);
    c.world.sim.bodies[props[0].id.0].sleep();
    for _ in 1..10 {
        assert_eq!(c.next(&mut props), None);
    }
    assert_eq!(c.next(&mut props), Some(0));
}

#[test]
fn resting_on_a_blocked_fit_requires_explicit_opt_in() {
    for (rest, stacked) in [(false, false), (true, false), (true, true)] {
        let mut c = Court::new();
        let z = if stacked {
            let mut bottom = c.prop(0., 11.);
            assert_eq!(c.next(std::slice::from_mut(&mut bottom)), Some(0));
            10.
        } else {
            11.
        };
        let mut props = [c.prop(0., z)];
        let id = props[0].id;
        c.world.sim.bodies[id.0].wake_up(true);
        let anchor = Anchor {
            center: [0., 0., 11.].into(),
            radius: 5.,
        };
        c.load();
        for _ in 0..80 {
            assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
            if c.pile.ready_to_pack(&c.world, id) {
                break;
            }
        }
        assert!(c.pile.ready_to_pack(&c.world, id));
        c.world
            .spawn(crate::Body::ball([0.5, 0.5, z + 0.5].into(), 0.25, 1.))
            .unwrap();
        if rest {
            c.pile.budget.rest_blocked = true;
        }
        assert_eq!(c.next(&mut props), None);
        assert_eq!(c.world.resting_debris(id), rest);
    }
}

#[test]
fn an_exhausted_cell_budget_stops_even_the_cheap_scan() {
    let mut c = Court::new();
    let mut props = [c.prop(0., 1.), c.prop(4., 11.)];
    c.pile.budget.cells = 3;
    let mut visits = 0;
    let merged = c
        .pile
        .pack_next(
            &mut c.world,
            &mut c.scene,
            &mut c.materials,
            &mut props,
            |p| {
                visits += 1;
                Some(p.debris())
            },
            |_| true,
        )
        .unwrap();
    assert_eq!(merged, None);
    assert_eq!(visits, 1);
    assert_eq!(c.next(&mut props), Some(1));
}
