use super::*;

const G: f64 = 39.24; // four 0.25 m cells per metre
const PATH: [Pos; 3] = [[14, 1, 0], [15, 1, 0], [16, 1, 0]];

fn nozzle(h: i32) -> FluidWorld {
    let mut w = FluidWorld::default();
    for z in 0..h {
        let p = [14, 1, -z];
        w.set_open(p, true);
        w.add(p, Species::Water, FULL);
        let mut hot = HeatStore::at(FULL, 100).unwrap();
        w.contact(p, &mut hot, u32::MAX);
    }
    w.set_open(PATH[1], true);
    for x in 16..=32 {
        for z in 0..=5 {
            w.set_open([x, 1, z], true);
        }
    }
    w
}

fn throw(h: i32) -> (u32, i32) {
    let mut w = nozzle(h);
    let initial = w.inventory();
    let heat = w.total_energy();
    let mut jet = w.launch_jet(&PATH, G).unwrap();
    let size = jet.water();
    let speed = (2. * G * (f64::from(h) - 0.5)).sqrt();
    let mut previous = jet.segment()[1];
    for i in 1..=30 {
        assert_eq!(w.inventory().water + u64::from(jet.water()), initial.water);
        assert_eq!(w.total_energy() + jet.energy(), heat);
        jet.advance(&mut w);
        if jet.water() == 0 {
            break;
        }
        let [a, b] = jet.segment();
        assert_eq!(a, previous);
        let t = f64::from(i) * FluidWorld::STEP;
        assert!((b[0] - 16. - speed * t).abs() < 1e-8);
        assert!((b[2] - 0.5 - G * t * t * 0.5).abs() < 1e-8);
        previous = b;
    }
    assert_eq!(jet.water(), 0);
    assert_eq!(w.inventory(), initial);
    assert_eq!(w.total_energy(), heat);
    let x = (16..=32)
        .find(|&x| w.sample([x, 1, 5]).unwrap().water == size)
        .unwrap();
    (size, x - 16)
}

#[test]
fn jet_discharge_and_range_grow_with_head_and_preserve_heat() {
    let (low, near) = throw(1);
    let (high, far) = throw(5);
    assert!(high.abs_diff(3 * low) < 3);
    assert!(near > 0 && far >= 2 * near);
    eprintln!("one layer {low} quanta at {near} cells, five {high} at {far}");
}

#[test]
fn jet_path_cannot_skip_a_closed_face_or_a_flooded_exit() {
    let mut w = nozzle(5);
    w.set_gate(PATH[1], PATH[2], false);
    assert!(w.launch_jet(&PATH, G).is_none());
    w.set_gate(PATH[1], PATH[2], true);
    assert!(w.launch_jet(&[PATH[0], PATH[2]], G).is_none());
    assert!(w.launch_jet(&[PATH[0], [14, 1, -1]], G).is_none());
    assert!(w.launch_jet(&[], G).is_none());
    assert!(w.launch_jet(&PATH, 0.).is_none());
    assert!(w.launch_jet(&PATH, f64::NAN).is_none());
    w.add(PATH[2], Species::Water, FULL);
    assert!(w.launch_jet(&PATH, G).is_none());
    assert_eq!(w.inventory().water, u64::from(6 * FULL));
}

#[test]
fn jet_hits_the_first_wall_and_waits_for_room_instead_of_losing_mass() {
    let mut w = nozzle(5);
    w.set_gate([17, 1, 0], [18, 1, 0], false);
    let mut jet = w.launch_jet(&PATH, G).unwrap();
    let size = jet.water();
    jet.advance(&mut w);
    jet.advance(&mut w);
    w.add([17, 1, 0], Species::Water, FULL - 1);
    let heat = w.total_energy() + jet.energy();
    jet.advance(&mut w);
    jet.advance(&mut w);
    assert_eq!(jet.water(), size - 1);
    assert_eq!(w.sample([18, 1, 0]).unwrap().water, 0);
    assert_eq!(heat, w.total_energy() + jet.energy());
    w.take([17, 1, 0], Species::Water, FULL);
    w.set_gate([17, 1, 0], [18, 1, 0], true);
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    assert_eq!(w.sample([17, 1, 0]).unwrap().water, size - 1);
}

#[test]
fn jet_draws_partial_layers_in_order_including_heat() {
    let mut w = nozzle(2);
    let top = [14, 1, -1];
    w.take(top, Species::Water, FULL - 1);
    let heat = w.total_energy();
    let jet = w.launch_jet(&PATH, G).unwrap();
    assert_eq!(jet.water(), 8484);
    assert_eq!(w.sample(top).unwrap().water, 0);
    assert_eq!(w.sample(PATH[0]).unwrap().water + jet.water(), FULL + 1);
    assert_eq!(heat, jet.energy() + w.total_energy());
    w.take(PATH[0], Species::Water, FULL);
    assert!(w.launch_jet(&PATH, G).is_none());
    w.add(PATH[0], Species::Water, FULL / 2);
    let trickle = w.launch_jet(&PATH, G).unwrap();
    assert_eq!(trickle.water(), 3000);
    assert_eq!(trickle.segment()[0], [16., 1.5, 0.75]);
    let mut w = nozzle(1);
    w.add(PATH[2], Species::Water, FULL / 2);
    assert!(w.launch_jet(&PATH, G).is_none());
}

#[test]
fn jet_moves_through_negative_y_and_lands_on_a_rising_pool() {
    let mut w = FluidWorld::default();
    let bore = [[2, 0, 0], [2, -1, 0]];
    for p in [bore[0], bore[1], [2, -1, -1], [2, -1, 1]] {
        w.set_open(p, true);
    }
    w.add(bore[0], Species::Water, FULL);
    let mut jet = w.launch_jet(&bore, G).unwrap();
    let amount = jet.water();
    assert!(jet.segment()[0][1].is_sign_negative());
    w.add(bore[1], Species::Water, FULL);
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    assert_eq!(w.sample([2, -1, -1]).unwrap().water, amount);
    assert_eq!(w.inventory().water, u64::from(2 * FULL));
}

#[test]
fn jet_crosses_the_first_face_before_the_second_at_a_corner() {
    // Both face crossings occur at t=1. Use horizontal travel first
    // and deposit in the last open cell before the closed lower face.
    let mut w = nozzle(4);
    let mut jet = w.launch_jet(&PATH, 900.).unwrap();
    w.set_open([16, 1, 1], false);
    w.set_open([17, 1, 1], false);
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    assert!(w.sample([17, 1, 0]).unwrap().water > 0);
}

#[test]
fn jet_empty_and_vertical_routes_do_not_draw_the_reservoir() {
    let mut w = nozzle(1);
    let above = [14, 1, -1];
    w.set_open(above, true);
    assert!(w.launch_jet(&[PATH[0], above], G).is_none());
    w.take(PATH[0], Species::Water, FULL);
    assert!(w.launch_jet(&PATH, G).is_none());
}

#[test]
fn jet_records_reject_impossible_mass_heat_and_motion() {
    // Same bincode field order as the persistent water parcel.
    let zeros = [0_f64; 3];
    let decode = |velocity: [f64; 3], gravity: f64, amount: u32, heat: u64| {
        let bytes = bincode::serialize(&(zeros, zeros, velocity, gravity, amount, heat)).unwrap();
        bincode::deserialize::<WaterJet>(&bytes)
    };
    assert!(decode([1., 0., 1.], 1., FULL, u64::from(FULL) * 512).is_ok());
    assert!(decode([0., 1.01, 0.], 1., FULL, 0).is_err());
    assert!(decode(zeros, 1.1, FULL, 0).is_err());
    assert!(decode(zeros, 0., FULL + 1, 0).is_err());
    assert!(decode(zeros, 0., 1, 513).is_err());
    assert!(decode(zeros, 0., 0, 0).is_ok());
}

#[test]
fn jet_can_hit_a_closed_floor_before_reaching_the_next_side() {
    // At 270 cells/s² the second step crosses z=1 before x=18.
    let mut w = nozzle(4);
    let mut jet = w.launch_jet(&PATH, 270.).unwrap();
    w.set_open([17, 1, 1], false);
    jet.advance(&mut w);
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    assert!(w.sample([17, 1, 0]).unwrap().water > 0);
}

#[test]
fn jet_meets_the_top_of_a_partial_pool_and_waits_at_an_unloaded_page() {
    // At 225 cells/s² the first step ends exactly 5/8 down the cell.
    let mut w = nozzle(1);
    let mut jet = w.launch_jet(&PATH, 225.).unwrap();
    let mut skim = jet.clone();
    w.add(PATH[2], Species::Water, 1);
    skim.advance(&mut w);
    assert_eq!(skim.water(), jet.water());
    w.add(PATH[2], Species::Water, 3 * FULL / 8 - 1);
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    let page = w.evict(PATH[2]).unwrap();
    let stored = skim.water();
    skim.advance(&mut w);
    assert_eq!(skim.water(), stored);
    assert!(w.restore(page).is_ok());
    skim.advance(&mut w);
    assert_eq!(skim.water(), 0);
}

#[test]
fn intercepted_jet_deposits_here_and_retries_the_hot_remainder_at_rest() {
    let mut w = nozzle(4);
    let mut jet = w.launch_jet(&PATH, G).unwrap();
    jet.advance(&mut w);
    let at = jet.segment()[1];
    let dose = jet.water();
    w.add(PATH[2], Species::Water, FULL - 1);
    let initial = w.inventory().water + u64::from(dose);
    let heat = w.total_energy() + jet.energy();
    let hit = jet.land(&mut w).unwrap();
    assert_eq!(hit.solid, PATH[2]);
    assert_eq!(hit.point, at);
    assert!((hit.velocity[0] - (2. * G * 3.5).sqrt()).abs() < 1e-8);
    assert!((hit.velocity[2] - G * FluidWorld::STEP).abs() < 1e-8);
    assert!(jet.land(&mut w).is_none());
    assert_eq!(jet.segment(), [at; 2]);
    assert_eq!(jet.water(), dose - 1);
    assert_eq!(w.total_energy() + jet.energy(), heat);
    w.take(PATH[2], Species::Water, dose);
    let remaining = w.total_energy() + jet.energy();
    jet.advance(&mut w);
    assert_eq!(jet.water(), 0);
    assert_eq!(w.inventory().water + u64::from(dose), initial);
    assert_eq!(w.total_energy(), remaining);
}

#[test]
fn a_moving_wall_receives_normal_jet_momentum_only_once() {
    let mut w = nozzle(4);
    let rock = [17, 1, 0];
    w.move_solid(&std::collections::BTreeSet::new(), &[rock].into(), 0)
        .unwrap();
    let mut jet = w.launch_jet(&PATH, G).unwrap();
    let amount = jet.water();
    assert!(jet.advance_with_impact(&mut w).is_none());
    w.add(PATH[2], Species::Water, FULL);
    let hit = jet.advance_with_impact(&mut w).unwrap();
    assert_eq!(hit.solid, rock);
    assert_eq!(hit.point[0], 17.);
    assert_eq!(hit.point[1], 1.5);
    assert!(hit.point[2] > 0.5 && hit.point[2] < 0.6);
    assert_eq!(hit.water, amount);
    assert!((hit.velocity[0] - (2. * G * 3.5).sqrt()).abs() < 1e-8);
    assert_eq!(&hit.velocity[1..], &[0., 0.]);
    assert_eq!(jet.water(), amount);
    assert!(jet.advance_with_impact(&mut w).is_none());
    w.take(PATH[2], Species::Water, amount);
    assert!(jet.advance_with_impact(&mut w).is_none());
    assert_eq!(jet.water(), 0);
}
