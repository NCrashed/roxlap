//! Conservation and propagation over a changing granular bed.
use roxlap_fluids::{
    flow::FULL as V,
    granular::{Bank, BankFlow, FULL as S, Soil},
    surge::West,
};

fn totals(cells: &[Bank]) -> [u64; 2] {
    [
        cells.iter().map(|b| u64::from(b.water() + b.pores())).sum(),
        cells
            .iter()
            .map(|b| u64::from(b.sand() + b.suspended()))
            .sum(),
    ]
}

#[test]
fn a_moving_bed_displaces_a_balanced_lake_without_losing_water() {
    let mut cells = vec![Bank::new(0, 8 * V).unwrap(); 3];
    let mut flow = BankFlow::new([3, 1], 9.);
    cells[0].deposit(S);
    for b in &mut cells {
        b.pour(2 * V - b.surface().floor());
    }
    let soil = Soil {
        permeability: 0,
        shear: u32::MAX,
        ..Soil::default()
    };
    for _ in 0..15 {
        let out = flow.advance(&mut cells, 0.1, soil, West::Closed);
        assert_eq!((out.water, out.sediment), (0, 0));
        assert_eq!(flow.velocity(1), [0.; 2]);
    }
    assert!(cells.iter().all(|b| b.surface().level() == 2 * V));
    cells[0].deposit(S);
    flow.advance(&mut cells, 0.01, soil, West::Closed);
    assert!(cells[1].water() > 2 * V);
    assert_eq!(cells[2].water(), 2 * V);
    assert!(flow.velocity(1)[0] > 0.);
    assert_eq!(totals(&cells), [u64::from(5 * V), u64::from(2 * S)]);
}

#[test]
fn a_breaker_entrains_sand_and_exports_both_species_downstream() {
    let mut cells = vec![Bank::new(0, 16 * V).unwrap(); 24];
    let mut flow = BankFlow::new([6, 4], 39.24);
    for b in &mut cells {
        b.deposit(2 * S);
    }
    cells[17].pour(10 * V);
    let initial = totals(&cells);
    let mut lost = [0u64; 2];
    let mut peak = 0;
    for _ in 0..120 {
        let out = flow.advance(&mut cells, 1. / 30., Soil::default(), West::Open);
        lost[0] += out.water;
        lost[1] += out.sediment;
        let got = totals(&cells);
        assert_eq!([got[0] + lost[0], got[1] + lost[1]], initial);
        peak = peak.max(cells[13].suspended());
    }
    assert!(peak > 0);
    assert!(lost[0] > u64::from(V) && lost[1] > 0);
}

#[test]
fn a_full_receiver_cannot_take_or_erase_a_parcel() {
    let mut cells = [Bank::new(0, 4 * V).unwrap(), Bank::new(0, 7).unwrap()];
    cells[0].pour(3 * V);
    let mut flow = BankFlow::new([1, 2], 20.);
    for _ in 0..3 {
        flow.advance(&mut cells, 0.03, Soil::default(), West::Closed);
        assert_eq!(cells[1].water(), 7);
        assert_eq!(cells[0].water(), 3 * V - 7);
    }
}

#[test]
fn a_last_quantum_carries_no_current_after_infiltration() {
    let mut cells = vec![Bank::new(0, 4 * V).unwrap(); 2];
    cells[0].pour(2 * V);
    cells[1].deposit(S);
    let mut flow = BankFlow::new([2, 1], 10.);
    flow.advance(&mut cells, 0.001, Soil::default(), West::Closed);
    assert!(cells[1].pores() > 0);
    assert_eq!(cells[1].water(), 0);
    assert_eq!(flow.velocity(1), [0.; 2]);
}

#[test]
fn separate_west_outlets_use_the_full_height_of_a_narrow_patch() {
    let mut cells = vec![Bank::new(0, 4 * V).unwrap(); 5];
    cells[4].pour(V);
    let mut flow = BankFlow::new([1, 5], 9.);
    let out = flow.advance(&mut cells, 0.05, Soil::default(), West::Open);
    assert_eq!(out.water, 4915);
    assert_eq!(cells[3].water(), 4915);
    assert!(flow.velocity(3)[1] < 0.);
}

#[test]
#[ignore = "release performance probe"]
fn broad_basin() {
    let size = [192, 128];
    let mut cells = vec![Bank::new(0, 16 * V).unwrap(); size[0] * size[1]];
    let mut flow = BankFlow::new(size, 39.24);
    for (i, b) in cells.iter_mut().enumerate() {
        b.deposit(S);
        b.pour(if i % size[0] < 32 { 6 * V } else { V });
    }
    let initial = totals(&cells);
    let mut times = Vec::new();
    for _ in 0..240 {
        let start = std::time::Instant::now();
        flow.advance(&mut cells, 1. / 30., Soil::default(), West::Closed);
        times.push(start.elapsed());
    }
    assert_eq!(totals(&cells), initial);
    assert!(cells[size[0] * 64 + 64].water() > V);
    times.sort_unstable();
    eprintln!(
        "192x128 30 Hz, 240 ticks. Median {:?}, p95 {:?}, max {:?}",
        times[120], times[227], times[239]
    );
}

#[test]
fn the_previous_tick_cannot_keep_a_still_suspension_aloft() {
    let mut cells = vec![Bank::new(0, 8 * V).unwrap(); 2];
    let mut flow = BankFlow::new([2, 1], 10.);
    cells[0].deposit(S);
    cells[0].pour(4 * V);
    let soil = Soil {
        shear: 0,
        permeability: 0,
        settling: 1,
        ..Soil::default()
    };
    flow.advance(&mut cells, 0.02, soil, West::Closed);
    let grains = cells[0].suspended();
    assert!(grains > 0);
    // Too short to carry one quantum on either face, still one soil tick.
    flow.advance(&mut cells, 1e-12, soil, West::Closed);
    assert_eq!(cells[0].suspended(), grains - 1);
}
