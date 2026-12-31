use super::*;
const A: Pos = [-1, 0, 0];
const B: Pos = [1, 0, 0];

fn mask(holes: &[[i32; 3]]) -> u64 {
    CutCells::mask(|p| holes.contains(&p))
}
fn bore(n: i32) -> u64 {
    CutCells::mask(|[_, y, z]| y < n && z == 2)
}
fn supply() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in [-1, 1] {
        for z in -3..=0 {
            let p = [x, 0, z];
            w.set_open(p, true);
            if x < 0 {
                w.add(p, Species::Water, FULL);
                let mut heat = HeatStore::at(FULL, 100).unwrap();
                w.contact(p, &mut heat, u32::MAX);
            }
        }
    }
    w
}
#[test]
fn tiny_openings_need_face_connected_air_and_meter_the_real_section() {
    let run = |bits| {
        let mut w = supply();
        let initial = (w.inventory().water, w.total_energy());
        let mut cuts = CutCells::new([([0; 3], bits)]);
        let mut jets = vec![];
        for _ in 0..12 {
            cuts.step(&mut w, 39.24, &mut jets, 100);
            let flying = jets.iter().map(WaterJet::water).map(u64::from).sum::<u64>();
            let energy = jets.iter().map(WaterJet::energy).sum::<u64>();
            assert_eq!(
                initial,
                (
                    w.inventory().water + cuts.water() + flying,
                    w.total_energy() + cuts.energy() + energy
                )
            );
        }
        (cuts.water(), jets)
    };
    let blind = mask(&[[0, 0, 2], [1, 0, 2], [2, 0, 2], [3, 1, 2]]);
    assert_eq!(run(blind), (3 * u64::from(FULL / 64), vec![]));
    let offset = blind | mask(&[[2, 1, 2]]);
    assert!(!run(offset).1.is_empty());
    let (held, jets) = run(bore(1));
    assert_eq!(held, u64::from(FULL / 16));
    let start = jets[0].segment()[0];
    assert_eq!([start[1], start[2]], [0.125, 0.625]);
    assert!(start[0] >= 1. && start[0] < 1.001);
    let sum = |list: Vec<WaterJet>| list.iter().map(WaterJet::water).sum::<u32>();
    assert!(sum(run(bore(2)).1) > sum(jets));
}

#[test]
fn a_submerged_bore_feeds_the_other_column_without_launching_parcels() {
    let mut w = supply();
    w.add(B, Species::Water, FULL);
    let initial = (w.inventory().water, w.total_energy());
    let mut cuts = CutCells::new([([0; 3], bore(1))]);
    let mut jets = vec![];
    for _ in 0..96 {
        cuts.step(&mut w, 39.24, &mut jets, 25);
    }
    assert!(jets.is_empty());
    assert_eq!(w.depth(A), w.depth(B));
    assert_eq!(w.depth(A), Some(2.46875));
    assert_eq!(
        (
            w.inventory().water + cuts.water(),
            w.total_energy() + cuts.energy()
        ),
        initial
    );
}

#[test]
fn holds_while_capped_and_drains_a_one_voxel_groove_when_feed_runs_dry() {
    let mut w = supply();
    let mut cuts = CutCells::new([([0; 3], bore(1))]);
    let mut jets = vec![];
    for _ in 0..10 {
        cuts.step(&mut w, 39.24, &mut jets, 0);
    }
    assert!(jets.is_empty());
    assert_eq!(w.depth(B), Some(0.));
    assert_eq!(cuts.water(), 4096);
    for z in -3..=0 {
        w.take([-1, 0, z], Species::Water, FULL);
    }
    let heat = cuts.energy();
    for _ in 0..6 {
        cuts.step(&mut w, 39.24, &mut jets, 32);
    }
    assert_eq!(cuts.water(), 0);
    assert_eq!(w.inventory().water, 4096);
    assert_eq!(w.total_energy(), heat);
}

#[test]
fn only_wet_faces_feed_a_cut_and_a_sealed_crest_holds_back_the_water() {
    let mut w = supply();
    for z in -3..=0 {
        w.take([-1, 0, z], Species::Water, FULL);
    }
    w.add(A, Species::Water, FULL / 4);
    let mut c = CutCells::new([([0; 3], bore(1))]);
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 0);
    let bits = mask(&[
        [0, 1, 3],
        [1, 1, 3],
        [1, 1, 2],
        [2, 1, 2],
        [3, 1, 2],
        [3, 1, 3],
    ]);
    let mut c = CutCells::new([([0; 3], bits)]);
    for _ in 0..10 {
        c.step(&mut w, 0., &mut vec![], 0);
    }
    assert_eq!(c.water(), 2048);
    assert_eq!(w.depth(B), Some(0.));
    w.add(A, Species::Water, FULL / 2);
    for _ in 0..12 {
        c.step(&mut w, 0., &mut vec![], 0);
    }
    assert!(w.depth(B).unwrap() > 0.);
}

#[test]
fn mixed_to_open_migration_checks_the_whole_transaction_first() {
    let mut w = FluidWorld::default();
    let mut cuts = CutCells::new([(A, bore(1)), (B, 0), ([0; 3], u64::MAX)]);
    let a = CutWater {
        voxel: [-4, 0, 2],
        water: 1024,
        heat: 8193,
    };
    let b = CutWater {
        voxel: [-1, 0, 2],
        water: 1024,
        heat: 7,
    };
    for bad in [
        a,
        CutWater { heat: 524_289, ..b },
        CutWater { water: 0, ..b },
        CutWater { water: 1025, ..b },
        CutWater {
            voxel: [-1, 1, 2],
            ..b
        },
    ] {
        assert!(cuts.restore(&mut w, &[a, bad]).is_err());
        assert_eq!(cuts.water(), 0);
    }
    cuts.restore(&mut w, &[a, b]).unwrap();
    assert!(cuts.restore(&mut w, &[a]).is_err());
    let saved = cuts.wet().collect::<Vec<_>>();
    assert_eq!(saved, [a, b]);
    w.set_open(A, true);
    w.add(A, Species::Smoke, FULL - 2047);
    let mut next = CutCells::new([(A, u64::MAX)]);
    assert!(next.restore(&mut w, &saved).is_err());
    assert_eq!(w.inventory().water, 0);
    w.take(A, Species::Smoke, 1);
    next.restore(&mut w, &saved).unwrap();
    assert_eq!(w.inventory().water, 2048);
    assert_eq!(w.total_energy(), 8200);
    assert_eq!(next.water(), 0);
    next.step(&mut w, 0., &mut vec![], 0);
}

#[test]
fn a_y_bore_crosses_a_negative_cell_seam_with_a_subcell_outlet() {
    let mut w = FluidWorld::default();
    for y in [-2, 1] {
        w.set_open([0, y, 0], true);
    }
    w.add([0, 1, 0], Species::Water, FULL);
    let bits = CutCells::mask(|[x, _, z]| x == 2 && z == 3);
    let mut c = CutCells::new([([0, -1, 0], bits), ([0; 3], bits)]);
    let mut jets = vec![];
    for _ in 0..12 {
        c.step(&mut w, 39.24, &mut jets, 1);
    }
    assert_eq!(c.water(), 8192);
    assert_eq!(jets.len(), 1);
    let mut jet = jets.pop().unwrap();
    let a = jet.segment()[0];
    assert_eq!(a, [0.625, (-1f64).next_down(), 0.875]);
    jet.advance(&mut w);
    assert!(jet.segment()[1][1] < a[1]);
}

#[test]
fn one_hot_masks_and_a_single_maximum_heat_quantum_round_trip() {
    assert_eq!(CutCells::mask(|_| false), 0);
    assert_eq!(CutCells::mask(|_| true), u64::MAX);
    assert_eq!(mask(&[[0, 0, 0], [3, 3, 3]]), 1 | (1 << 63));
    let mut w = FluidWorld::default();
    let mut c = CutCells::new([([0; 3], 1)]);
    let a = CutWater {
        voxel: [0; 3],
        water: 1,
        heat: 512,
    };
    assert!(
        c.restore(
            &mut w,
            &[CutWater {
                water: 0,
                heat: 0,
                ..a
            }]
        )
        .is_err()
    );
    c.restore(&mut w, &[a]).unwrap();
    assert_eq!(c.wet().next(), Some(a));
}

fn primed(bits: u64) -> CutCells {
    let mut c = CutCells::new([([0; 3], bits)]);
    let mut w = FluidWorld::default();
    let mut all = vec![];
    CutCells::mask(|p| {
        if bits & mask(&[p]) != 0 {
            all.push(CutWater {
                voxel: p,
                water: 1024,
                heat: 0,
            });
        }
        true
    });
    c.restore(&mut w, &all).unwrap();
    c
}

#[test]
fn two_inlets_at_a_corner_share_a_single_voxel_budget() {
    // Three ports compete for one corner voxel.
    let mut w = FluidWorld::default();
    let above = [0, 0, -1];
    let side = [0, -1, 0];
    for p in [above, A, side, B] {
        w.set_open(p, true);
    }
    w.add(above, Species::Water, FULL);
    w.add(A, Species::Water, FULL);
    let mut c = CutCells::new([([0; 3], 1)]);
    let mut jets = vec![];
    c.step(&mut w, 39.24, &mut jets, 25);
    assert_eq!(c.water(), 1024);
    assert!(jets.is_empty());
    assert_eq!(w.sample(above).unwrap().water, FULL - 1024);
    c.step(&mut w, 39.24, &mut jets, 25);
    assert_eq!(jets.len(), 1);
    assert_eq!(jets[0].segment()[0], [0.125, 0f64.next_down(), 0.125]);
    assert_eq!(
        jets[0].water(),
        (0.62 * (2. * 39.24 * (1.125 - 1. / 64.) / 900f64).sqrt() * 4096.).round() as u32
    );
}

#[test]
fn spare_face_capacity_and_the_wet_centroid_set_the_exact_transfer() {
    let mut w = FluidWorld::default();
    for p in [A, B] {
        w.set_open(p, true);
    }
    let mut c = primed(bore(1));
    w.add(A, Species::Water, FULL);
    let mut jets = vec![];
    c.step(&mut w, 0., &mut jets, 5);
    assert_eq!(w.sample(B).unwrap().water, FULL / 32);
    assert!(jets.is_empty());
    w.add(B, Species::Water, FULL);
    w.add(A, Species::Water, FULL);
    w.take(B, Species::Water, 2);
    c.step(&mut w, 39.24, &mut jets, 5);
    assert_eq!(w.sample(B).unwrap().water, FULL - 1);
    assert_eq!(w.sample(A).unwrap().water, FULL - 1);
    w.take(B, Species::Water, FULL);
    w.add(B, Species::Water, 3 * FULL / 8);
    c.step(&mut w, 39.24, &mut jets, 5);
    assert!(jets.is_empty());
    assert_eq!(w.sample(B).unwrap().water, 3 * FULL / 8 + FULL / 32);
}

#[test]
fn a_bottom_port_drains_into_the_cell_below_and_never_fires_sideways() {
    let lower = [0, 0, 1];
    let mut w = FluidWorld::default();
    for p in [lower, A] {
        w.set_open(p, true);
    }
    w.add(A, Species::Water, FULL);
    let mut c = primed(mask(&[[0, 1, 3]]));
    let mut jets = vec![];
    c.step(&mut w, 39.24, &mut jets, 1);
    assert!(jets.is_empty());
    assert_eq!(w.inventory().water, u64::from(FULL));
    assert_eq!(w.sample(lower).unwrap().water, FULL / 32);
    w.take(A, Species::Water, FULL);
    w.set_open(A, false);
    c.step(&mut w, 39.24, &mut jets, 1);
    assert_eq!(c.water(), 0);
    assert_eq!(w.sample(lower).unwrap().water, 3 * FULL / 64);
    // With a full receiver below, the side is the only free outlet.
    w.add(lower, Species::Water, FULL);
    w.set_open(A, true);
    let mut c = primed(mask(&[[0, 1, 3]]));
    c.step(&mut w, 39.24, &mut jets, 1);
    assert_eq!(w.sample(A).unwrap().water, FULL / 64);
}

#[test]
fn an_exactly_dry_lip_stays_dry_and_partial_voxels_only_take_the_deficit() {
    let mut w = FluidWorld::default();
    w.set_open(A, true);
    w.add(A, Species::Water, 3 * FULL / 8);
    let mut c = CutCells::new([([0; 3], bore(1))]);
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 0);
    c.restore(
        &mut w,
        &[CutWater {
            voxel: [0, 0, 2],
            water: 191,
            heat: 1,
        }],
    )
    .unwrap();
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 191);
    w.add(A, Species::Water, FULL);
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 1024);
    assert_eq!(w.sample(A).unwrap().water, FULL - 833);
}

#[test]
fn a_single_quantum_drains_from_an_unfed_open_lip_once() {
    let mut w = FluidWorld::default();
    w.set_open(A, true);
    let mut c = CutCells::new([([0; 3], bore(1))]);
    c.restore(
        &mut w,
        &[CutWater {
            voxel: [0, 0, 2],
            water: 1,
            heat: 5,
        }],
    )
    .unwrap();
    c.step(&mut w, 39.24, &mut vec![], 1);
    assert_eq!(w.inventory().water, 1);
    assert_eq!(w.total_energy(), 5);
    assert_eq!(c.water(), 0);
}

#[test]
fn a_congested_equal_head_channel_leaves_the_last_visit_for_a_distant_inlet() {
    // Seventeen wet ports share fifteen full voxels. Each search can
    // rule out every outlet, leaving one visit from the 16 x 16 budget.
    let mut w = FluidWorld::default();
    let mut cells = vec![([2, 0, 0], mask(&[[0, 1, 1]]))];
    for y in 0..4 {
        let bits = CutCells::mask(|[x, j, z]| {
            let at = y * 4 + j;
            x == 0 && ((at < 14 && z == 1) || (at == 13 && z == 0))
        });
        cells.push(([0, y, 0], bits));
    }
    let mut c = CutCells::new(cells);
    let mut wet = Vec::new();
    for y in 0..14 {
        wet.push(CutWater {
            voxel: [0, y, 1],
            water: 1024,
            heat: 0,
        });
    }
    wet.push(CutWater {
        voxel: [0, 13, 0],
        water: 1024,
        heat: 0,
    });
    c.restore(&mut w, &wet).unwrap();
    for [x, y] in [[-1, 0], [-1, 1], [-1, 2], [-1, 3], [0, -1], [0, 3], [1, 0]] {
        for z in -1..=0 {
            if [x, y, z] != [0, 3, 0] {
                let p = [x, y, z];
                w.set_open(p, true);
                w.add(p, Species::Water, FULL);
            }
        }
    }
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 16 * 1024);
    assert_eq!(w.sample([1, 0, -1]).unwrap().water, FULL - 1024);
}
