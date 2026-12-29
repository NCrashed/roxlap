use super::*;

#[test]
fn no_pressure_and_a_closed_gate_both_hold_the_difference() {
    for (open, mode) in [(true, Mode::Gravity), (false, Mode::Linked)] {
        let mut tube = Tube::new(32, 17, 1, open);
        for tick in 0..300 {
            tube.step(mode, tick);
        }
        assert_eq!(tube.levels(), [17 * FULL, FULL]);
    }
}

#[test]
fn local_compression_pushes_water_up_the_other_arm() {
    let mut tube = Tube::new(8, 17, 1, true);
    for tick in 0..300 {
        tube.step(Mode::Local, tick);
    }
    let [a, b] = tube.levels();
    assert!(a < 17 * FULL && b > FULL);
    assert_eq!(tube.mass(), (8 + 18) * u64::from(FULL));
}

#[test]
fn link_balances_in_either_direction_without_overshoot_or_loss() {
    for (l, r) in [(17, 1), (1, 17), (5, 0), (9, 9)] {
        let mut tube = Tube::new(128, l, r, true);
        let mut gap = l.abs_diff(r) * FULL;
        let initial = tube.mass();
        for tick in 0..300 {
            tube.step(Mode::Linked, tick);
            let [a, b] = tube.levels();
            assert!(a.abs_diff(b) <= gap);
            assert!(if l > r { a >= b } else { b >= a });
            gap = a.abs_diff(b);
            assert_eq!(tube.mass(), initial);
        }
        assert!(gap <= 1);
    }
}

#[test]
fn faces_have_no_wraparound_or_repeated_edges() {
    let faces = Faces::new([2, 3, 4], |_, _| true);
    assert_eq!(faces.len(), 12 + 16 + 18);
    let mut mass = vec![0; 24];
    mass[0] = FULL;
    faces.step(&mut mass, 0, gravity);
    assert_eq!(mass.iter().sum::<u32>(), FULL);
    assert_eq!(mass[..6].iter().sum::<u32>(), 0);
}

#[test]
fn water_and_tracers_are_conserved_across_many_3d_sweeps() {
    let faces = Faces::new([4, 5, 6], |_, _| true);
    let mut water: Vec<_> = (0..120).map(|i| (i * 7919) % FULL).collect();
    let mut air: Vec<_> = water
        .iter()
        .map(|&m| Air {
            steam: m / 32,
            smoke: m / 53,
        })
        .collect();
    let totals = |water: &[u32], air: &[Air]| {
        (
            water.iter().sum::<u32>(),
            air.iter().map(|a| a.steam).sum::<u32>(),
            air.iter().map(|a| a.smoke).sum::<u32>(),
        )
    };
    let initial = totals(&water, &air);
    for tick in 0..120 {
        faces.step(&mut water, tick, local);
        faces.step(&mut air, tick, drift);
        assert_eq!(totals(&water, &air), initial);
    }
}

#[test]
fn boiler_to_cold_trap_conserves_water_heat_and_smoke() {
    let mut hot = Surface {
        water: FULL,
        heat: HOT + FULL,
    };
    let mut cold = Surface { water: 0, heat: 0 };
    let mut gas = [
        Air::default(),
        Air {
            steam: 0,
            smoke: 800,
        },
    ];
    let faces = Faces::new([1, 1, 2], |_, _| true);
    for tick in 0..20 {
        hot.exchange(&mut gas[1]);
        faces.step(&mut gas, tick, drift);
        cold.exchange(&mut gas[0]);
        let vapor = gas[0].steam + gas[1].steam;
        assert_eq!(hot.water + cold.water + vapor, FULL);
        assert_eq!(hot.heat + cold.heat + vapor * LATENT, HOT + FULL);
        assert_eq!(gas[0].smoke + gas[1].smoke, 800);
    }
    assert!(cold.water > 0 && gas[0].smoke > gas[1].smoke);
}

#[test]
fn compression_cannot_hide_a_nearly_full_cell_above_the_first_partial_cell() {
    let mut tube = Tube::new(8, 17, 1, true);
    tube.step(Mode::Local, 0);
    let [a, b] = tube.levels();
    assert!(a > 16 * FULL && b > FULL / 2);
}

#[test]
fn pressure_is_bounded_by_both_bore_and_length() {
    for width in [8, 512] {
        let mut tube = Tube::new(width, 17, 1, true);
        tube.step(Mode::Linked, 0);
        let rise = if width == 8 {
            FULL / 2
        } else {
            (8 * 16 * FULL).div_ceil(511 + 17 + 2)
        };
        assert_eq!(tube.levels(), [17 * FULL - rise, FULL + rise]);
    }
}

#[test]
fn equilibrium_and_one_quantum_differences_do_not_chatter() {
    for rule in [gravity, local] {
        assert_eq!(rule(99, 100, false), (99, 100));
        assert_eq!(rule(100, 99, false), (100, 99));
        assert_eq!(rule(150, 90, false), (120, 120));
        assert_eq!(rule(123, 456, true), (0, 579));
    }
    assert_eq!(gravity(400, FULL - 100, true), (300, FULL));
    let compressed = FULL + FULL / 512;
    assert_eq!(local(FULL, compressed, true), (FULL, compressed));
    assert_eq!(local(513, FULL, true), (512, FULL + 1));
}

#[test]
fn horizontal_diffusion_and_vertical_rise_respect_concentration_limits() {
    let a = Air {
        steam: 80,
        smoke: 0,
    };
    let b = Air {
        steam: 0,
        smoke: 80,
    };
    assert_eq!(
        drift(a, b, false),
        (
            Air {
                steam: 70,
                smoke: 10
            },
            Air {
                steam: 10,
                smoke: 70
            }
        )
    );
    assert_eq!(
        drift(a, b, true),
        (
            Air {
                steam: 70,
                smoke: 30
            },
            Air {
                steam: 10,
                smoke: 50
            }
        )
    );
    let saturated = Air {
        steam: FULL / 16,
        smoke: FULL / 16,
    };
    assert_eq!(drift(saturated, saturated, true), (saturated, saturated));
}

#[test]
fn plates_respect_water_capacity_and_latent_heat_budget() {
    let mut hot = Surface {
        water: 20,
        heat: HOT + LATENT * 3,
    };
    let mut air = Air::default();
    hot.exchange(&mut air);
    assert_eq!((hot.heat, hot.water, air.steam), (HOT, 17, 3));
    hot.exchange(&mut air);
    assert_eq!(air.steam, 3);
    let mut cold = Surface {
        water: FULL - 1,
        heat: 0,
    };
    cold.exchange(&mut air);
    assert_eq!((cold.heat, cold.water, air.steam), (LATENT, FULL, 2));
    cold.exchange(&mut air);
    assert_eq!(air.steam, 2);
}

#[test]
fn an_odd_tick_still_spreads_in_both_horizontal_directions() {
    let faces = Faces::new([2, 2, 1], |_, _| true);
    let mut water = [FULL, 0, 0, 0];
    faces.step(&mut water, 1, gravity);
    assert_eq!(water, [FULL / 4; 4]);
}

#[test]
fn saturation_and_chill_limit_phase_changes() {
    let mut air = Air {
        steam: FULL / 16,
        smoke: 1,
    };
    let mut hot = Surface {
        water: FULL,
        heat: HOT + FULL,
    };
    hot.exchange(&mut air);
    assert_eq!(hot.water, FULL);
    let mut cold = Surface {
        water: 0,
        heat: 80 * 4096 - LATENT,
    };
    cold.exchange(&mut air);
    assert_eq!(cold.water, 1);
    assert_eq!(local(FULL, FULL, true), (FULL - 127, FULL + 127));
}
