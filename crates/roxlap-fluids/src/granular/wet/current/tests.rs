use super::*;

fn face(step: usize, lower: usize, upper: usize, quanta: f64) -> FaceFlux {
    FaceFlux {
        step,
        lower: Some(lower),
        upper,
        volume: quanta / f64::from(CELL),
    }
}

#[test]
fn no_reexport_within_a_step_and_no_overbooking_a_mixed_receiver() {
    let mut banks = vec![Bank::new(0, 100).unwrap(); 4];
    banks[1] = Bank::new(0, 14).unwrap();
    banks[0].pour(20);
    banks[0].silt = 4;
    banks[3].pour(20);
    let mut t = Transport {
        banks: &mut banks,
        sites: &mut [Site::default(); 4],
        step: 0,
        out: Outfall::default(),
    };
    t.cross(face(0, 0, 1, 10.));
    t.cross(face(0, 1, 3, 7.));
    t.cross(face(0, 1, 3, -10.));
    assert_eq!(t.banks[1].surface.depth(), 0);
    assert_eq!(t.sites[0].sent, 10);
    assert_eq!(t.sites[3].sent, 4);
    t.cross(face(1, 1, 3, 7.));
    t.deliver();
    assert_eq!(t.banks[1].water(), 6);
    assert_eq!(t.banks[3].water(), 22);
    assert_eq!(t.banks[3].suspended(), 1);
}

#[test]
fn subquantum_flux_reverses_without_leaking_to_another_face_or_outlet() {
    let mut banks = vec![Bank::new(0, 100).unwrap(); 6];
    for b in &mut banks {
        b.pour(20);
    }
    let mut t = Transport {
        banks: &mut banks,
        sites: &mut [Site::default(); 6],
        step: 0,
        out: Outfall::default(),
    };
    for amount in [0.75, -0.5, 0.5] {
        t.cross(face(0, 0, 1, amount));
    }
    t.cross(face(0, 0, 2, 0.5));
    for upper in [0, 2, 4, 4] {
        t.cross(FaceFlux {
            lower: None,
            ..face(0, 0, upper, -0.5)
        });
    }
    t.cross(face(0, 0, 1, 0.25));
    t.deliver();
    assert_eq!(
        t.banks.iter().map(Bank::water).collect::<Vec<_>>(),
        [19, 21, 20, 20, 19, 20]
    );
    assert_eq!(t.out.water, 1);
}
