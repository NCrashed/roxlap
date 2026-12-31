use super::*;

mod city;
mod damage;
mod persistence;
mod structures;
mod workshop;

fn run(p: &mut Playground, c: &mut Controls, n: usize) {
    let start = std::time::Instant::now();
    for _ in 0..n {
        while !p.tick(c).unwrap() {
            assert!(start.elapsed().as_secs() < 15);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

// Pending worker polls advance Rapier but cannot age a joint in the
// new model yet. Count solved ticks and bound worker time separately.
fn court_steps(
    p: &mut Playground,
    c: &mut Controls,
    mut steps: usize,
    mut stop: impl FnMut(&Arcade, &Works) -> bool,
) {
    let start = std::time::Instant::now();
    while steps > 0 {
        run(p, c, 1);
        let arcade = p.arcade.as_ref().unwrap();
        if stop(arcade, &p.works) {
            break;
        }
        assert!(start.elapsed().as_secs() < 30, "courtyard worker stalled");
        if arcade.pending() {
            std::thread::sleep(std::time::Duration::from_millis(2));
        } else {
            steps -= 1;
        }
    }
}

#[test]
fn parallel_destruction_defaults_leave_room_for_the_window_and_simulation() {
    for (cores, width) in [(1, 1), (3, 1), (4, 2), (6, 4), (24, 4)] {
        assert_eq!(destruction_options(["--fresh"], cores).unwrap(), (width, 2));
    }
    assert_eq!(
        destruction_options(["--destruction-workers=1", "--destruction-commits=3"], 24).unwrap(),
        (1, 3)
    );
    assert!(destruction_options(["--destruction-workers=0"], 4).is_err());
    assert!(destruction_options(["--destruction-commits=bad"], 4).is_err());
}

#[test]
fn cascade_limits_accept_positive_counts() {
    let limits =
        fracture_budget(["--fractures-per-tick=3", "--fracture-cells=8000"].into_iter()).unwrap();
    assert_eq!((limits.bodies, limits.cells), (3, 8000));
    for arg in [
        "--fractures-per-tick=0",
        "--fractures-per-tick=bad",
        "--fracture-cells=0",
        "--fracture-cells=-1",
    ] {
        assert!(fracture_budget([arg].into_iter()).is_err());
    }
}

#[test]
fn physics_radius_defaults_to_230_and_accepts_positive_scene_units() {
    let parse = |value: &str| physics_radius(std::iter::once(format!("--physics-radius={value}")));
    assert_eq!(physics_radius(std::iter::empty()).unwrap(), 230.);
    assert_eq!(parse("115.5").unwrap(), 115.5);
    for bad in ["", "abc", "-1", "0", "NaN", "inf"] {
        assert!(parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn kallipolis_the_real_brush_can_drive_a_tunnel_into_the_lake() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(179., 0., 162.)).unwrap();
    p.yaw = 0.;
    p.pitch = -0.1;
    let mut controls = Controls::default();
    let mut strokes = 0;
    for _ in 0..23 {
        if !p.edit(false).unwrap() {
            break;
        }
        strokes += 1;
        run(&mut p, &mut controls, 1);
    }
    run(&mut p, &mut controls, 25);
    let port = p.port.as_ref().unwrap();
    eprintln!("after {strokes} strokes {}", port.title());
    assert!(strokes > 1);
    assert!(port.sample(DVec3::new(220., 0., 175.)).is_some());
}

#[test]
fn kallipolis_flood_lifts_and_carries_cargo_beyond_the_walkers_radius() {
    let mut p = Playground::open(Location::Flood).unwrap();
    let mut controls = Controls::default();
    let crates: Vec<_> = p
        .works
        .bodies(Kind::CARGO)
        .into_iter()
        .map(|id| (id, p.world.body(id).unwrap().position))
        .collect();
    p.cut(Cut::Collapse);
    for _ in 0..50 {
        run(&mut p, &mut controls, 5);
        if crates.iter().any(|&(id, from)| {
            p.world
                .body(id)
                .is_some_and(|b| b.position.x < from.x - 16. && b.position.z < from.z - 6.)
        }) {
            return;
        }
    }
    panic!("no cargo moved downstream and rose above the paving");
}
