use super::*;
use crate::{GridTransform, VoxColor};
use glam::IVec3;

const DT: f64 = 1.0 / 60.0;

/// Flat ground: solid slab z ∈ 100..=110 over x/y ∈ 60..=160,
/// grid at the world origin — floor *surface* plane at z = 100.
fn ground_scene() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("grid present");
    grid.set_rect(
        IVec3::new(60, 60, 100),
        IVec3::new(160, 160, 110),
        Some(VoxColor(0x80_50_90_50)),
    );
    scene
}

fn body_on_ground(scene: &Scene) -> CharacterBody {
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 95.0));
    // Settle: fall to the floor.
    for _ in 0..120 {
        body.walk(scene, DT, WalkInput::default());
    }
    assert!(body.on_ground(), "settle: body must land");
    body
}

#[test]
fn falls_and_lands_flush_on_the_surface_plane() {
    let scene = ground_scene();
    let body = body_on_ground(&scene);
    // Feet rest exactly SKIN above (−z of) the z=100 plane.
    assert!(
        (body.pos().z - (100.0 - SKIN)).abs() < 1e-9,
        "feet at {} != {}",
        body.pos().z,
        100.0 - SKIN
    );
    assert_eq!(body.vel().z, 0.0);
    assert!(!body.hit_head());
}

/// Contact has to work wherever the surface is, not only on whole
/// world coordinates.
#[test]
fn stands_and_jumps_on_any_grid_placement() {
    let still = WalkInput::default();
    for (vws, yaw) in [(1.0, 0.0), (0.25, 0.0), (0.4, 0.0), (1.0, 0.6)] {
        for offset in [0.0, 0.05, 0.35, 0.6, 0.95] {
            let mut transform = GridTransform::at_scale(DVec3::splat(offset), vws);
            transform.rotation = glam::DQuat::from_rotation_z(yaw);
            let mut scene = Scene::new();
            let id = scene.add_grid(transform);
            let layer = (10.0 / vws) as i32;
            scene.grid_mut(id).unwrap().set_rect(
                IVec3::new(-20, -20, layer),
                IVec3::new(20, 20, layer),
                Some(VoxColor(0x8080_8080)),
            );
            let place = format!("vws {vws} yaw {yaw} offset {offset}");

            let mut body = CharacterBody::new(CharacterDef::default());
            let floor = f64::from(layer) * vws + offset;
            body.teleport(DVec3::new(0.3, 0.3, floor - 1.5));
            for _ in 0..60 {
                body.walk(&scene, DT, still);
            }
            for _ in 0..60 {
                body.walk(&scene, DT, still);
                assert!(body.on_ground(), "{place}");
            }
            let gap = floor - body.pos().z;
            assert!((0.0..=2.0 * SKIN).contains(&gap), "{place}: gap {gap}");
            let jump = WalkInput {
                jump: true,
                ..still
            };
            body.walk(&scene, DT, jump);
            assert!(body.vel().z < 0.0, "{place}: no jump");
        }
    }
}

/// Neither a point-sized nor a very flat body breaks the substep rule.
#[test]
fn tiny_bodies_land_on_a_thin_floor() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 0.1));
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::new(-20, -20, 100),
        IVec3::new(20, 20, 100),
        Some(VoxColor(0x8080_8080)),
    );
    for (radius, height) in [(0.0, 1.8), (0.4, 0.05), (0.02, 0.05)] {
        let mut body = CharacterBody::new(CharacterDef {
            radius,
            height,
            ..CharacterDef::default()
        });
        body.teleport(DVec3::new(0.35, 0.35, 5.0));
        for _ in 0..120 {
            body.walk(&scene, DT, WalkInput::default());
        }
        let z = body.pos().z;
        assert!(body.on_ground(), "r {radius} h {height}: z {z}");
        assert!((z - 10.0).abs() < 0.01, "r {radius} h {height}: z {z}");
    }
}

#[test]
fn walk_reaches_and_holds_walk_speed() {
    let scene = ground_scene();
    let mut body = body_on_ground(&scene);
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..180 {
        body.walk(&scene, DT, input);
    }
    let speed = body.vel().truncate().length();
    assert!(
        (speed - body.def().walk_speed).abs() < 1e-9,
        "converged speed {speed}"
    );
    assert!(body.on_ground());
}

#[test]
fn walk_into_wall_clamps_flush_and_slides() {
    let mut scene = ground_scene();
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        // Tall wall filling x ∈ 105..=106 in front of the body.
        grid.set_rect(
            IVec3::new(105, 60, 80),
            IVec3::new(106, 160, 110),
            Some(VoxColor(0x80_90_50_50)),
        );
    }
    let mut body = body_on_ground(&scene);
    let y0 = body.pos().y;
    let input = WalkInput {
        wish: DVec3::new(1.0, 1.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    // x face flush against the wall plane at x = 105…
    let expected_x = 105.0 - body.def().radius - SKIN;
    assert!(
        (body.pos().x - expected_x).abs() < 1e-9,
        "x {} != flush {}",
        body.pos().x,
        expected_x
    );
    assert_eq!(body.vel().x, 0.0, "blocked axis velocity zeroed");
    // …while y keeps sliding.
    assert!(body.pos().y > y0 + 3.0, "slid along the wall");
}

#[test]
fn jump_apex_matches_ballistics_and_relands() {
    let scene = ground_scene();
    let mut body = body_on_ground(&scene);
    let start_z = body.pos().z;
    let def = *body.def();

    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    assert!(!body.on_ground(), "airborne after jump");

    let mut apex_rise = 0.0f64;
    let mut relanded = false;
    for _ in 0..240 {
        body.walk(&scene, DT, WalkInput::default());
        apex_rise = apex_rise.max(start_z - body.pos().z);
        if body.on_ground() {
            relanded = true;
            break;
        }
    }
    assert!(relanded, "must land again");
    // v²/2g, with discrete-integration slack.
    let ideal = def.jump_speed * def.jump_speed / (2.0 * def.gravity);
    assert!(
        (apex_rise - ideal).abs() < 0.2,
        "apex {apex_rise} vs ideal {ideal}"
    );
    assert!((body.pos().z - start_z).abs() < 1e-9, "back on the floor");
}

#[test]
fn head_bump_stops_the_jump() {
    let mut scene = ground_scene();
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        // Ceiling slab: cells z ∈ 96..=97, so its underside
        // plane is z = 98 — ~2.1 voxels of clearance over the
        // 1.8 body.
        grid.set_rect(
            IVec3::new(60, 60, 96),
            IVec3::new(160, 160, 97),
            Some(VoxColor(0x80_50_50_90)),
        );
    }
    // Start INSIDE the gap (between the ceiling underside at
    // z = 98 and the floor plane at z = 100) — a spawn above the
    // ceiling slab would settle on top of it instead.
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 99.9));
    for _ in 0..30 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.on_ground(), "settled in the gap");
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    let mut bumped = false;
    for _ in 0..120 {
        body.walk(&scene, DT, WalkInput::default());
        if body.hit_head() {
            bumped = true;
            // Head face flush under the ceiling plane, upward
            // velocity killed.
            let head = body.pos().z - body.def().height;
            assert!((head - (98.0 + SKIN)).abs() < 1e-9, "head at {head}");
            assert!(body.vel().z >= 0.0);
        }
        if body.on_ground() && bumped {
            break;
        }
    }
    assert!(bumped, "must bump the ceiling");
    assert!(body.on_ground(), "falls back to the floor");

    // A rejected `dt` leaves the last frame's head bump in place.
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    for _ in 0..120 {
        if body.hit_head() {
            break;
        }
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.hit_head(), "second bump");
    for dt in [f64::NAN, f64::INFINITY, 0.0, -DT] {
        body.walk(&scene, dt, WalkInput::default());
        assert!(body.hit_head(), "dt = {dt} must do nothing");
    }
}

#[test]
fn fast_fall_does_not_tunnel_thin_floor() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("grid present");
    // One voxel thick floor at z = 100.
    grid.set_rect(
        IVec3::new(60, 60, 100),
        IVec3::new(160, 160, 100),
        Some(VoxColor(0x80_70_70_70)),
    );
    let mut body = CharacterBody::new(CharacterDef {
        // The test drives 200 v/s deliberately — lift the
        // terminal-velocity clamp out of the way.
        max_fall_speed: 400.0,
        ..CharacterDef::default()
    });
    body.teleport(DVec3::new(100.0, 100.0, 60.0));
    body.set_vel(DVec3::new(0.0, 0.0, 200.0)); // 20 voxels per step
    for _ in 0..5 {
        body.walk(&scene, 0.1, WalkInput::default());
    }
    assert!(
        (body.pos().z - (100.0 - SKIN)).abs() < 1e-9,
        "feet at {} — tunneled?",
        body.pos().z
    );
    assert!(body.on_ground());
}

#[test]
fn stuck_body_escapes_freely() {
    let scene = ground_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    // Feet buried mid-slab: the frame must move without probes.
    body.teleport(DVec3::new(100.0, 100.0, 105.0));
    assert!({
        let (bmin, bmax) = body.box_at(body.pos());
        box_overlaps_solid(&scene, bmin, bmax, Solidity::default())
    });
    let z0 = body.pos().z;
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::new(1.0, 0.0, 0.0),
            jump: false,
            sink: false,
        },
    );
    assert!(body.pos().z > z0, "gravity still applies while stuck");
    assert!(body.pos().x > 100.0, "input still applies while stuck");
    assert!(!body.on_ground());
}

/// Floor plus a raised platform (top plane z = 99, one voxel
/// above the z = 100 floor) covering x >= 105.
fn ledge_scene(ledge_top_z: i32) -> Scene {
    let mut scene = ground_scene();
    let id = scene.grids().next().expect("grid").0;
    let grid = scene.grid_mut(id).expect("grid");
    grid.set_rect(
        IVec3::new(105, 60, ledge_top_z),
        IVec3::new(160, 160, 99),
        Some(VoxColor(0x80_80_80_40)),
    );
    scene
}

#[test]
fn step_up_climbs_a_one_voxel_ledge() {
    let scene = ledge_scene(99); // 1 voxel proud of the floor
    let mut body = body_on_ground(&scene);
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    assert!(body.pos().x > 106.0, "walked onto the ledge");
    assert!(
        (body.pos().z - (99.0 - SKIN)).abs() < 1e-9,
        "feet on the ledge plane, got {}",
        body.pos().z
    );
    assert!(body.on_ground());
}

/// A step height of several voxels must still land flush on a
/// shorter ledge: the snap down crosses more than one cell plane,
/// and a single clamped move would leave the body hovering.
#[test]
fn tall_step_up_lands_flush_on_a_low_ledge() {
    let scene = ledge_scene(99);
    let mut body = body_on_ground(&scene);
    body.def_mut().step_up = 2.1;
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
        assert!(
            body.pos().z >= 99.0 - SKIN - 1e-9,
            "lifted above the ledge plane: {}",
            body.pos().z
        );
    }
    assert!(body.pos().x > 106.0, "walked onto the ledge");
    assert!(
        (body.pos().z - (99.0 - SKIN)).abs() < 1e-9,
        "feet on the ledge plane, got {}",
        body.pos().z
    );
    assert!(body.on_ground());
}

#[test]
fn step_up_refuses_a_two_voxel_wall() {
    let scene = ledge_scene(98); // 2 voxels proud — too tall
    let mut body = body_on_ground(&scene);
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    let expected_x = 105.0 - body.def().radius - SKIN;
    assert!(
        (body.pos().x - expected_x).abs() < 1e-9,
        "clamped at {}, expected flush {expected_x}",
        body.pos().x
    );
    assert!((body.pos().z - (100.0 - SKIN)).abs() < 1e-9, "stayed down");
}

#[test]
fn step_up_needs_headroom() {
    let mut scene = ledge_scene(99);
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        // Ceiling low enough that the LIFTED body cannot fit
        // over the ledge (lifted head reaches z ≈ 97.1; cell 97
        // spans [97, 98)).
        grid.set_rect(
            IVec3::new(104, 60, 97),
            IVec3::new(160, 160, 97),
            Some(VoxColor(0x80_40_40_80)),
        );
    }
    let mut body = body_on_ground(&scene);
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    let expected_x = 105.0 - body.def().radius - SKIN;
    assert!(
        (body.pos().x - expected_x).abs() < 1e-9,
        "no headroom ⇒ no step, got x {}",
        body.pos().x
    );
}

#[test]
fn coyote_jump_after_walking_off_an_edge() {
    // Floor ends at x = 160; walk off it, then jump 3 frames
    // late — inside the 0.12 s coyote window.
    let scene = ground_scene();
    let mut body = body_on_ground(&scene);
    body.teleport(DVec3::new(159.0, 100.0, 95.0));
    for _ in 0..120 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.on_ground());
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    while body.on_ground() {
        body.walk(&scene, DT, input);
    }
    body.walk(&scene, DT, input);
    body.walk(&scene, DT, input);
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::new(1.0, 0.0, 0.0),
            jump: true,
            sink: false,
        },
    );
    assert!(
        body.vel().z < -0.5 * body.def().jump_speed,
        "coyote jump fired, vel.z = {}",
        body.vel().z
    );
}

#[test]
fn coyote_does_not_double_jump() {
    let scene = ground_scene();
    let mut body = body_on_ground(&scene);
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    let rising = body.vel().z;
    assert!(rising < 0.0);
    // A second press right after must not re-fire off the coyote
    // window (nor may the buffer hold it until landing — wait
    // out the buffer first).
    for _ in 0..30 {
        body.walk(&scene, DT, WalkInput::default());
    }
    let before = body.vel().z;
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    assert!(
        body.vel().z > before,
        "still decelerating upward/falling — no mid-air re-jump"
    );
}

#[test]
fn buffered_jump_fires_on_landing() {
    let scene = ground_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 99.9));
    // Press jump while still falling, just before touchdown
    // (~0.1 voxels up ⇒ touchdown ≈ 0.08 s < the 0.12 s buffer;
    // from 0.5 voxels the fall takes ~0.2 s and the buffer
    // rightly expires).
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::ZERO,
            jump: true,
            sink: false,
        },
    );
    assert!(!body.on_ground(), "still airborne at press");
    let mut jumped = false;
    for _ in 0..30 {
        body.walk(&scene, DT, WalkInput::default());
        if body.vel().z <= -0.9 * body.def().jump_speed {
            jumped = true;
            break;
        }
    }
    assert!(jumped, "buffered jump fired on landing");
}

#[test]
fn fly_mode_hovers_and_slides() {
    let mut scene = ground_scene();
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        grid.set_rect(
            IVec3::new(105, 60, 80),
            IVec3::new(106, 160, 110),
            Some(VoxColor(0x80_90_50_50)),
        );
    }
    let mut body = CharacterBody::new(CharacterDef::default());
    body.set_mode(MoveMode::Fly);
    body.teleport(DVec3::new(100.0, 100.0, 95.0));
    // Hovers: no gravity.
    for _ in 0..60 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert_eq!(body.pos().z, 95.0, "no gravity in fly mode");
    // Slides against the wall like the demo fly cameras.
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, -0.2),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    let expected_x = 105.0 - body.def().radius - SKIN;
    assert!(
        (body.pos().x - expected_x).abs() < 1e-9,
        "fly clamps at the wall, got {}",
        body.pos().x
    );
    assert!(body.pos().z < 95.0, "the -z wish component climbed");
}

#[test]
fn zero_accel_never_changes_velocity() {
    // A target closer than 1e-4 must not be snapped to.
    let scene = ground_scene();
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for mode in [MoveMode::Walk, MoveMode::Fly] {
        let mut body = body_on_ground(&scene);
        body.def.walk_speed = 5e-5;
        body.def.fly_speed = 5e-5;
        body.def.accel_ground = 0.0;
        body.def.fly_accel = 0.0;
        body.set_mode(mode);
        body.walk(&scene, DT, input);
        assert_eq!(body.vel().x, 0.0, "{mode:?}");
    }
}

#[test]
fn fly_stops_instantly_when_wish_drops() {
    // The cave-demo regression: walk() with a zero wish must
    // stop the body (default fly_accel is instant); a host that
    // skips walk() on idle keeps stale velocity instead.
    let scene = ground_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.set_mode(MoveMode::Fly);
    body.teleport(DVec3::new(100.0, 100.0, 95.0));
    body.walk(
        &scene,
        DT,
        WalkInput {
            wish: DVec3::new(1.0, 0.0, 0.0),
            jump: false,
            sink: false,
        },
    );
    assert!(
        (body.vel().x - body.def().fly_speed).abs() < 1e-9,
        "instant spin-up to fly_speed"
    );
    let x_after_release = {
        body.walk(&scene, DT, WalkInput::default());
        body.pos().x
    };
    assert_eq!(body.vel(), DVec3::ZERO, "instant stop on zero wish");
    body.walk(&scene, DT, WalkInput::default());
    assert_eq!(body.pos().x, x_after_release, "no drift while idle");
}

#[test]
fn noclip_passes_through_the_wall() {
    let mut scene = ground_scene();
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        grid.set_rect(
            IVec3::new(105, 60, 80),
            IVec3::new(106, 160, 110),
            Some(VoxColor(0x80_90_50_50)),
        );
    }
    let mut body = CharacterBody::new(CharacterDef::default());
    body.set_mode(MoveMode::Noclip);
    body.teleport(DVec3::new(100.0, 100.0, 95.0));
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0),
        jump: false,
        sink: false,
    };
    for _ in 0..240 {
        body.walk(&scene, DT, input);
    }
    assert!(
        body.pos().x > 110.0,
        "ghosted through, x = {}",
        body.pos().x
    );
    assert!(!body.on_ground());
}

/// CC.5 perf probe (not a gate — run by hand):
/// `cargo test -p roxlap-scene --release --lib -- --ignored
/// character::tests::stress_probe --nocapture`. Measures walk()
/// per frame for one wall-hugging walker (worst-ish case: probes
/// + flush clamps every substep) and for a 100-NPC crowd.
#[test]
#[ignore = "perf probe, run by hand with --ignored --nocapture"]
fn stress_probe() {
    let mut scene = ground_scene();
    {
        let id = scene.grids().next().expect("grid").0;
        let grid = scene.grid_mut(id).expect("grid");
        grid.set_rect(
            IVec3::new(105, 60, 80),
            IVec3::new(106, 160, 110),
            Some(VoxColor(0x80_90_50_50)),
        );
    }
    let input = WalkInput {
        wish: DVec3::new(1.0, 0.0, 0.0), // straight INTO the wall
        jump: false,
        sink: false,
    };

    let mut body = body_on_ground(&scene);
    let t0 = std::time::Instant::now();
    const FRAMES: u32 = 60_000;
    for _ in 0..FRAMES {
        body.walk(&scene, DT, input);
    }
    let per_frame = t0.elapsed() / FRAMES;
    println!("single wall-hugging walker: {per_frame:?}/frame");

    let mut crowd: Vec<CharacterBody> = (0..100)
        .map(|i| {
            let mut b = CharacterBody::new(CharacterDef::default());
            #[allow(clippy::cast_lossless)]
            b.teleport(DVec3::new(
                70.0 + f64::from(i % 10) * 3.0,
                70.0 + f64::from(i / 10) * 3.0,
                95.0,
            ));
            b
        })
        .collect();
    for _ in 0..120 {
        for b in &mut crowd {
            b.walk(&scene, DT, WalkInput::default());
        }
    }
    let t0 = std::time::Instant::now();
    const CROWD_FRAMES: u32 = 600;
    for _ in 0..CROWD_FRAMES {
        for b in &mut crowd {
            b.walk(&scene, DT, input);
        }
    }
    let per_crowd_frame = t0.elapsed() / CROWD_FRAMES;
    println!("100-NPC crowd: {per_crowd_frame:?}/frame (all 100 walking)");
}

#[test]
fn fall_speed_caps_at_terminal_velocity() {
    // No floor: a long fall must clamp at max_fall_speed (this
    // also bounds substep count — an unbounded fall gets
    // linearly more expensive per frame).
    let scene = Scene::new();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(0.0, 0.0, 0.0));
    for _ in 0..600 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert_eq!(body.vel().z, body.def().max_fall_speed);
}

#[test]
fn deterministic_trajectory() {
    let scene = ground_scene();
    let run = || {
        let mut body = CharacterBody::new(CharacterDef::default());
        body.teleport(DVec3::new(100.0, 100.0, 95.0));
        let mut trace = Vec::new();
        for i in 0..180 {
            body.walk(
                &scene,
                DT,
                WalkInput {
                    wish: DVec3::new(1.0, 0.3, 0.0),
                    jump: i == 90,
                    sink: false,
                },
            );
            trace.push(body.pos());
        }
        trace
    };
    assert_eq!(run(), run(), "same input ⇒ bit-identical trajectory");
}

// ---- WT.1: swimming --------------------------------------------

/// A deep pool: solid basin floor at z = 120, water surface plane
/// at z = 100 (20 voxels of water above the floor). Physics water
/// only — no visual voxels needed.
/// A non-finite wish or `dt` must not get into the body's state.
#[test]
fn non_finite_input_does_not_stick() {
    let scene = ground_scene();
    for mode in [MoveMode::Walk, MoveMode::Fly, MoveMode::Noclip] {
        for (wish, dt) in [
            (DVec3::new(f64::NAN, 0.0, 0.0), DT),
            (DVec3::new(0.0, f64::INFINITY, 0.0), DT),
            (DVec3::X, f64::NAN),
            (DVec3::X, f64::INFINITY),
        ] {
            let mut body = body_on_ground(&scene);
            body.set_mode(mode);
            let input = WalkInput {
                wish,
                ..WalkInput::default()
            };
            body.walk(&scene, dt, input);
            body.walk(&scene, DT, WalkInput::default());
            assert!(
                body.pos().is_finite() && body.vel().is_finite(),
                "{mode:?} wish={wish} dt={dt}: pos={} vel={}",
                body.pos(),
                body.vel()
            );
        }
    }
}

fn pool_scene() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("grid present");
    grid.set_rect(
        IVec3::new(60, 60, 120),
        IVec3::new(160, 160, 130),
        Some(VoxColor(0x80_50_90_50)),
    );
    grid.add_water_volume(IVec3::new(60, 60, 100), IVec3::new(160, 160, 119));
    scene
}

/// The no-stroke bobbing equilibrium: gravity == buoyancy · frac.
fn equilibrium_frac(def: &CharacterDef) -> f64 {
    def.gravity / def.buoyancy
}

#[test]
fn floats_to_equilibrium_and_never_flickers() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    // Drop in deep: feet at z = 115 (fully submerged).
    body.teleport(DVec3::new(100.0, 100.0, 115.0));
    let mut engaged_at = None;
    for i in 0..600 {
        body.walk(&scene, DT, WalkInput::default());
        if body.is_swimming() && engaged_at.is_none() {
            engaged_at = Some(i);
        }
        // Hysteresis gate: once the swim state engages it must
        // hold through the whole rise + surface bob.
        if engaged_at.is_some() {
            assert!(body.is_swimming(), "swim state flickered at frame {i}");
        }
    }
    assert!(engaged_at.is_some(), "fully submerged body must swim");
    // Settled: negligible vertical motion at the predicted bob.
    assert!(body.vel().z.abs() < 0.05, "still bobbing: {}", body.vel().z);
    let frac = body.submerged_fraction(&scene);
    let eq = equilibrium_frac(body.def());
    assert!(
        (frac - eq).abs() < 0.03,
        "equilibrium fraction {frac} != {eq}"
    );
    // Head above the surface at the default tuning (z-down:
    // smaller z is higher).
    let head_z = body.pos().z - body.def().height;
    assert!(head_z < 100.0, "head under water at rest: {head_z}");
    assert!(!body.on_ground(), "floating, not standing");
}

#[test]
fn sink_dives_and_jump_strokes_up() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 102.0));
    // Settle at the surface first.
    for _ in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
    }
    let surface_z = body.pos().z;

    // Hold sink: the body dives (+z grows).
    let dive = WalkInput {
        sink: true,
        ..WalkInput::default()
    };
    for _ in 0..120 {
        body.walk(&scene, DT, dive);
    }
    assert!(
        body.pos().z > surface_z + 1.0,
        "dive made no depth: {} vs {surface_z}",
        body.pos().z
    );
    assert!(body.is_swimming());

    // Hold jump: the body strokes back up (−z).
    let rise = WalkInput {
        jump: true,
        ..WalkInput::default()
    };
    let deep_z = body.pos().z;
    for _ in 0..60 {
        body.walk(&scene, DT, rise);
    }
    assert!(
        body.pos().z < deep_z - 1.0,
        "stroke up made no height: {} vs {deep_z}",
        body.pos().z
    );
}

#[test]
fn breach_jump_fires_with_head_above_water() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 102.0));
    for _ in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
    }
    // At equilibrium the head is above the surface — a jump is a
    // BREACH (full jump impulse), not a stroke.
    assert!(body.is_swimming());
    let head_z = body.pos().z - body.def().height;
    assert!(head_z < 100.0, "test setup: head must be above water");
    body.walk(
        &scene,
        DT,
        WalkInput {
            jump: true,
            ..WalkInput::default()
        },
    );
    assert!(
        body.vel().z < -0.8 * body.def().jump_speed,
        "breach impulse missing: vel.z = {}",
        body.vel().z
    );
}

#[test]
fn wading_below_enter_fraction_stays_walking() {
    // The minimal authored water — ONE voxel over the walkable
    // floor (surface z = 99 above the z = 100 plane) — must stay
    // wadable for the DEFAULT body: 1.0 deep on a 1.8 body is a
    // fraction of ≈ 0.56, under the 0.6 enter threshold (the
    // threshold default was picked for exactly this: a
    // decorative puddle must not swap walking for swimming).
    let mut scene = ground_scene();
    let id = scene.grids().next().expect("grid").0;
    scene
        .grid_mut(id)
        .expect("grid")
        .add_water_volume(IVec3::new(60, 60, 99), IVec3::new(160, 160, 99));
    let mut body = body_on_ground(&scene);
    let frac = body.submerged_fraction(&scene);
    assert!(
        frac > 0.5 && frac < body.def().swim_enter_frac,
        "test setup: wading fraction {frac}"
    );
    for _ in 0..120 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(!body.is_swimming(), "wading must not engage the swim state");
    assert!(body.on_ground(), "wading body stands on the floor");
}

#[test]
fn breach_is_one_shot_until_jump_releases() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 102.0));
    for _ in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
    }
    let held = WalkInput {
        jump: true,
        ..WalkInput::default()
    };
    // First held frame: the breach impulse, exactly.
    body.walk(&scene, DT, held);
    assert_eq!(body.vel().z, -body.def().jump_speed, "breach fired");
    // Still held: NO re-impulse — the very next frame the
    // velocity must have integrated away from the exact impulse
    // value (the old bug pinned it to -jump_speed every frame).
    body.walk(&scene, DT, held);
    assert!(
        (body.vel().z - -body.def().jump_speed).abs() > 1e-9,
        "held jump re-impulsed: vel.z = {}",
        body.vel().z
    );
    // Release: fall back into the pool and settle at the bob
    // again (the breach launched the body clear of the water) —
    // then a fresh press re-arms the latch and breaches again.
    for _ in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.is_swimming(), "back at the surface bob");
    body.walk(&scene, DT, held);
    assert_eq!(body.vel().z, -body.def().jump_speed, "re-armed breach");
}

#[test]
fn underwater_sink_respects_the_terminal_fall_cap() {
    // A legal tuning with no buoyancy and near-zero drag must not
    // sink faster than the dry terminal cap (gravity/drag alone
    // would reach 240 u/s here — 4× the cap — and could launch
    // the body out of the volume's bottom face).
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("grid present");
    // A very deep column of water, no floor for a while.
    grid.add_water_volume(IVec3::new(60, 60, 100), IVec3::new(160, 160, 900));
    let def = CharacterDef {
        buoyancy: 0.0,
        water_drag: 0.1,
        ..CharacterDef::default()
    };
    let mut body = CharacterBody::new(def);
    body.teleport(DVec3::new(100.0, 100.0, 110.0));
    for _ in 0..600 {
        body.walk(&scene, DT, WalkInput::default());
        assert!(
            body.vel().z <= body.def().max_fall_speed + 1e-9,
            "sink speed {} exceeded the terminal cap",
            body.vel().z
        );
    }
    assert!(body.is_swimming(), "zero buoyancy: still under water");
}

#[test]
fn cork_tuning_does_not_limit_cycle_at_the_waterline() {
    // buoyancy 80 / gravity 24 → equilibrium fraction 0.3, BELOW
    // swim_exit_frac (0.35). Without the runtime clamp on the
    // release threshold this strobes swim → walk forever.
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef {
        buoyancy: 80.0,
        ..CharacterDef::default()
    });
    body.teleport(DVec3::new(100.0, 100.0, 115.0));
    // The strong buoyancy legitimately POPS the cork clear of the
    // water first (airborne = not swimming — physical, not a
    // flicker); let the splash oscillation decay…
    for _ in 0..600 {
        body.walk(&scene, DT, WalkInput::default());
    }
    // …then the settled bob must hold ONE state steadily
    // (whichever the last threshold crossing left — the clamped
    // band contains the equilibrium, so either flag is honest).
    // Without continuous passive water forces this strobes every
    // few frames: the walk path's dry gravity vs the swim path's
    // buoyancy made a relay oscillator across the band.
    let settled = body.is_swimming();
    for i in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
        assert_eq!(
            body.is_swimming(),
            settled,
            "settled cork flickered at frame {i}"
        );
    }
    // Floating high: equilibrium ≈ 0.3 of the body under water.
    let frac = body.submerged_fraction(&scene);
    assert!((frac - 0.3).abs() < 0.05, "cork equilibrium {frac}");
}

#[test]
fn fraction_survives_a_volume_that_stops_short_of_the_floor() {
    // An authored volume whose bottom face ends ABOVE the basin
    // floor: a diving body's feet exit through the bottom while
    // the head is still deep in water. The fraction must read
    // fully-submerged there, not snap to dry (the discontinuity
    // would strobe the swim state).
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("grid present");
    grid.set_rect(
        IVec3::new(60, 60, 120),
        IVec3::new(160, 160, 130),
        Some(VoxColor(0x80_50_90_50)),
    );
    // Water stops at z = 110 — ten voxels short of the floor.
    grid.add_water_volume(IVec3::new(60, 60, 100), IVec3::new(160, 160, 109));
    let mut body = CharacterBody::new(CharacterDef::default());
    // Feet below the volume's bottom face, head well inside it.
    body.teleport(DVec3::new(100.0, 100.0, 111.0));
    assert_eq!(
        body.submerged_fraction(&scene),
        1.0,
        "feet under the volume's bottom + head in water = fully submerged"
    );
    // Diving straight through: the guard covers the straddle band
    // (feet out, head in), so the ONLY release happens when the
    // whole body has passed below the volume — one clean
    // swim→walk transition, no strobing across the bottom face.
    let mut transitions = 0;
    let mut was_swimming = false;
    for _ in 0..300 {
        body.walk(
            &scene,
            DT,
            WalkInput {
                sink: true,
                ..WalkInput::default()
            },
        );
        if was_swimming && !body.is_swimming() {
            transitions += 1;
        }
        was_swimming = body.is_swimming();
    }
    assert!(transitions <= 1, "strobed across the face: {transitions}");
    assert!(!body.is_swimming(), "fully below the volume = not in water");
    assert!(body.on_ground(), "landed on the basin floor");
}

#[test]
fn eye_in_water_flips_at_the_camera_not_the_feet() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 102.0));
    for _ in 0..300 {
        body.walk(&scene, DT, WalkInput::default());
    }
    // Bobbing at the surface: swimming, but the camera is dry —
    // the tint/lowpass hook must be off.
    assert!(body.is_swimming());
    assert!(!body.eye_in_water(&scene), "surface bob: dry camera");
    // Dive: the eye goes under.
    for _ in 0..120 {
        body.walk(
            &scene,
            DT,
            WalkInput {
                sink: true,
                ..WalkInput::default()
            },
        );
    }
    assert!(body.eye_in_water(&scene), "diving: submerged camera");
}

#[test]
fn dry_walk_is_unaffected_by_far_away_water() {
    // Byte-identity gate: the same input sequence over the same
    // floor must produce the SAME trajectory whether or not the
    // scene has water somewhere else.
    let run = |with_water: bool| {
        let mut scene = ground_scene();
        if with_water {
            let id = scene.grids().next().expect("grid").0;
            scene
                .grid_mut(id)
                .expect("grid")
                .add_water_volume(IVec3::new(150, 150, 90), IVec3::new(160, 160, 99));
        }
        let mut body = CharacterBody::new(CharacterDef::default());
        body.teleport(DVec3::new(100.0, 100.0, 95.0));
        let mut trace = Vec::new();
        for i in 0..240 {
            body.walk(
                &scene,
                DT,
                WalkInput {
                    wish: DVec3::new(-1.0, 0.4, 0.0),
                    jump: i == 60,
                    sink: false,
                },
            );
            trace.push(body.pos());
        }
        trace
    };
    assert_eq!(run(false), run(true), "dry path must be unperturbed");
}

#[test]
fn swims_identically_on_a_scaled_grid() {
    // SC discipline: the same pool authored on a vws = 0.5 grid
    // (double the voxel counts, half the size each) floats the
    // body to the same WORLD equilibrium.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 0.5));
    let grid = scene.grid_mut(id).expect("grid present");
    grid.set_rect(
        IVec3::new(120, 120, 240),
        IVec3::new(320, 320, 260),
        Some(VoxColor(0x80_50_90_50)),
    );
    grid.add_water_volume(IVec3::new(120, 120, 200), IVec3::new(320, 320, 239));
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 115.0));
    for _ in 0..600 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.is_swimming());
    let frac = body.submerged_fraction(&scene);
    let eq = equilibrium_frac(body.def());
    assert!(
        (frac - eq).abs() < 0.03,
        "scaled-grid equilibrium {frac} != {eq}"
    );
    // World surface plane: local z 200 × 0.5 = world z 100 — the
    // same waterline as the identity pool.
    let expect_feet = 100.0 + eq * body.def().height;
    assert!(
        (body.pos().z - expect_feet).abs() < 0.1,
        "feet at {} != {expect_feet}",
        body.pos().z
    );
}

#[test]
fn fly_mode_ignores_water_and_clears_swim_state() {
    let scene = pool_scene();
    let mut body = CharacterBody::new(CharacterDef::default());
    body.teleport(DVec3::new(100.0, 100.0, 110.0));
    for _ in 0..120 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert!(body.is_swimming(), "walk mode swims in the pool");
    body.set_mode(MoveMode::Fly);
    body.walk(&scene, DT, WalkInput::default());
    assert!(!body.is_swimming(), "fly cleared the swim state");
    // Hovering: no gravity, no buoyancy — velocity stays zero.
    for _ in 0..60 {
        body.walk(&scene, DT, WalkInput::default());
    }
    assert_eq!(body.vel(), DVec3::ZERO, "fly ignores water forces");
}
