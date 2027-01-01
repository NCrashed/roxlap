use crate::scene_api::{CameraRig, InputState};
use glam::DVec3;
use roxlap_scene::{
    CharacterBody, CharacterDef, GridId, Scene, WalkInput, box_overlaps_solid,
    grid_box_overlaps_solid,
};

pub fn body(cam: &CameraRig) -> CharacterBody {
    let def = CharacterDef {
        radius: 3.,
        height: 25.,
        eye_height: 22.,
        gravity: 216.,
        jump_speed: 70.,
        max_fall_speed: 168.,
        walk_speed: 49.,
        step_up: 5.1,
        accel_ground: 352.,
        accel_air: 80.,
        ..Default::default()
    };
    let mut b = CharacterBody::new(def);
    b.teleport(DVec3::from(cam.pos) + DVec3::Z * def.eye_height);
    b
}

fn lift(body: &mut CharacterBody, scene: &Scene, sand: GridId) {
    let d = body.def();
    let lo = body.pos() - DVec3::new(d.radius, d.radius, d.height);
    let hi = body.pos() + DVec3::new(d.radius, d.radius, 0.);
    if !grid_box_overlaps_solid(scene.grid(sand).unwrap(), lo, hi, d.solidity) {
        return;
    }
    // Rise with a growing drift, but never move through a ceiling.
    for h in 1..=16 {
        let shift = DVec3::Z * f64::from(h);
        if !box_overlaps_solid(scene, lo - shift, hi - shift, d.solidity) {
            body.set_pos(body.pos() - shift);
            return;
        }
    }
}
pub fn advance(
    body: &mut CharacterBody,
    scene: &Scene,
    sand: GridId,
    cam: &mut CameraRig,
    input: InputState,
    dt: f64,
) {
    lift(body, scene, sand);
    let mut wish = DVec3::from(cam.wish_dir(input));
    wish.z = 0.;
    body.walk(
        scene,
        dt.min(0.1),
        WalkInput {
            wish: wish.normalize_or_zero(),
            jump: input.up,
            sink: false,
        },
    );
    cam.pos = body.eye_pos().into();
}
