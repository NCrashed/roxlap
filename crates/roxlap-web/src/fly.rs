//! The camera and the input that moves it. Knows nothing of the browser,
//! so its tests run anywhere.

use glam::{DVec2, DVec3};
use roxlap_core::Camera;

/// Voxels per second.
const SPEED: f64 = 120.0;
/// Radians per pixel of mouse or finger movement.
const LOOK_SPEED: f64 = 0.0025;
/// The camera must not tip over.
const MAX_PITCH: f64 = std::f64::consts::FRAC_PI_2 - 0.05;
/// Finger movement, in canvas pixels, that tilts the virtual joystick
/// fully.
const STICK_RADIUS: f64 = 60.0;
/// Longest time one frame may cover, in seconds. A page in the background
/// gets no frames, and must not make up for all of them at once.
const MAX_FRAME_TIME: f64 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Key {
    Forward,
    Back,
    Left,
    Right,
    Up,
    Down,
}

impl Key {
    /// The key for a `KeyboardEvent.code`, which names a place on the
    /// keyboard and so is the same in every layout.
    fn from_code(code: &str) -> Option<Self> {
        Some(match code {
            "KeyW" | "ArrowUp" => Self::Forward,
            "KeyS" | "ArrowDown" => Self::Back,
            "KeyA" | "ArrowLeft" => Self::Left,
            "KeyD" | "ArrowRight" => Self::Right,
            "Space" => Self::Up,
            "ShiftLeft" | "ShiftRight" => Self::Down,
            _ => return None,
        })
    }
}

/// A finger on the canvas. It keeps its job wherever it moves.
struct Finger {
    id: i32,
    /// Moves the camera like a joystick instead of turning it.
    steers: bool,
    start: DVec2,
    last: DVec2,
}

pub struct FlyCamera {
    pub at: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    /// The codes of the held keys. Two of them can do the same.
    held: Vec<String>,
    fingers: Vec<Finger>,
}

impl FlyCamera {
    pub fn new(at: DVec3, yaw: f64, pitch: f64) -> Self {
        Self {
            at,
            yaw,
            pitch,
            held: Vec::new(),
            fingers: Vec::new(),
        }
    }

    pub fn camera(&self) -> Camera {
        Camera::from_yaw_pitch(self.at.to_array(), self.yaw, self.pitch)
    }

    /// Press or release the key with this `KeyboardEvent.code`. Returns
    /// whether it moves the camera.
    pub fn set_key(&mut self, code: &str, down: bool) -> bool {
        if Key::from_code(code).is_none() {
            return false;
        }
        self.held.retain(|held| held != code);
        if down {
            self.held.push(code.to_string());
        }
        true
    }

    /// Let go of every key and finger.
    pub fn release_all(&mut self) {
        self.held.clear();
        self.fingers.clear();
    }

    /// Turn by a mouse movement in pixels.
    pub fn look(&mut self, moved: DVec2) {
        let turn = moved * LOOK_SPEED;
        self.yaw += turn.x;
        self.pitch = (self.pitch + turn.y).clamp(-MAX_PITCH, MAX_PITCH);
    }

    pub fn touch_start(&mut self, id: i32, at: DVec2, steers: bool) {
        self.fingers.push(Finger {
            id,
            steers,
            start: at,
            last: at,
        });
    }

    pub fn touch_move(&mut self, id: i32, at: DVec2) {
        let Some(finger) = self.fingers.iter_mut().find(|finger| finger.id == id) else {
            return;
        };
        let moved = at - std::mem::replace(&mut finger.last, at);
        if !finger.steers {
            self.look(moved);
        }
    }

    pub fn touch_end(&mut self, id: i32) {
        self.fingers.retain(|finger| finger.id != id);
    }

    /// The tilt of the virtual joystick: right and towards the player.
    fn stick(&self) -> DVec2 {
        self.fingers
            .iter()
            .find(|finger| finger.steers)
            .map_or(DVec2::ZERO, |finger| {
                let tilt = (finger.last - finger.start) / STICK_RADIUS;
                tilt.clamp(DVec2::NEG_ONE, DVec2::ONE)
            })
    }

    /// Fly for `seconds`. Looking up or down doesn't change the height.
    pub fn update(&mut self, seconds: f64) {
        let held = |key| {
            let any = self.held.iter().any(|c| Key::from_code(c) == Some(key));
            f64::from(any)
        };
        let stick = self.stick();
        let forward = DVec2::from_angle(self.yaw);
        let level = forward * (held(Key::Forward) - held(Key::Back) - stick.y)
            + forward.perp() * (held(Key::Right) - held(Key::Left) + stick.x);
        // A half tilted stick flies at half speed. z points down.
        let step = level
            .clamp_length_max(1.0)
            .extend(held(Key::Down) - held(Key::Up));
        self.at += step * SPEED * seconds.clamp(0.0, MAX_FRAME_TIME);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> FlyCamera {
        // Looks along +y.
        FlyCamera::new(DVec3::ZERO, std::f64::consts::FRAC_PI_2, 0.5)
    }

    #[track_caller]
    fn assert_at(camera: &FlyCamera, x: f64, y: f64, z: f64) {
        let expected = DVec3::new(x, y, z);
        assert!(camera.at.distance(expected) < 1e-9, "{}", camera.at);
    }

    #[test]
    fn keys_fly_level_and_at_one_speed() {
        for (code, [x, y, z]) in [
            ("KeyW", [0.0, 6.0, 0.0]),
            ("ArrowDown", [0.0, -6.0, 0.0]),
            ("KeyD", [-6.0, 0.0, 0.0]),
            ("ArrowLeft", [6.0, 0.0, 0.0]),
            ("Space", [0.0, 0.0, -6.0]),
            ("ShiftRight", [0.0, 0.0, 6.0]),
        ] {
            let mut camera = camera();
            camera.set_key(code, true);
            camera.update(0.05);
            assert_at(&camera, x, y, z);
        }
        assert!(!camera().set_key("KeyB", true));

        let mut diagonal = camera();
        diagonal.set_key("KeyW", true);
        diagonal.set_key("KeyD", true);
        diagonal.update(0.05);
        assert!((diagonal.at.length() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn a_repeated_key_is_released_once() {
        let mut camera = camera();
        camera.set_key("KeyW", true);
        camera.set_key("KeyW", true);
        camera.set_key("KeyW", false);
        camera.update(0.05);
        assert_at(&camera, 0.0, 0.0, 0.0);
    }

    #[test]
    fn releasing_one_of_two_keys_keeps_moving() {
        for (keys, z) in [
            (["KeyW", "ArrowUp"], 0.0),
            (["ShiftLeft", "ShiftRight"], 6.0),
        ] {
            let mut camera = camera();
            for key in keys {
                camera.set_key(key, true);
            }
            camera.set_key(keys[1], false);
            camera.update(0.05);
            assert_at(&camera, 0.0, 6.0 - z, z);
            camera.set_key(keys[0], false);
            camera.update(0.05);
            assert_at(&camera, 0.0, 6.0 - z, z);
        }
    }

    #[test]
    fn a_page_from_the_background_does_not_jump() {
        let mut camera = camera();
        camera.set_key("KeyW", true);
        camera.update(60.0);
        assert_at(&camera, 0.0, 12.0, 0.0);
        camera.update(-1.0);
        assert_at(&camera, 0.0, 12.0, 0.0);
    }

    #[test]
    fn looking_stops_short_of_straight_down() {
        let mut camera = camera();
        camera.look(DVec2::new(100.0, 10_000.0));
        assert!((camera.yaw - std::f64::consts::FRAC_PI_2 - 0.25).abs() < 1e-9);
        assert!((camera.pitch - MAX_PITCH).abs() < 1e-9);
        let view = camera.camera();
        assert!(view.forward[2] > 0.99 && view.down[2] > 0.0, "{view:?}");
    }

    #[test]
    fn one_finger_steers_and_another_looks() {
        let mut camera = camera();
        camera.touch_start(1, DVec2::new(100.0, 300.0), true);
        camera.touch_start(2, DVec2::new(500.0, 300.0), false);
        // Half way up, and into the other half of the canvas.
        camera.touch_move(1, DVec2::new(100.0, 270.0));
        camera.touch_move(2, DVec2::new(100.0, 280.0));
        assert!((camera.yaw - std::f64::consts::FRAC_PI_2 + 1.0).abs() < 1e-9);
        assert!((camera.pitch - 0.45).abs() < 1e-9);
        camera.update(0.1);
        assert!((camera.at.length() - 6.0).abs() < 1e-9, "{}", camera.at);
    }

    #[test]
    fn the_finger_left_on_the_canvas_takes_over_the_stick() {
        let mut camera = camera();
        camera.touch_start(1, DVec2::ZERO, true);
        camera.touch_start(2, DVec2::ZERO, true);
        camera.touch_move(1, DVec2::new(0.0, -200.0));
        camera.update(0.05);
        assert_at(&camera, 0.0, 6.0, 0.0);
        // The second finger hasn't moved, so the camera stops.
        camera.touch_end(1);
        camera.update(0.05);
        assert_at(&camera, 0.0, 6.0, 0.0);
        camera.touch_move(2, DVec2::new(0.0, 60.0));
        camera.update(0.05);
        assert_at(&camera, 0.0, 0.0, 0.0);
        // To the right, which is -x.
        camera.touch_move(2, DVec2::new(60.0, 0.0));
        camera.update(0.05);
        assert_at(&camera, -6.0, 0.0, 0.0);
        camera.set_key("Space", true);
        camera.release_all();
        camera.update(0.05);
        assert_at(&camera, -6.0, 0.0, 0.0);
    }
}
