//! The player: held keys, the camera and the moving body.

use glam::{DVec2, DVec3};
use roxlap_core::Camera;
use roxlap_scene::{CharacterBody, CharacterDef, MoveMode, Scene, Solidity, VoxColor, WalkInput};

use crate::world::{DEPTH, SIDE, SPAWN, is_water};

/// Flying speed in voxels per second.
const FLY_SPEED: f64 = 32.0;
/// How much faster [`Key::Fast`] flies.
const FAST_FACTOR: f64 = 4.0;
/// Radians per pixel of mouse movement.
const LOOK_SPEED: f64 = 0.0025;
/// Just short of straight up and down.
const MAX_PITCH: f64 = 88.0 * std::f64::consts::PI / 180.0;

/// Half the width of the body. It fits through a crater.
const RADIUS: f64 = 0.3;
/// Height of the body and of its eye above the feet while flying: a small
/// cube around the camera.
const FLY_SIZE: (f64, f64) = (2.0 * RADIUS, RADIUS);
/// The same while walking: a standing person.
const WALK_SIZE: (f64, f64) = (1.8, 1.62);

/// A movement control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// Move where the camera looks.
    Forward,
    /// Move away from where the camera looks.
    Back,
    /// Move left.
    Left,
    /// Move right.
    Right,
    /// Fly up, jump, or swim up.
    Up,
    /// Fly down or dive.
    Down,
    /// Fly faster.
    Fast,
}

/// The player's camera, body and held controls.
#[derive(Debug)]
pub struct Player {
    body: CharacterBody,
    yaw: f64,
    pitch: f64,
    /// The held buttons of each [`Key`], one bit per button.
    keys: [u8; 7],
    stick: DVec2,
    /// Whether [`Key::Up`] was held in the last frame.
    up_was_held: bool,
}

impl Player {
    pub(crate) fn new() -> Self {
        let (height, eye_height) = FLY_SIZE;
        let mut body = CharacterBody::new(CharacterDef {
            radius: RADIUS,
            height,
            eye_height,
            fly_speed: FLY_SPEED,
            solidity: Solidity {
                bedrock_blocks: true,
                passable: Some(is_water as fn(VoxColor) -> bool),
            },
            ..CharacterDef::default()
        });
        body.set_mode(MoveMode::Fly);
        let mut player = Self {
            body,
            yaw: 0.0,
            pitch: 0.0,
            keys: [0; 7],
            stick: DVec2::ZERO,
            up_was_held: false,
        };
        player.respawn();
        player
    }

    /// Put the camera back in the spawn bubble, looking the same way.
    pub(crate) fn respawn(&mut self) {
        let feet = SPAWN.as_dvec3() + DVec3::Z * self.body.def().eye_height;
        self.body.teleport(feet);
    }

    /// The body that moves through the cave.
    #[must_use]
    pub fn body(&self) -> &CharacterBody {
        &self.body
    }

    /// The camera at the body's eye.
    #[must_use]
    pub fn camera(&self) -> Camera {
        Camera::from_yaw_pitch(self.body.eye_pos().into(), self.yaw, self.pitch)
    }

    /// Press or release a control.
    pub fn set_key(&mut self, key: Key, held: bool) {
        self.set_button(key, 0, held);
    }

    /// Press or release one of up to 8 buttons for the same control. It is
    /// held until all of them are released.
    pub fn set_button(&mut self, key: Key, button: u8, held: bool) {
        let (buttons, bit) = (&mut self.keys[key as usize], 1 << button);
        if held {
            *buttons |= bit;
        } else {
            *buttons &= !bit;
        }
    }

    /// Tilt of a virtual joystick: x to the right, y forward, each from -1
    /// to 1. Half a tilt flies at half speed.
    pub fn set_stick(&mut self, tilt: DVec2) {
        self.stick = tilt;
    }

    /// Let go of everything, for example when the window loses the keyboard.
    pub fn release_all(&mut self) {
        self.keys = [0; 7];
        self.stick = DVec2::ZERO;
    }

    /// Turn the camera by a mouse movement in pixels.
    pub fn look(&mut self, dx: f64, dy: f64) {
        self.yaw += dx * LOOK_SPEED;
        self.pitch = (self.pitch + dy * LOOK_SPEED).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Switch between flying and walking, and return the new mode. Only a
    /// walking player swims.
    pub fn toggle_walk(&mut self) -> MoveMode {
        let (mode, (height, eye_height)) = match self.body.mode() {
            MoveMode::Fly => (MoveMode::Walk, WALK_SIZE),
            _ => (MoveMode::Fly, FLY_SIZE),
        };
        self.body.set_mode(mode);
        let def = self.body.def_mut();
        def.height = height;
        def.eye_height = eye_height;
        mode
    }

    fn held(&self, key: Key) -> bool {
        self.keys[key as usize] != 0
    }

    /// -1, 0 or 1 from a pair of opposite controls.
    fn axis(&self, minus: Key, plus: Key) -> f64 {
        f64::from(i8::from(self.held(plus)) - i8::from(self.held(minus)))
    }

    /// Move for `dt` seconds.
    pub(crate) fn update(&mut self, scene: &Scene, dt: f64) {
        let flying = self.body.mode() != MoveMode::Walk;
        // Walking ignores the pitch, or looking down would slow it.
        let pitch = if flying { self.pitch } else { 0.0 };
        let camera = Camera::from_yaw_pitch([0.0; 3], self.yaw, pitch);
        let steer = self.stick
            + DVec2::new(
                self.axis(Key::Left, Key::Right),
                self.axis(Key::Back, Key::Forward),
            );
        let mut wish = DVec3::from(camera.right) * steer.x + DVec3::from(camera.forward) * steer.y;
        if flying {
            wish.z += self.axis(Key::Up, Key::Down);
        }

        let up = self.held(Key::Up);
        // Holding the key keeps swimming up, but jumps only once.
        let jump = up && (self.body.is_swimming() || !self.up_was_held);
        self.up_was_held = up;

        let fast = if self.held(Key::Fast) {
            FAST_FACTOR
        } else {
            1.0
        };
        self.body.def_mut().fly_speed = FLY_SPEED * fast;
        // Also without input, which is what stops the body. A longer wish
        // than 1 is shortened there.
        let input = WalkInput {
            wish,
            jump,
            sink: self.held(Key::Down),
        };
        self.body.walk(scene, dt, input);

        // Outside the cave is air, so the edges need their own limit.
        let edge = 1e-3;
        let lo = DVec3::new(RADIUS, RADIUS, self.body.def().height);
        let hi = DVec3::new(
            f64::from(SIDE) - RADIUS - edge,
            f64::from(SIDE) - RADIUS - edge,
            f64::from(DEPTH) - edge,
        );
        self.body.set_pos(self.body.pos().clamp(lo, hi));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::WATERLINE_Z;
    use glam::IVec3;
    use roxlap_scene::GridTransform;

    const DT: f64 = 1.0 / 60.0;

    /// Move for a second and return how far the eye went.
    fn run(player: &mut Player, scene: &Scene) -> DVec3 {
        let start = player.body.eye_pos();
        for _ in 0..60 {
            player.update(scene, DT);
        }
        player.body.eye_pos() - start
    }

    fn floor(z: i32) -> Scene {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let (lo, hi) = (IVec3::new(0, 0, z), IVec3::new(SIDE - 1, SIDE - 1, z + 2));
        scene
            .grid_mut(id)
            .unwrap()
            .set_rect(lo, hi, Some(VoxColor(0x8080_8080)));
        scene
    }

    #[test]
    fn keys_move_along_the_camera() {
        for (key, sign) in [(Key::Forward, 1.0), (Key::Back, -1.0)] {
            let mut player = Player::new();
            player.look(300.0, 200.0);
            player.set_key(key, true);
            let forward = DVec3::from(player.camera().forward);
            let moved = run(&mut player, &Scene::new());
            assert!(
                moved.normalize().dot(forward) * sign > 0.9999,
                "{key:?} {moved}"
            );
        }
        for (key, sign) in [(Key::Right, 1.0), (Key::Left, -1.0)] {
            let mut player = Player::new();
            player.set_key(key, true);
            let right = DVec3::from(player.camera().right);
            let moved = run(&mut player, &Scene::new());
            assert!(
                moved.normalize().dot(right) * sign > 0.9999,
                "{key:?} {moved}"
            );
        }
        for (key, sign) in [(Key::Up, -1.0), (Key::Down, 1.0)] {
            let mut player = Player::new();
            player.set_key(key, true);
            let moved = run(&mut player, &Scene::new());
            assert!(moved.z * sign > 20.0, "{key:?} {moved}");
        }
    }

    #[test]
    fn speed_follows_the_controls() {
        let distance = |setup: fn(&mut Player)| {
            let mut player = Player::new();
            setup(&mut player);
            run(&mut player, &Scene::new()).length()
        };
        let one = distance(|p| p.set_key(Key::Forward, true));
        let two = distance(|p| {
            p.set_key(Key::Forward, true);
            p.set_key(Key::Right, true);
        });
        let half = distance(|p| p.set_stick(DVec2::new(0.0, 0.5)));
        assert!((two / one - 1.0).abs() < 0.01, "{two} {one}");
        let fast = distance(|p| {
            p.set_key(Key::Forward, true);
            p.set_key(Key::Fast, true);
        });
        assert!((half / one - 0.5).abs() < 0.03, "{half} {one}");
        assert!(fast > 1.5 * one, "{fast} {one}");
    }

    #[test]
    fn releasing_everything_stops() {
        let mut player = Player::new();
        player.set_key(Key::Forward, true);
        player.set_stick(DVec2::ONE);
        run(&mut player, &Scene::new());
        player.release_all();
        run(&mut player, &Scene::new());
        assert_eq!(run(&mut player, &Scene::new()), DVec3::ZERO);
    }

    #[test]
    fn a_control_is_held_until_its_last_button_is_released() {
        let mut player = Player::new();
        player.set_button(Key::Forward, 0, true);
        // A held key repeats.
        for _ in 0..3 {
            player.set_button(Key::Forward, 1, true);
        }
        player.set_button(Key::Forward, 1, false);
        assert!(player.held(Key::Forward));
        player.set_button(Key::Forward, 0, false);
        assert!(!player.held(Key::Forward));
    }

    #[test]
    fn looking_down_doesn_t_slow_walking() {
        let scene = floor(SPAWN.z + 2);
        let distance = |pitch| {
            let mut player = Player::new();
            player.toggle_walk();
            run(&mut player, &scene);
            player.look(0.0, pitch);
            player.set_key(Key::Forward, true);
            run(&mut player, &scene).truncate().length()
        };
        let level = distance(0.0);
        assert!(level > 2.0, "{level}");
        assert!((distance(1e6) - level).abs() < 1e-6);
    }

    /// The camera returns to the same place in both modes.
    #[test]
    fn respawning_puts_the_eye_in_the_middle() {
        let mut player = Player::new();
        assert_eq!(player.body.eye_pos(), SPAWN.as_dvec3());
        player.toggle_walk();
        run(&mut player, &Scene::new());
        player.respawn();
        assert!(player.body.eye_pos().distance(SPAWN.as_dvec3()) < 1e-9);
        assert_eq!(player.body.vel(), DVec3::ZERO);
    }

    #[test]
    fn walking_raises_the_eye() {
        let mut player = Player::new();
        let feet = player.body.pos();
        let flying = player.body.eye_pos();
        assert_eq!(player.toggle_walk(), MoveMode::Walk);
        assert_eq!(player.body.pos(), feet);
        assert!((feet.z - player.body.eye_pos().z - 1.62).abs() < 1e-9);
        assert_eq!(player.toggle_walk(), MoveMode::Fly);
        assert_eq!(player.body.eye_pos(), flying);
    }

    /// The whole body stays inside the cave, in both modes.
    #[test]
    fn the_cave_has_edges() {
        for walk in [false, true] {
            for corner in [DVec3::splat(-50.0), DVec3::splat(500.0)] {
                let mut player = Player::new();
                if walk {
                    player.toggle_walk();
                }
                player.body.teleport(corner);
                player.update(&Scene::new(), DT);
                let (feet, def) = (player.body.pos(), *player.body.def());
                assert!(feet.x >= RADIUS && feet.x + RADIUS < f64::from(SIDE));
                assert!(feet.y >= RADIUS && feet.y + RADIUS < f64::from(SIDE));
                assert!(feet.z - def.height >= 0.0 && feet.z < f64::from(DEPTH));
            }
        }
    }

    #[test]
    fn a_held_key_jumps_once() {
        let scene = floor(SPAWN.z + 2);
        let mut player = Player::new();
        player.toggle_walk();
        run(&mut player, &scene);
        assert!(player.body.on_ground());

        player.set_key(Key::Up, true);
        player.update(&scene, DT);
        assert!(player.body.vel().z < 0.0);
        run(&mut player, &scene);
        run(&mut player, &scene);
        for _ in 0..60 {
            player.update(&scene, DT);
            assert!(player.body.on_ground(), "jumped again");
        }
    }

    #[test]
    fn a_held_key_keeps_swimming_up() {
        let mut scene = floor(DEPTH - 3);
        let (id, _) = scene.grids().next().unwrap();
        scene.grid_mut(id).unwrap().add_water_volume(
            IVec3::new(0, 0, WATERLINE_Z),
            IVec3::new(SIDE - 1, SIDE - 1, DEPTH - 1),
        );
        let mut player = Player::new();
        player.toggle_walk();
        player.body.teleport(DVec3::new(64.0, 64.0, 240.0));
        player.set_key(Key::Down, true);
        run(&mut player, &scene);
        assert!(player.body.is_swimming());
        player.release_all();

        let mut climb = |held| {
            player.body.teleport(DVec3::new(64.0, 64.0, 240.0));
            player.set_key(Key::Up, held);
            -run(&mut player, &scene).z
        };
        let (drifting, swimming) = (climb(false), climb(true));
        assert!(swimming > drifting + 1.0, "{swimming} {drifting}");
    }
}
