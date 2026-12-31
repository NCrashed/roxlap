//! Foundry scripts. All routes advance the same simulation as the interactive window.
use super::{Viewer, play, props, sound};
use Cue::{Edit, Grab, Push, Release};
use roxlap_render::tour::{self, cues};

#[derive(Clone, Copy)]
enum Cue {
    Push(f64),
    Edit(bool),
    Grab,
    Release,
}

const WORKSHOP: &[(usize, Cue)] = &[
    (44, Push(-1.)),
    (118, Edit(true)),
    (122, Edit(true)),
    (126, Edit(true)),
    (130, Edit(true)),
    (134, Edit(true)),
    (146, Edit(false)),
    (150, Edit(false)),
    (154, Edit(false)),
    (158, Edit(false)),
    (174, Grab),
    (198, Release),
    (343, Push(1.)),
];

impl Viewer {
    // Walk into the court and follow the falling storeys down to the rubble.
    fn follow_galleries(&mut self, index: usize) {
        let [x, _, eye] = self.play.camera().pos;
        self.screen.controls.forward = if index > 53 && x < -103. { 0.58 } else { 0. };
        let height = match self.play.arcade.as_ref().unwrap().standing() {
            3 => return,
            2 => 78.,
            1 => 112.,
            _ => 147.,
        };
        let target = (height - eye).atan2(-40. - x);
        self.play.pitch += (target - self.play.pitch) * 0.065;
    }

    fn cascade_tour(&mut self, dir: &std::path::Path) {
        let mut settled = 0;
        let follow = self.play.location == play::Location::Temple
            && self.play.experiment == play::Experiment::Default;
        let observe = self.play.experiment != play::Experiment::Collapse;
        for index in 0..self.play.experiment.seconds() * 30 {
            if follow {
                self.follow_galleries(index);
            }
            if index == 30 {
                self.play.trigger_demo(&mut self.screen.controls);
            }
            self.advance(2);
            self.capture(&dir.join(format!("{index:04}.png")));
            if observe && self.play.arcade.as_ref().unwrap().standing() == 0 {
                settled += 1;
                if settled == 120 {
                    return;
                }
            }
        }
    }

    // Start high enough to see the stored water and the dry lower pool together.
    fn breach_tour(&mut self, dir: &std::path::Path) {
        for index in 0..360 {
            if index == 72 {
                self.play.trigger_demo(&mut self.screen.controls);
            }
            self.advance(2);
            let t = f64::from(index) / 30.;
            let approach = tour::ease(t, 0., 4.);
            let follow = tour::ease(t, 4., 7.8);
            let camera = roxlap_core::Camera::orbit(
                1.12 - 0.37 * approach - 1.20 * follow,
                1.13 - 0.57 * approach + 0.34 * follow,
                131. - 29. * approach - 7. * follow,
                [
                    -76. - 12. * approach - 5. * follow,
                    0.,
                    121. + 10. * approach + 11. * follow,
                ],
            );
            self.capture_from(&dir.join(format!("{index:04}.png")), camera);
        }
    }

    // Repeatable gallery run. Drive the real walker through the same controls
    // as the window. Only successful physics steps count towards a frame.
    pub(super) fn tour(&mut self, dir: &std::path::Path) {
        std::fs::create_dir(dir).expect("choose a new directory for the tour");
        self.advance(180);
        match self.play.location {
            play::Location::City => self.city_tour(dir, CityRoute::select(std::env::args())),
            play::Location::Foundry => self.foundry_tour(dir),
            play::Location::Flood => self.flood_tour(dir),
            play::Location::Breach => self.breach_tour(dir),
            play::Location::Temple | play::Location::Aqueduct => self.cascade_tour(dir),
        }
    }

    fn flood_tour(&mut self, dir: &std::path::Path) {
        let mut mix = sound::city::Mix::new(420);
        self.play.take_sounds();
        for i in 0..420 {
            if i == 42 {
                self.play.cut(props::cascade::Cut::Collapse);
            }
            self.advance(2);
            let t = i as f64 / 419.;
            let camera = roxlap_core::Camera::from_yaw_pitch(
                [
                    -297. - 28. * t,
                    -198. + 223. * t,
                    17. - 147. * (t * std::f64::consts::FRAC_PI_2).sin(),
                ],
                0.54 - 0.58 * t,
                0.31 + 0.36 * (t * std::f64::consts::FRAC_PI_2).sin(),
            );
            mix.add(camera, None, self.play.take_sounds());
            self.capture_from(&dir.join(format!("{i:04}.png")), camera);
        }
        mix.save(dir).expect("write flood sound");
    }

    fn city_tour(&mut self, dir: &std::path::Path, route: CityRoute) {
        let mut mix = sound::city::Mix::new(900);
        self.play.take_sounds();
        for index in 0..900 {
            route.direct(index, &mut self.play, &mut self.screen.controls);
            self.advance(2);
            let camera = route.camera(index, self.play.camera());
            mix.add(camera, self.play.wave_tick(), self.play.take_sounds());
            self.capture_from(&dir.join(format!("{index:04}.png")), camera);
        }
        mix.save(dir).expect("write city sound");
    }

    fn tour_action(&mut self, index: usize) {
        for &(_, action) in cues(WORKSHOP, index..index + 1) {
            match action {
                Push(amount) => self.screen.controls.push = amount,
                Edit(add) => {
                    self.play.brush = 2;
                    self.play.edit(add).unwrap();
                }
                Grab => self.play.begin_drag().unwrap(),
                Release => self.play.end_drag(),
            }
        }
    }

    fn foundry_tour(&mut self, dir: &std::path::Path) {
        let mut recording = sound::Recording::new(470);
        for index in 0_usize..470 {
            // Pause the camera to grow a boss on the top crate and cut it back.
            let frame = index - index.saturating_sub(114).min(60);
            let ease = |start, duration| tour::ease(frame as f64, start, duration);
            let aim_crate = ease(68., 46.) - ease(143., 23.);
            let lift = ease(115., 17.) - ease(143., 23.);
            self.play.yaw =
                -0.61 * (ease(12., 28.) - ease(68., 46.)) + 0.58 * aim_crate + 0.23 * lift;
            self.play.pitch = 0.03 - 0.16 * aim_crate - 0.27 * lift
                + 0.29 * (ease(178., 28.) - ease(218., 31.))
                - 0.045 * ease(300., 19.);
            self.tour_action(index);
            self.screen.controls.forward =
                f64::from((166..280).contains(&frame) || (301..336).contains(&frame));
            self.screen.controls.release = frame == 355;
            for step in 0..2 {
                self.advance(1);
                if let Some(hit) = self.play.take_strike() {
                    recording.add(index * 2 + step, hit);
                }
            }
            self.capture(&dir.join(format!("{index:04}.png")));
        }
        recording.save(dir).expect("write tour audio");
    }
}

// Only the walking route steers the player. A flyover should never move
// the physics anchor or change which buildings the simulation keeps awake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CityRoute {
    Walk,
    Arena,
    Festival,
}

impl CityRoute {
    fn select(args: impl Iterator<Item = String>) -> Self {
        let mut route = Self::Walk;
        for arg in args {
            match arg.as_str() {
                "--festival" => return Self::Festival,
                "--colosseum" => route = Self::Arena,
                _ => {}
            }
        }
        route
    }

    fn direct(self, index: i32, play: &mut play::Playground, controls: &mut play::Controls) {
        if self == Self::Walk {
            let time = f64::from(index) / 30.;
            (play.yaw, play.pitch) = street_angles(time);
            controls.forward = if time > 19. && play.camera().pos[0] < -47. {
                0.58
            } else {
                0.
            };
        }
        let collapse = if self == Self::Walk { 90 } else { 310 };
        if index == collapse {
            play.cut(props::cascade::Cut::Collapse);
        }
    }

    fn camera(self, index: i32, walker: roxlap_core::Camera) -> roxlap_core::Camera {
        let t = f64::from(index) / 30.;
        match self {
            Self::Walk => walker,
            Self::Arena => props::city::tour_camera(t),
            Self::Festival => props::city::festival_camera(t),
        }
    }
}

// Turn back to the crater, then follow the first salvo over the pass.
fn street_angles(time: f64) -> (f64, f64) {
    let ease = |start, duration| tour::ease(time, start, duration);
    let look_back = ease(0.65, 2.4) - ease(5.35, 2.2);
    let yaw = -std::f64::consts::PI * look_back - 0.46 * (ease(6., 1.4) - ease(7.6, 1.8))
        + 0.26 * (ease(8., 1.8) - ease(10., 1.5))
        - 0.09 * ease(13., 3.);
    let pitch = 0.285 - 0.63 * ease(0.8, 2.) - 0.24 * ease(3., 1.7)
        + 0.82 * ease(6., 2.2)
        + 0.095 * ease(10., 2.)
        - 0.36 * ease(21., 5.);
    (yaw, pitch)
}

#[test]
fn city_routes_keep_the_camera_independent_and_trigger_only_on_the_authored_frame() {
    use CityRoute::{Arena, Festival, Walk};
    assert_eq!(CityRoute::select(["--city".into()].into_iter()), Walk);
    assert_eq!(CityRoute::select(["--colosseum".into()].into_iter()), Arena);
    assert_eq!(
        CityRoute::select(["--colosseum".into(), "--festival".into()].into_iter()),
        Festival
    );
    for (route, at) in [(Walk, 90), (Festival, 310)] {
        let mut play = play::Playground::open(play::Location::City).unwrap();
        let mut controls = play::Controls::default();
        let eye = play.camera();
        route.direct(at - 1, &mut play, &mut controls);
        assert!(play.wave_tick().is_none());
        route.direct(at, &mut play, &mut controls);
        assert!(play.wave_tick().is_some());
        route.direct(600, &mut play, &mut controls);
        assert_eq!(controls.forward, if route == Walk { 0.58 } else { 0. });
        assert_eq!(play.camera().pos, eye.pos);
        assert_eq!(Walk.camera(90, eye).pos, eye.pos);
        assert_eq!(Arena.camera(90, eye).pos, props::city::tour_camera(3.).pos);
        assert_eq!(
            Festival.camera(90, eye).pos,
            props::city::festival_camera(3.).pos
        );
    }
}
