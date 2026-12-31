//! Choreography in local space. X faces forward and positive Z points down.
use super::super::{arena, height};
use super::{BOUT, CLASH, Pose, SAND};
use glam::{DQuat, DVec3};
use roxlap_scene::Grid;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
const UP: DVec3 = DVec3::NEG_Z;

pub(super) struct Actor {
    pub at: DVec3,
    yaw: f64,
    lift: f64,
    lean: f64,
    feet: [DVec3; 2],
    hands: [DVec3; 2],
    seated: bool,
}

pub(super) fn standing(x: f64, y: f64, z: f64, yaw: f64) -> Actor {
    Actor {
        at: DVec3::new(x, y, z),
        yaw,
        lift: 12.,
        lean: 0.,
        seated: false,
        feet: [DVec3::new(0., -2., -1.), DVec3::new(0., 2., -1.)],
        hands: [DVec3::new(1., -5., -12.), DVec3::new(1., 5., -12.)],
    }
}

pub(super) fn actor(i: usize, tick: u32, alarm: bool) -> Actor {
    let t = f64::from(tick) / 60.;
    let phase = t * 3.1 + i as f64 * 1.73;
    let mut a = match i {
        0..=7 => trade(i, phase),
        8..=11 => walk(i, t),
        12..=13 => fight(i, tick),
        _ => spectator(i - 14, tick, phase),
    };
    if alarm {
        let flinch = phase.sin();
        a.lean = 2. + 0.7 * flinch;
        a.lift -= 1.1;
        a.hands = [DVec3::new(2., -3., -23.), DVec3::new(3., 3., -22. + flinch)];
    }
    a
}

fn trade(i: usize, t: f64) -> Actor {
    let x = [-37., -15., 29., 51.][i % 4];
    let a = if i < 4 {
        standing(x, -89., 152., FRAC_PI_2)
    } else {
        standing(x + 5., -68., 154., -FRAC_PI_2 - 0.18)
    };
    gesture(a, t)
}

pub(super) fn gesture(mut a: Actor, t: f64) -> Actor {
    let reach = (0.5 + 0.5 * t.sin()).powi(2);
    a.yaw += 0.19 * (t * 0.53).sin();
    a.lean = 1.5 * reach;
    a.hands[1] = DVec3::new(
        4. + 5. * reach,
        3. - 2. * reach,
        -17. - 4. * (t * 0.7).cos(),
    );
    a.hands[0] = DVec3::new(4., -4., -15. + 2. * t.cos());
    a
}

fn walk(i: usize, t: f64) -> Actor {
    // Smooth reversals leave time for the hips and shoulders to turn.
    let (x, y, heading, r, rate) = match i {
        8 => (-112., -10., 0., 81., 0.27),
        9 => (-110., 11., 0., 72., 0.32),
        10 => (88., 122., FRAC_PI_2, 77., 0.3),
        _ => (9., -49., 0., 32., 0.58),
    };
    let p = t * rate + 2.2 * (i - 8) as f64;
    let along = r * p.sin();
    let x = x + heading.cos() * along;
    let y = y + heading.sin() * along;
    let yaw = heading + FRAC_PI_2 * (1. - (p.cos() * 7.).tanh());
    let z = f64::from(height(x.floor() as i32, y.floor() as i32));
    stride(standing(x, y, z, yaw), along, p.cos())
}

pub(super) fn stride(mut a: Actor, along: f64, pace: f64) -> Actor {
    let stride = along * TAU / 15.;
    let step = stride.sin() * pace.abs();
    a.lift += 0.38 * step.abs();
    for j in 0..2 {
        let sign = if j == 0 { 1. } else { -1. };
        let swing = sign * step;
        a.feet[j].x = 3.7 * swing;
        a.feet[j].z -= 2.2 * (sign * stride.cos() * pace).max(0.);
        a.hands[j].x -= 3.9 * swing;
        a.hands[j].z -= 1. + swing.abs();
    }
    a
}

// Alternate lunges. The tip of the attacking blade reaches the opposing
// shield at CLASH, followed by the reaction on the terraces.
fn fight(i: usize, tick: u32) -> Actor {
    let time = f64::from(tick) / 60.;
    let yaw = 0.43 * (time * 0.91).sin() + if i == 12 { 0. } else { PI };
    let phase = (f64::from(tick % BOUT) - f64::from(CLASH)) / 60.;
    let swing = (-phase * phase * 32.).exp();
    let attacking = tick / BOUT % 2 == i as u32 % 2;
    let lunge = if attacking { swing * 7. } else { -swing * 1.4 };
    let at = SAND - DVec3::new(yaw.cos(), yaw.sin(), 0.) * (15.5 - lunge);
    let mut a = standing(at.x, at.y, at.z, yaw);
    a.lift = 10.6 - 0.8 * swing + 0.35 * (time * 8.).cos();
    a.lean = 1. + lunge * 0.23;
    a.feet[0].x = 4.2;
    a.feet[1].x = -4.2;
    a.hands[0] = DVec3::new(6. + swing, -3.3, -17. - swing);
    let strike = if attacking { swing } else { 0. };
    a.hands[1] = DVec3::new(
        3. + 8. * strike,
        5. - 2. * strike,
        -19. - 2. * (phase * TAU).cos(),
    );
    a
}

// Finish the current stance, lower both arms and stop circling. Use the
// fallen opponent's age so saving halfway through does not restart the bout.
pub(super) fn stand_down(i: usize, tick: u32, elapsed: u32) -> Actor {
    let mut a = fight(i, tick.wrapping_sub(elapsed));
    let t = (f64::from(elapsed) / 30.).min(1.);
    let blend = t * t * (3. - 2. * t);
    let yaw = if i == 12 { 0. } else { PI };
    let rest = SAND - DVec3::new(yaw.cos(), yaw.sin(), 0.) * 15.5;
    a.at = a.at.lerp(rest, blend);
    a.yaw += (yaw - a.yaw) * blend;
    a.lift += (11.4 + (f64::from(tick) * 0.055).sin() * 0.18 - a.lift) * blend;
    a.lean *= 1. - blend;
    a.hands[0] = a.hands[0].lerp(DVec3::new(4., -4., -12.), blend);
    a.hands[1] = a.hands[1].lerp(DVec3::new(-1., 5., -11.), blend);
    a
}

fn spectator(i: usize, tick: u32, t: f64) -> Actor {
    let angle: [f64; 18] = [
        0.39, 0.61, 0.81, 1.04, -0.41, -0.62, -0.85, -1.06, 2.1, 2.34, 2.56, 2.78, -2.16, -2.4,
        -2.65, -2.87, 0.7, 2.44,
    ];
    let radius = if i >= 16 {
        0.85
    } else {
        0.67 + 0.04 * (i % 3) as f64
    };
    let x = (88.5 + 124. * radius * angle[i].cos()).floor() + 0.5;
    let y = (326.5 + 100. * radius * angle[i].sin()).floor() + 0.5;
    let z = arena::seat_level(x as i32, y as i32);
    let yaw = (SAND.y - y).atan2(SAND.x - x);
    let mut a = standing(x, y, z, yaw);
    let lag = f64::from(tick % BOUT) - 44. - (i % 6) as f64 * 2.;
    let cheer = (-((lag - 8.) / 12.).powi(2)).exp();
    a.lift = 1.75;
    a.seated = true;
    a.lean = 1.4 + 0.55 * t.sin() - cheer;
    for j in 0..2 {
        let side = if j == 0 { -1. } else { 1. };
        a.feet[j] = DVec3::new(7., side * 2., 3.);
        let clap = (t * 4.).sin().abs();
        a.hands[j] = DVec3::new(
            6. - cheer * 2.,
            side * (1. + 3. * clap),
            -5. - cheer * 11. - 0.65 * t.cos(),
        );
    }
    a
}

impl Actor {
    pub(super) fn alarmed(mut self, t: f64) -> Self {
        self.lean = 2.3;
        self.lift -= 0.8;
        self.hands[0] = DVec3::new(4., -4., -20. - t.sin());
        self.hands[1].z -= 3.;
        self
    }

    pub fn supported(&self, grid: &Grid) -> bool {
        grid.voxel_solid(self.at.floor().as_ivec3())
    }
    pub fn pose(&self) -> Pose {
        let mut p = [DVec3::ZERO; 15];
        p[0] = UP * self.lift;
        p[1] = p[0] + UP * 8. + DVec3::X * self.lean;
        p[2] = p[1] + UP * 4. + DVec3::X * 0.45;
        for side in 0..2 {
            let right = if side == 0 { DVec3::NEG_Y } else { DVec3::Y };
            let arm = 3 + side * 3;
            p[arm] = p[1] + right * 4.;
            p[arm + 2] = self.hands[side];
            p[arm + 1] = bend(p[arm], p[arm + 2], right * 0.42 - UP - DVec3::X * 0.55, 5.);
            let leg = 9 + side * 3;
            p[leg] = p[0] + right * 2.;
            p[leg + 2] = self.feet[side];
            p[leg + 1] = if self.seated {
                p[leg] + DVec3::X * 5.8
            } else {
                bend(p[leg], p[leg + 2], DVec3::X, 5.9)
            };
        }
        let rot = DQuat::from_rotation_z(self.yaw);
        Pose(p.map(|v| self.at + rot * v))
    }
}

// Two equal bones meet in the plane selected by the elbow/knee hint.
fn bend(a: DVec3, b: DVec3, hint: DVec3, length: f64) -> DVec3 {
    let axis = (b - a).normalize_or_zero();
    let dir = (hint - axis * hint.dot(axis)).normalize_or_zero();
    (a + b) * 0.5
        + dir
            * (length * length - 0.25 * a.distance_squared(b))
                .max(0.)
                .sqrt()
}
