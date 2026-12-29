//! Deterministic camera moves and frame cues for replays and offline tours.
//! Time units are chosen by the author. Sample the camera freely, and
//! dispatch cues once for each non-overlapping range of simulation frames.
use roxlap_core::Camera;
use std::ops::Range;

/// Eye position in world units and unwrapped angles in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// World-space eye.
    pub eye: [f64; 3],
    /// Heading about +Z.
    pub yaw: f64,
    /// Positive angles look down.
    pub pitch: f64,
}

impl Pose {
    /// An authored camera key.
    #[must_use]
    pub const fn new(eye: [f64; 3], yaw: f64, pitch: f64) -> Self {
        Self { eye, yaw, pitch }
    }

    /// Interpolate between keys. Angles can describe a full turn.
    /// Use [`ease`] for a smooth start and stop.
    #[must_use]
    pub fn towards(self, end: Self, fraction: f64) -> Self {
        let t = fraction.clamp(0., 1.);
        let mix = |a: f64, b: f64| a * (1. - t) + b * t;
        Self::new(
            std::array::from_fn(|i| mix(self.eye[i], end.eye[i])),
            mix(self.yaw, end.yaw),
            mix(self.pitch, end.pitch),
        )
    }

    /// Create a camera without changing the simulation's player or anchors.
    #[must_use]
    pub fn camera(self) -> Camera {
        Camera::from_yaw_pitch(self.eye, self.yaw, self.pitch)
    }
}

/// Clamped cubic smoothstep. Non-positive durations cut at `start`.
#[must_use]
pub fn ease(time: f64, start: f64, duration: f64) -> f64 {
    if duration <= 0. {
        return f64::from(time >= start);
    }
    let t = ((time - start) / duration).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Events in a half-open frame range, in script order. Supply a slice
/// sorted by frame. Duplicate frame numbers are allowed. No allocation.
#[must_use]
pub fn cues<T>(script: &[(usize, T)], frames: Range<usize>) -> &[(usize, T)] {
    let first = script.partition_point(|(at, _)| *at < frames.start);
    let rest = &script[first..];
    &rest[..rest.partition_point(|(at, _)| *at < frames.end)]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuts_hold_and_moves_interpolate_in_authored_angle_space() {
        let start = Pose::new([2., 4., 1.], 0., -0.5);
        let end = Pose::new([4., 0., 1.], std::f64::consts::TAU, 0.5);
        assert_eq!(start.towards(end, -0.1), start);
        assert_eq!(start.towards(end, 1.4), end);
        let mid = start.towards(end, ease(4., 2., 4.)).camera();
        assert_eq!(mid.pos, [3., 2., 1.]);
        assert!(mid.forward[0] < -0.999);
        assert_eq!(ease(-1., 0., 0.), 0.);
        assert_eq!(ease(0., 0., 0.), 1.);
        assert_eq!(ease(1., 0., 4.), 0.15625);
        assert_eq!(ease(6., 0., 4.), 1.);
    }
    #[test]
    fn skipped_frames_and_simultaneous_cues_keep_authored_order() {
        let events = [(0, "intro"), (4, "raise"), (4, "ring"), (9, "cut")];
        assert_eq!(cues(&events, 0..1), &events[..1]);
        assert_eq!(cues(&events, 1..9), &events[1..3]);
        assert_eq!(cues(&events, 4..5), &events[1..3]);
        assert!(cues(&events, 5..5).is_empty());
        assert!(cues(&events, 10..11).is_empty());
    }
}
