//! Sample the same depth and velocity for warning, knockdown and limb drag.
use glam::DVec3;
use roxlap_physics::{DT, WaterColumn};

pub(super) fn approaching(at: DVec3, water: &impl Fn(DVec3) -> Option<WaterColumn>) -> bool {
    [
        DVec3::ZERO,
        DVec3::X * 26.,
        DVec3::X * 48.,
        DVec3::Y * 18.,
        DVec3::NEG_Y * 18.,
    ]
    .into_iter()
    .any(|offset| water(at + offset).is_some_and(|c| c.bed_z - c.surface_z > 2.))
}

pub(super) fn swept(water: Option<WaterColumn>) -> bool {
    water.is_some_and(|c| {
        let depth = c.bed_z - c.surface_z;
        depth > 13. || (depth > 2.5 && depth * c.velocity.length() > 165.)
    })
}

// A finite water column can cover just part of a joint, including
// near the bed. Correct the previous Verlet position to add velocity.
pub(super) fn pull(c: WaterColumn, r: f64, at: DVec3, prev: &mut DVec3) -> bool {
    let overlap = (at.z + r).min(c.bed_z) - (at.z - r).max(c.surface_z);
    if overlap <= 0. {
        return false;
    }
    let fraction = overlap / (2. * r);
    let drift = (c.velocity * DT).clamp_length_max(2.5);
    let lift = 9.81 * crate::play::SCALE * DT * DT * 1.34;
    *prev += ((at - *prev - drift) * 0.095 + DVec3::Z * lift) * fraction;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drag_follows_submerged_fraction_and_caps_fast_jets() {
        let mut c = WaterColumn::new(0., 8., DVec3::X * 60.);
        for (z, wet) in [
            (-2., 0.),
            (-1., 0.25),
            (0., 0.5),
            (2., 1.),
            (6., 1.),
            (9., 0.25),
            (10., 0.),
            (14., 0.),
        ] {
            let at = DVec3::new(7., -8., z);
            let mut prev = at - DVec3::Y;
            assert_eq!(pull(c, 2., at, &mut prev), wet > 0.);
            let v = at - prev;
            let expected = DVec3::new(
                0.095 * wet,
                1. - 0.095 * wet,
                -9.81 * 16. * 1.34 * wet / 3600.,
            );
            assert!(v.distance(expected) < 1e-10, "{z}: {v:?}");
        }
        c.velocity = DVec3::NEG_Y * 2500.;
        let at = DVec3::Z * 4.;
        let mut prev = at;
        assert!(pull(c, 1., at, &mut prev));
        assert!((prev.y - 0.095 * 2.5).abs() < 1e-10);
    }

    #[test]
    fn flooding_nearby_gives_warning_before_it_knocks_people_over() {
        let column =
            |depth, speed| Some(WaterColumn::new(176. - depth, 176., DVec3::NEG_X * speed));
        assert!(!swept(None));
        assert!(!swept(column(2.5, 120.)));
        assert!(!swept(column(13., 0.)));
        assert!(swept(column(13.01, 0.)));
        assert!(!swept(column(5., 33.)));
        assert!(swept(column(5., 33.1)));
        let at = DVec3::new(8., 4., 176.);
        assert!(!approaching(at, &|_| column(2., 0.)));
        for offset in [
            DVec3::ZERO,
            DVec3::X * 26.,
            DVec3::X * 48.,
            DVec3::Y * 18.,
            DVec3::NEG_Y * 18.,
        ] {
            assert!(approaching(at, &|p| if p == at + offset {
                column(2.01, 0.)
            } else {
                None
            }));
        }
    }
}
