//! Bounded visits to clusters suspended outside the player's simulation radius.
use crate::{Anchor, BodyState};
use glam::DVec3;
use std::{collections::BTreeMap, io};

/// Spatial and time limits for a [`SettlingPass`]. Durations count completed
/// simulation ticks, independent of render rate.
#[derive(Clone, Copy, Debug)]
pub struct SettlingConfig {
    /// World-space edge length of each grouping cell.
    pub bucket_size: f64,
    /// Radius of the extra simulation anchor.
    pub radius: f64,
    /// Minimum number of suspended pieces in a cell.
    pub minimum: usize,
    /// Ticks after starting until the first search (at least one).
    pub delay: u32,
    /// Ticks per visit, including unsuccessful searches.
    pub duration: u32,
    /// Maximum number of searches. Zero disables the pass.
    pub visits: u8,
}

impl Default for SettlingConfig {
    fn default() -> Self {
        Self {
            bucket_size: 96.,
            radius: 112.,
            minimum: 4,
            delay: 120,
            duration: 180,
            visits: 6,
        }
    }
}

/// A finite pass over the largest unvisited piles. No body handles are
/// retained across ticks. Append [`Self::anchor`] to the normal player
/// anchors before stepping physics. The pass neither steps nor bakes bodies.
#[derive(Default)]
pub struct SettlingPass {
    config: SettlingConfig,
    visited: Vec<Anchor>,
    focus: Option<Anchor>,
    remaining: u32,
    stops: u8,
}

impl SettlingPass {
    /// Create an idle pass. Call [`Self::start`] when the collapse ends.
    ///
    /// # Errors
    /// Requires positive finite lengths, a nonzero group size and a nonzero visit duration.
    pub fn new(config: SettlingConfig) -> io::Result<Self> {
        if [config.bucket_size, config.radius]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || config.minimum == 0
            || config.duration == 0
        {
            return Err(io::Error::other("invalid settling limits"));
        }
        Ok(Self {
            config,
            ..Self::default()
        })
    }

    /// Start or restart a pass, releasing the previous focus immediately.
    pub fn start(&mut self) {
        self.visited.clear();
        self.focus = None;
        self.stops = self.config.visits;
        self.remaining = self.config.delay.max(1);
    }

    /// At most one extra active region.
    #[must_use]
    pub fn anchor(&self) -> Option<Anchor> {
        self.focus
    }

    /// Supply eligible debris as a lazy iterator. Only enumerate it on a
    /// search tick. Repeated attempts are bounded even when all piles vanish.
    pub fn advance(&mut self, bodies: impl IntoIterator<Item = BodyState>) {
        if self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        if self.remaining != 0 {
            return;
        }
        self.focus = None;
        if self.stops > 0 {
            self.stops -= 1;
            self.remaining = self.config.duration;
            self.focus = self.choose(bodies);
            if let Some(anchor) = self.focus {
                self.visited.push(anchor);
            }
        }
    }

    fn choose(&self, bodies: impl IntoIterator<Item = BodyState>) -> Option<Anchor> {
        let mut groups = BTreeMap::<_, (usize, DVec3)>::new();
        for b in bodies.into_iter().filter(|b| b.suspended) {
            let key = (b.position / self.config.bucket_size)
                .floor()
                .as_ivec3()
                .to_array();
            let group = groups.entry(key).or_default();
            group.0 += 1;
            group.1 += b.position;
        }
        groups
            .into_values()
            .filter(|(n, _)| *n >= self.config.minimum)
            .map(|(n, sum)| (n, sum / n as f64))
            .filter(|(_, center)| self.visited.iter().all(|a| !a.contains(*center)))
            .max_by_key(|(n, _)| *n)
            .map(|(_, center)| Anchor {
                center,
                radius: self.config.radius,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn stone(x: f64) -> BodyState {
        BodyState {
            position: DVec3::X * x,
            rotation: glam::DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            sleeping: false,
            suspended: true,
        }
    }
    fn no_scan() -> impl Iterator<Item = BodyState> {
        std::iter::from_fn(|| panic!("unexpected debris scan"))
    }
    #[test]
    fn visits_are_lazy_bounded_and_can_restart() {
        let config = SettlingConfig {
            bucket_size: 10.,
            radius: 12.,
            minimum: 2,
            delay: 2,
            duration: 3,
            visits: 2,
        };
        let mut pass = SettlingPass::new(config).unwrap();
        pass.advance(no_scan());
        pass.start();
        pass.advance(no_scan());
        let mut active = stone(25.);
        active.suspended = false;
        let bodies = [
            stone(-1.),
            stone(-2.),
            stone(-3.),
            stone(0.),
            stone(1.),
            stone(24.),
            active,
            stone(42.),
            stone(44.),
        ];
        pass.advance(bodies);
        let first = pass.anchor().unwrap();
        assert_eq!((first.center.x, first.radius), (-2., 12.));
        for _ in 0..2 {
            pass.advance(no_scan());
            assert_eq!(pass.anchor().unwrap().center, first.center);
        }
        pass.advance(bodies);
        assert_eq!(pass.anchor().unwrap().center.x, 43.);
        for _ in 0..4 {
            pass.advance(no_scan());
        }
        assert!(pass.anchor().is_none());
        pass.start();
        pass.advance(no_scan());
        pass.advance(bodies);
        assert_eq!(pass.anchor().unwrap().center, first.center);
        pass.start();
        assert!(pass.anchor().is_none());
    }
    #[test]
    fn invalid_groups_and_unbounded_regions_are_rejected() {
        let config = SettlingConfig::default();
        for entry in [
            SettlingConfig {
                minimum: 0,
                ..config
            },
            SettlingConfig {
                duration: 0,
                ..config
            },
            SettlingConfig {
                radius: f64::INFINITY,
                ..config
            },
            SettlingConfig {
                bucket_size: 0.,
                ..config
            },
        ] {
            assert!(SettlingPass::new(entry).is_err());
        }
    }
}
