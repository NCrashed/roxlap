//! Group six 120 Hz discharge samples per puff. No mass returns from this trail.
use roxlap_fluids::SteamFlow;
use std::collections::VecDeque;

const TICKS: usize = 6;
const TRAIL: usize = 20;
pub(super) const SIZE: [u32; 3] = [40, 30, 44];
pub(super) const CORNER: [f32; 3] = [-90., 0., 120.];
pub(super) const STEP: f32 = 2.;

#[derive(Default)]
pub(crate) struct Exhaust {
    history: VecDeque<[f32; 2]>,
    readings: VecDeque<[f32; 3]>,
    tick: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Puff {
    pub center: [f32; 3],
    pub radius: f32,
    pub opacity: f32,
}

impl Exhaust {
    pub(crate) fn push(&mut self, f: SteamFlow) {
        if self.tick.is_multiple_of(TICKS) {
            self.history.truncate(TRAIL - 1);
            self.history.push_front([0.; 2]);
        }
        let newest = self.history.front_mut().unwrap();
        newest[0] += f.relief_kg as f32;
        newest[1] += f.leak_kg as f32;
        self.readings.truncate(59);
        self.readings
            .push_front([f.feed_kg as f32, f.relief_kg as f32, f.leak_kg as f32]);
        self.tick += 1;
    }

    /// Half-second moving averages of feed, relief and rupture flows in g/s.
    pub(crate) fn rates(&self) -> [f32; 3] {
        std::array::from_fn(|i| self.readings.iter().map(|r| r[i]).sum::<f32>() * 2000.)
    }

    pub(super) fn puffs(&self) -> impl Iterator<Item = Puff> + '_ {
        let phase = self.tick.saturating_sub(1) % TICKS;
        self.history
            .iter()
            .enumerate()
            .flat_map(move |(i, amounts)| {
                let age = (i * TICKS + phase) as f32;
                let t = age / (TICKS * TRAIL) as f32;
                let drift = (self.tick as f32 - age) * 0.14;
                amounts.iter().enumerate().filter_map(move |(port, &mass)| {
                    if mass == 0. {
                        return None;
                    }
                    let jitter = 5. * t * drift.sin();
                    let center = if port == 0 {
                        [-69. + 9. * t * t + jitter, 13. + 6. * t, 78. + 35. * t]
                    } else {
                        [-55. + 34. * t, 18. + 25. * t + jitter, 45. + 22. * t * t]
                    };
                    Some(Puff {
                        center,
                        radius: 4.1 + 8.5 * t,
                        opacity: (mass * 14500.).min(0.86) * (1. - t * t).powi(2),
                    })
                })
            })
    }
}

pub(super) struct Cloud {
    pub cells: Vec<[u8; 4]>,
}

impl Default for Cloud {
    fn default() -> Self {
        Self {
            cells: vec![[0; 4]; SIZE.into_iter().product::<u32>() as usize],
        }
    }
}

impl Cloud {
    pub fn fill(&mut self, history: &Exhaust) {
        self.cells.fill([0; 4]);
        for puff in history.puffs() {
            self.add(puff);
        }
    }

    fn add(&mut self, puff: Puff) {
        let [w, d, _] = SIZE;
        let [x, y, h] = puff.center;
        let [cx, cy, cz] = [x - CORNER[0], y - CORNER[1], CORNER[2] - h].map(|v| v / STEP - 0.5);
        let r = puff.radius / STEP;
        let range = |c: f32, n: u32| (c - r).ceil() as u32..=((c + r) as u32).min(n - 1);
        let distance = |v: u32, c: f32| ((v as f32 - c) / r).powi(2);
        for z in range(cz, SIZE[2]) {
            for y in range(cy, d) {
                let yz = distance(y, cy) + distance(z, cz);
                for x in range(cx, w) {
                    let falloff = (1. - yz - distance(x, cx)).max(0.);
                    let cell = &mut self.cells[(x + w * (y + d * z)) as usize];
                    let a = puff.opacity * falloff * falloff;
                    let alpha = f32::from(cell[3]) + a * (255. - f32::from(cell[3]));
                    *cell = [
                        (alpha * 0.83) as u8,
                        (alpha * 0.94) as u8,
                        alpha as u8,
                        alpha as u8,
                    ];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vents_emit_only_actual_discharges_and_the_old_plume_clears() {
        let mut history = Exhaust::default();
        let mut grid = Cloud::default();
        grid.fill(&history);
        assert!(grid.cells.iter().all(|p| *p == [0; 4]));
        let jet = SteamFlow {
            leak_kg: 0.00001,
            ..Default::default()
        };
        for _ in 0..96 {
            history.push(jet);
        }
        grid.fill(&history);
        let leak = grid.cells.clone();
        assert!(leak.iter().any(|p| p[3] > 15));
        for _ in 0..144 {
            history.push(SteamFlow::default());
        }
        grid.fill(&history);
        assert!(grid.cells.iter().all(|p| *p == [0; 4]));
        for _ in 0..96 {
            history.push(SteamFlow {
                relief_kg: 0.00001,
                ..Default::default()
            });
        }
        grid.fill(&history);
        assert!(grid.cells.iter().any(|p| p[3] > 15));
        assert!(
            grid.cells
                .iter()
                .zip(leak)
                .all(|(p, q)| p[3] == 0 || q[3] == 0)
        );
    }

    #[test]
    fn the_meter_averages_a_pulsed_discharge_while_paused_time_stays_out() {
        let mut e = Exhaust::default();
        let f = SteamFlow {
            feed_kg: 0.000_004,
            relief_kg: 0.000_010,
            ..Default::default()
        };
        for _ in 0..30 {
            e.push(f);
        }
        for _ in 0..30 {
            e.push(SteamFlow::default());
        }
        let [feed, relief, leak] = e.rates();
        assert!((feed - 0.24).abs() < 0.00001);
        assert!((relief - 0.6).abs() < 0.00001);
        assert_eq!(leak, 0.);
        for _ in 0..30 {
            e.push(SteamFlow::default());
        }
        assert_eq!(e.rates(), [0.; 3]);
    }

    #[test]
    fn the_two_ports_have_distinct_trajectories_and_fade_after_one_second() {
        let mut e = Exhaust::default();
        e.push(SteamFlow {
            relief_kg: 0.00002,
            leak_kg: 0.00001,
            ..Default::default()
        });
        let origin: Vec<_> = e.puffs().collect();
        assert_eq!(origin[0].center, [-69., 13., 78.]);
        assert_eq!(origin[1].center, [-55., 18., 45.]);
        for _ in 0..60 {
            e.push(SteamFlow::default());
        }
        let half: Vec<_> = e.puffs().collect();
        let sway = 2.5 * 0.14_f32.sin();
        assert_eq!(half[0].center, [-66.75 + sway, 16., 95.5]);
        assert_eq!(half[1].center, [-38., 30.5 + sway, 50.5]);
        assert!((half[0].radius - 8.35).abs() < 0.00001);
        assert!((half[0].opacity - 0.290 * 0.5625).abs() < 0.00001);
        assert!((half[1].opacity - 0.145 * 0.5625).abs() < 0.00001);
        for _ in 0..60 {
            e.push(SteamFlow::default());
        }
        assert!(e.puffs().next().is_none());
    }

    #[test]
    fn a_half_opaque_puff_stays_inside_the_box_and_blends_with_its_neighbours() {
        let mut grid = Cloud::default();
        assert!(grid.cells.iter().all(|p| *p == [0; 4]));
        let p = Puff {
            center: [-89., 1., 119.],
            radius: 4.,
            opacity: 0.5,
        };
        grid.add(p);
        assert_eq!(grid.cells[0], [105, 119, 127, 127]);
        for i in [1, 40, 1200] {
            assert_eq!(grid.cells[i], [59, 67, 71, 71]);
        }
        assert_eq!(grid.cells[1241], [6, 7, 7, 7]);
        assert_eq!(grid.cells[2], [0; 4]);
        grid.add(p);
        assert_eq!(grid.cells[0], [158, 179, 191, 191]);
        grid.add(Puff {
            center: [-11., 59., 33.],
            ..p
        });
        assert_eq!(grid.cells.last(), Some(&[105, 119, 127, 127]));
    }
}
