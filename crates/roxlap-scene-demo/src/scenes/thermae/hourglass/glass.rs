use roxlap_fluids::granular::{Bed, FULL, Movement, Pos};

pub const HALF: i32 = 25;
pub const R: i32 = 12;
pub const HZ: f64 = 60.;

// Distance from the waist in whole layers. Zero lies on both
// sides of the shutter so inversion is exactly symmetric.
pub fn radius(z: i32) -> f32 {
    let t = z.max(-1 - z) as f32;
    let neck = 1.45 + t * 0.68;
    let shoulder = (R as f32 + 0.3) - 0.055 * (t - 18.).max(0.).powi(2);
    neck.min(shoulder)
}
fn cells() -> impl Iterator<Item = Pos> {
    (-HALF..HALF).flat_map(|z| {
        let r2 = radius(z).powi(2) as i32;
        (-R..=R).flat_map(move |y| {
            (-R..=R)
                .filter(move |&x| x * x + y * y <= r2)
                .map(move |x| [x, y, z])
        })
    })
}

pub struct Glass {
    pub bed: Bed,
    pub inverted: bool,
    pub aperture: i32,
    pub initial: u64,
    pub running: u64,
    pub movement: Movement,
}
impl Glass {
    pub fn new() -> Self {
        let mut bed = Bed::new(cells());
        for p in cells().filter(|p| (-16..0).contains(&p[2])) {
            bed.pour(p, FULL);
        }
        let mut g = Self {
            initial: bed.inventory(),
            bed,
            inverted: false,
            aperture: 2,
            running: 0,
            movement: Movement::default(),
        };
        g.set(g.aperture);
        g
    }

    pub fn set(&mut self, aperture: i32) {
        self.aperture = aperture;
        for x in -1..=1 {
            for y in -1..=1 {
                self.bed.gate([x, y, -1], x * x + y * y < aperture);
            }
        }
    }

    pub fn invert(&mut self) {
        self.inverted = !self.inverted;
        self.bed.flip();
        self.running = 0;
    }

    pub fn step(&mut self) {
        self.movement = self.bed.tick();
        if self.movement.fallen != 0 || self.movement.slid != 0 {
            self.running += 1;
        }
    }

    // Sample four radial profiles outside the falling jet. Only count
    // contiguous layers in contact with the flat part of the end cap.
    fn height(&self, x: i32, y: i32) -> f64 {
        let mut amount = 0;
        for offset in 0..HALF {
            let z = if self.inverted {
                -HALF + offset
            } else {
                HALF - 1 - offset
            };
            let q = self.bed.sample([x, y, z]).unwrap_or(0);
            amount += q;
            if q < FULL {
                break;
            }
        }
        f64::from(amount) / f64::from(FULL)
    }
    pub fn slope(&self) -> Option<f64> {
        let mut gradient = 0.;
        let mut samples = 0;
        for (x, y) in [(0, 1), (0, -1), (-1, 0), (1, 0)] {
            let start = self.height(2 * x, 2 * y);
            for r in (5..=9).rev() {
                let end = self.height(r * x, r * y);
                if end > 0. {
                    gradient += (start - end) / f64::from(r - 2);
                    samples += 1;
                    break;
                }
            }
        }
        (samples > 0).then(|| (gradient / f64::from(samples)).atan().to_degrees())
    }

    pub fn received(&self) -> u64 {
        self.bed
            .occupied()
            .filter(|(p, _)| (p[2] < 0) == self.inverted)
            .map(|(_, q)| u64::from(q))
            .sum()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversed_gauge_reads_each_direction_and_ignores_airborne_sand() {
        let mut g = Glass::new();
        assert_eq!(g.running, 0);
        assert_eq!(g.aperture, 2);
        assert!((radius(HALF - 1) - 10.32).abs() < 0.001);
        assert_eq!(radius(-HALF), radius(HALF - 1));
        g.invert();
        assert_eq!(g.slope(), None);
        assert_eq!(g.height(R, R), 0.);
        for (x, y) in [(0, 1), (0, -1), (-1, 0), (1, 0)] {
            let low = [x * 5, y * 5, -HALF];
            g.bed.pour(low, FULL / 2);
            for h in 0..2 {
                g.bed.pour([x * 2, y * 2, -HALF + h], FULL);
            }
            assert!((g.slope().unwrap() - 0.5_f64.atan().to_degrees()).abs() < 1e-6);
            g.bed.take(low, FULL);
            assert_eq!(g.slope(), None);
        }
    }

    #[test]
    fn timer_counts_free_fall_before_the_first_slide() {
        let mut g = Glass::new();
        g.invert();
        g.step();
        assert!(g.movement.fallen > 0);
        assert_eq!(g.movement.slid, 0);
        assert_eq!(g.running, 1);
    }

    #[test]
    fn widening_the_bore_speeds_up_discharge_and_closing_it_stops_it() {
        let mut glass = Glass::new();
        let initial = glass.bed.inventory();
        let mut last = 0;
        for aperture in 0..=3 {
            glass.set(aperture);
            for _ in 0..100 {
                glass.step();
            }
            assert_eq!(glass.bed.inventory(), initial);
            if aperture == 0 {
                assert_eq!(glass.received(), 0);
            } else {
                assert!(glass.received() > last);
            }
            last = glass.received();
            glass = Glass::new();
        }
        glass.step();
        glass.set(0);
        let caught = glass.received();
        assert!(caught > 0);
        for _ in 0..60 {
            glass.step();
        }
        assert_eq!(glass.received(), caught);
    }
    #[test]
    fn a_hundred_midstream_inversions_preserve_every_quantum() {
        let mut glass = Glass::new();
        let initial = glass.bed.inventory();
        for n in 0..100 {
            glass.set(1 + n % 3);
            for _ in 0..7 {
                glass.step();
            }
            let catch = glass.received();
            glass.invert();
            assert_eq!(catch + glass.received(), initial);
            assert_eq!(
                glass.bed.occupied().map(|(_, q)| u64::from(q)).sum::<u64>(),
                initial
            );
        }
    }

    #[test]
    fn the_jet_stays_free_above_the_heap() {
        let mut glass = Glass::new();
        for _ in 0..300 {
            glass.step();
        }
        // At a quarter fill the pile is well below the waist. The falling jet
        // should not turn into a packed pillar growing up from the landing site.
        let mut packed = 0;
        for z in (0..HALF).rev() {
            if glass.bed.sample([0, 0, z]) != Some(FULL) {
                break;
            }
            packed += 1;
        }
        assert!(packed < HALF / 2, "{packed} packed layers");
    }

    #[test]
    fn three_bores_drain_to_a_stable_cone_and_the_timer_stops() {
        let mut previous = u64::MAX;
        for bore in 1..=3 {
            let mut g = Glass::new();
            assert_eq!(g.slope(), None);
            g.set(bore);
            for _ in 0..5100 {
                g.step();
                if g.bed.is_sleeping() {
                    break;
                }
            }
            let angle = g.slope().expect("measurable heap");
            eprintln!(
                "bore {bore} settled in {} ticks with slope {angle:.1} deg, {} quanta remaining",
                g.running,
                g.initial - g.received()
            );
            assert!((18.0..=37.0).contains(&angle));
            assert_eq!(g.initial, g.received());
            assert!(g.bed.is_sleeping());
            assert!(g.running < previous);
            previous = g.running;
            g.step();
            assert_eq!(g.running, previous);
            g.invert();
            assert_eq!(g.running, 0);
            assert_eq!(g.received(), 0);
        }
    }
}
