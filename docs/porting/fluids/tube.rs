//! A U with a horizontal bottom row (including corners), two 24-cell
//! vertical arms and one optional closed face. The path is known in advance.
use super::model::*;

const HEIGHT: u32 = 24;

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Gravity,
    Local,
    Linked,
}

pub struct Tube {
    cells: Vec<u32>,
    width: u32,
    open: bool,
    faces: Faces,
}

impl Tube {
    pub fn new(width: u32, left: u32, right: u32, open: bool) -> Self {
        assert!(width >= 3 && left <= HEIGHT && right <= HEIGHT);
        let faces = Faces::new([width, 1, HEIGHT + 1], |[x, _, z], axis| {
            if axis == 2 {
                x == 0 || x == width - 1
            } else {
                z == HEIGHT && (open || x != width / 2 - 1)
            }
        });
        let mut tube = Self {
            cells: vec![0; ((HEIGHT + 1) * width) as usize],
            width,
            open,
            faces,
        };
        tube.cells[(HEIGHT * width) as usize..].fill(FULL);
        for (x, level) in [(0, left), (width - 1, right)] {
            for h in 0..level {
                let i = tube.index(x, h);
                tube.cells[i] = FULL;
            }
        }
        tube
    }

    fn index(&self, x: u32, h: u32) -> usize {
        ((HEIGHT - 1 - h) * self.width + x) as usize
    }

    pub fn mass(&self) -> u64 {
        self.cells.iter().map(|&m| u64::from(m)).sum()
    }

    fn column(&self, x: u32) -> impl Iterator<Item = u32> + '_ {
        (0..HEIGHT).map(move |h| self.cells[self.index(x, h)])
    }

    // Equivalent filled height. A compressed column may contain several
    // almost-full cells, especially during the initial transient.
    pub fn levels(&self) -> [u32; 2] {
        [0, self.width - 1].map(|x| self.column(x).map(|m| m.min(FULL)).sum())
    }

    fn connected_height(&self, x: u32) -> u32 {
        let mut height = 0;
        for m in self.column(x) {
            height += m;
            if m < FULL {
                break;
            }
        }
        height
    }

    pub fn step(&mut self, mode: Mode, tick: usize) {
        let pair = match mode {
            Mode::Local => local,
            _ => gravity,
        };
        self.faces.step(&mut self.cells, tick, pair);
        if matches!(mode, Mode::Linked) {
            self.balance();
        }
    }

    fn balance(&mut self) {
        if !self.open {
            return;
        }
        let base = &self.cells[(HEIGHT * self.width) as usize..];
        if base.iter().any(|&m| m < FULL) {
            self.prime(0);
            self.prime(self.width - 1);
            return;
        }
        let [a, b] = [0, self.width - 1].map(|x| self.connected_height(x));
        let gap = a.abs_diff(b);
        if gap < 2 {
            return;
        }
        let (from, to) = if a > b {
            (0, self.width - 1)
        } else {
            (self.width - 1, 0)
        };
        let high = (a.max(b) - 1) / FULL;
        let low = a.min(b) / FULL;
        let i = self.index(from, high);
        let j = self.index(to, low);
        let length = self.width - 1 + (high + 1) + (low + 1);
        self.transfer(i, j, gap, length, 0);
    }

    // Consume a single flow budget per arm. Continue only through cells
    // we just filled, otherwise lateral levelling can starve the front.
    fn prime(&mut self, x: u32) {
        let head = self.connected_height(x);
        if head == 0 {
            return;
        }
        let high = (head - 1) / FULL;
        let i = self.index(x, high);
        let mut spent = 0;
        for d in 0..self.width {
            let j = (HEIGHT * self.width + x.abs_diff(d)) as usize;
            if self.cells[j] == FULL {
                continue;
            }
            let gap = head - spent + FULL - self.cells[j];
            spent += self.transfer(i, j, gap, high + 1 + d, spent);
            if self.cells[j] < FULL {
                break;
            }
        }
    }

    fn transfer(&mut self, i: usize, j: usize, gap: u32, length: u32, spent: u32) -> u32 {
        // Same flux across every edge, so all internal debits and credits
        // cancel. No through-flow past dry, closed or partly filled cells.
        let q = (8 * gap)
            .div_ceil(length)
            .min(FULL / 2)
            .saturating_sub(spent)
            .min(gap / 2)
            .min(self.cells[i])
            .min(FULL - self.cells[j]);
        self.cells[i] -= q;
        self.cells[j] += q;
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressible_columns_shorten_but_do_not_leak_through_a_closed_valve() {
        let mut tube = Tube::new(32, 17, 1, false);
        for tick in 0..300 {
            tube.step(Mode::Local, tick);
        }
        for half in 0..2 {
            let mass: u32 = tube
                .cells
                .as_chunks::<32>()
                .0
                .iter()
                .map(|row| row[16 * half..16 * half + 16].iter().sum::<u32>())
                .sum();
            assert_eq!(mass, (16 + [17, 1][half]) * FULL);
        }
    }

    #[test]
    fn pressure_fills_the_gap_before_it_can_reach_the_other_arm() {
        let mut tube = Tube::new(8, 17, 0, true);
        let start = (HEIGHT * 8) as usize;
        tube.cells[start + 3] = 0;
        tube.balance();
        assert_eq!(tube.levels(), [17 * FULL - FULL / 2, 0]);
        assert_eq!(tube.cells[start + 3], FULL / 2);
    }

    #[test]
    fn an_initially_empty_pipe_can_prime_itself() {
        let mut tube = Tube::new(8, 17, 0, true);
        tube.cells[(HEIGHT * 8) as usize..].fill(0);
        for tick in 0..300 {
            tube.step(Mode::Linked, tick);
        }
        assert_eq!(tube.mass(), 17 * u64::from(FULL));
        assert_eq!(tube.levels(), [9 * FULL / 2; 2]);
    }

    #[test]
    fn a_closed_face_allows_diffusion_only_on_its_own_side() {
        let mut tube = Tube::new(8, 0, 0, false);
        let start = (HEIGHT * 8) as usize;
        tube.cells[start..].fill(0);
        tube.cells[start] = FULL;
        for tick in 0..100 {
            tube.step(Mode::Gravity, tick);
        }
        assert!(tube.cells[start + 3] > 0);
        assert_eq!(tube.cells[start + 4], 0);
    }

    #[test]
    fn short_links_stop_at_equal_head_and_never_overfill_the_receiver() {
        let mut tube = Tube::new(3, 0, 0, true);
        let a = tube.index(0, 0);
        let b = tube.index(2, 0);
        tube.cells[a] = 100;
        tube.balance();
        assert_eq!(tube.levels(), [50, 50]);
        let mut tube = Tube::new(3, 10, 0, true);
        tube.cells[b] = FULL - 1;
        tube.balance();
        assert_eq!(tube.levels(), [10 * FULL - 1, FULL]);
    }

    #[test]
    fn priming_charges_the_shared_bore_for_water_used_at_the_corner() {
        let mut tube = Tube::new(128, 0, 1, true);
        let corner = tube.cells.len() - 1;
        tube.cells[corner] -= FULL / 32;
        tube.cells[corner - 79] = FULL / 2;
        let before = tube.mass();
        tube.balance();
        let budget = (8 * (FULL - FULL / 32 + FULL / 2)).div_ceil(80);
        assert_eq!(tube.cells[corner], FULL);
        assert_eq!(tube.cells[corner - 79], FULL / 2 + budget - FULL / 32);
        assert_eq!(tube.mass(), before);
    }
}
