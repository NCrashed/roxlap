use super::fall::{Falls, falling};
use super::thermal::exchange;
use super::{BTreeSet, FlowStats, FluidPage, FluidWorld, Pos, STRIDE, flux};

impl FluidPage {
    // Words cover 16 × 4 × 1 cells. Filter by parity before iterating set bits.
    fn internal<const DRAFT: bool>(
        &mut self,
        axis: usize,
        parity: usize,
        falls: &Falls,
        stats: &mut FlowStats,
        visit: &mut impl FnMut(Pos, Pos, u32),
    ) {
        let Some(cells) = self.cells.as_mut() else {
            return;
        };
        let mask = falls.page(self.key);
        let stride = STRIDE[axis];
        for (row, &open) in self.open.iter().enumerate() {
            let mut bits = open & batch_mask(axis, parity, row);
            while bits != 0 {
                let i = row * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let j = i + stride;
                if !open_pair(&self.open, self.gates.as_deref(), axis, i, j) {
                    continue;
                }
                stats.faces += 1;
                let before = (cells[i], cells[j]);
                let pair = contact::<DRAFT>(before, axis, |donor| {
                    mask.is_some_and(|bits| falling(bits, [i, j][donor]))
                });
                let thermal = self.heat.as_mut().is_some_and(|heat| {
                    let old = [heat[i], heat[j]];
                    let next = exchange(before, pair, old);
                    [heat[i], heat[j]] = next;
                    next != old
                });
                if pair != before || thermal {
                    report(self.key, i, axis, cells[i].water, pair.0.water, visit);
                    (cells[i], cells[j]) = pair;
                    self.quiet = 0;
                    stats.changed += 1;
                }
            }
        }
    }
}

fn contact<const DRAFT: bool>(
    (a, b): (super::Fill, super::Fill),
    axis: usize,
    free: impl FnOnce(usize) -> bool,
) -> (super::Fill, super::Fill) {
    if axis != 2 && a.water.abs_diff(b.water) > 1 && free(usize::from(b.water > a.water)) {
        flux::tracers::<DRAFT>(a, b, false)
    } else {
        flux::pair::<DRAFT>(a, b, axis == 2)
    }
}

fn open_pair(open: &[u64], gates: Option<&[u8]>, axis: usize, i: usize, j: usize) -> bool {
    if i / STRIDE[axis] % 16 == 15 || open[j / 64] & (1 << (j % 64)) == 0 {
        return false;
    }
    gates.is_none_or(|g| (g[i] & (1 << axis)) | ((g[i] | g[j]) & super::displacement::SOLID) == 0)
}

impl FluidWorld {
    /// Advance one complete fixed tick. Six globally coloured face batches
    /// precede pressure. A changed page must see two quiet ticks to sleep.
    pub fn tick(&mut self) -> FlowStats {
        self.tick_with_flow(|_, _, _| {})
    }

    /// Advance like [`Self::tick`] and observe each nonzero local water
    /// transfer as `(source, destination, quanta)` in sweep order. Useful
    /// for flow meters, wheels and spray. The callback runs synchronously.
    /// Authored pressure pipes, gas and external edits are excluded.
    pub fn tick_with_flow(&mut self, mut visit: impl FnMut(Pos, Pos, u32)) -> FlowStats {
        self.run(&mut visit, &mut || {}, None)
    }

    /// Advance one tick and meter horizontal pressure flow through
    /// registered networks. Each crossing calls `visit(from,to,quanta)`.
    /// Sum reports per face, as a parcel can cross several faces.
    /// Local sweeps and legacy two-port pipes are excluded.
    pub fn tick_with_pressure(&mut self, mut visit: impl FnMut(Pos, Pos, u32)) -> FlowStats {
        self.run(&mut |_, _, _| {}, &mut || {}, Some(&mut visit))
    }

    // The worker can park with the cursor on its own stack. Both synchronous
    // and sliced stepping execute exactly the same ordered transfers.
    pub(super) fn run(
        &mut self,
        visit: &mut impl FnMut(Pos, Pos, u32),
        work: &mut impl FnMut(),
        pressure: Option<&mut dyn FnMut(Pos, Pos, u32)>,
    ) -> FlowStats {
        self.sweep::<false>(visit, work, pressure)
    }

    pub(super) fn sweep<const DRAFT: bool>(
        &mut self,
        visit: &mut impl FnMut(Pos, Pos, u32),
        work: &mut impl FnMut(),
        pressure: Option<&mut dyn FnMut(Pos, Pos, u32)>,
    ) -> FlowStats {
        let mut stats = FlowStats::default();
        let first = self.tick as usize & 1;
        self.tick = self.tick.wrapping_add(1);
        if self.awake.is_empty() {
            return stats;
        }
        for key in &self.awake {
            work();
            self.pages.get_mut(key).unwrap().quiet += 1;
        }
        let mut networks = std::mem::take(&mut self.networks);
        let mut local = super::network::Ledger::new(pressure);
        if networks.is_empty() {
            self.local::<DRAFT>(first, &mut stats, visit, work);
        } else {
            self.local::<DRAFT>(
                first,
                &mut stats,
                &mut |a, b, n| {
                    visit(a, b, n);
                    for net in &networks {
                        net.record(&mut local, a, b, n);
                    }
                },
                work,
            );
        }
        for net in &mut networks {
            stats.pressure += net.solve(self, &mut local, work);
        }
        self.networks = networks;
        let pipes = std::mem::take(&mut self.pipes);
        for path in &pipes {
            work();
            stats.pressure += self.balance(path);
        }
        self.pipes = pipes;
        self.awake.retain(|key| {
            work();
            self.pages[key].quiet < 2
        });
        stats
    }

    fn local<const DRAFT: bool>(
        &mut self,
        first: usize,
        stats: &mut FlowStats,
        visit: &mut impl FnMut(Pos, Pos, u32),
        work: &mut impl FnMut(),
    ) {
        let mut falls = Falls::default();
        for axis in [2, first, 1 - first] {
            if self.free_fall && axis == first {
                falls.survey(self, work);
            }
            for parity in [first, 1 - first] {
                for key in &self.awake {
                    work();
                    let before = stats.changed;
                    self.pages
                        .get_mut(key)
                        .unwrap()
                        .internal::<DRAFT>(axis, parity, &falls, stats, visit);
                    if before != stats.changed
                        && let Some(dirty) = &mut self.dirty
                    {
                        dirty.insert(*key);
                    }
                }
                if parity == 1 {
                    self.seams::<DRAFT>(axis, &falls, stats, visit, work);
                }
            }
        }
    }

    fn seams<const DRAFT: bool>(
        &mut self,
        axis: usize,
        falls: &Falls,
        stats: &mut FlowStats,
        visit: &mut impl FnMut(Pos, Pos, u32),
        work: &mut impl FnMut(),
    ) {
        let mut borders = BTreeSet::new();
        for &key in &self.awake {
            work();
            for offset in [-1, 1] {
                let mut other = key;
                other[axis] += offset;
                if self.pages.contains_key(&other) {
                    borders.insert((key.min(other), key.max(other)));
                }
            }
        }
        for (left, right) in borders {
            work();
            self.border::<DRAFT>(left, right, axis, falls, stats, visit);
        }
    }

    fn border<const DRAFT: bool>(
        &mut self,
        left: Pos,
        right: Pos,
        axis: usize,
        falls: &Falls,
        stats: &mut FlowStats,
        visit: &mut impl FnMut(Pos, Pos, u32),
    ) {
        let stride = STRIDE[axis];
        let a = &self.pages[&left];
        let b = &self.pages[&right];
        let mut transfers = Vec::new();
        for n in 0..256 {
            let j = n % stride + n / stride * stride * 16;
            let i = j + 15 * stride;
            if a.contains(i) && b.contains(j) && a.permits(i, axis) {
                stats.faces += 1;
                let before = (a.get(i), b.get(j));
                let after = contact::<DRAFT>(before, axis, |donor| {
                    let (page, index) = [(a, i), (b, j)][donor];
                    falls.free(self, page, index)
                });
                let old = [a.sensible(i), b.sensible(j)];
                let heat = exchange(before, after, old);
                if after != before || heat != old {
                    report(left, i, axis, before.0.water, after.0.water, visit);
                    transfers.push((i, j, after, heat));
                }
            }
        }
        if transfers.is_empty() {
            return;
        }
        stats.changed += transfers.len();
        for (i, j, (first, second), [a, b]) in transfers {
            self.pages.get_mut(&left).unwrap().put_warm(i, first, a);
            self.pages.get_mut(&right).unwrap().put_warm(j, second, b);
        }
        self.wake(left);
        self.wake(right);
    }
}

// Only decode coordinates on the observer path. Both sweeps own the
// lower-coordinate endpoint, including when its neighbour is on a new page.
fn report(
    key: Pos,
    i: usize,
    axis: usize,
    before: u32,
    after: u32,
    visit: &mut impl FnMut(Pos, Pos, u32),
) {
    if before == after {
        return;
    }
    let lo = std::array::from_fn(|a| {
        key[a] * super::SIDE + (i / STRIDE[a] % super::SIDE as usize) as i32
    });
    let mut hi = lo;
    hi[axis] += 1;
    if before > after {
        visit(lo, hi, before - after);
    } else {
        visit(hi, lo, after - before);
    }
}

// The page edge is even, so every page starts on global parity zero.
fn batch_mask(axis: usize, parity: usize, row: usize) -> u64 {
    let even = match axis {
        0 => 0x5555_5555_5555_5555,
        1 => 0x0000_ffff_0000_ffff,
        _ if (row / 4) % 2 == 0 => u64::MAX,
        _ => 0,
    };
    if parity == 0 { even } else { !even }
}
