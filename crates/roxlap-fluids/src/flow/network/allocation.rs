//! Reserve all routes against the same snapshot. A surface can give or
//! receive in a tick, but incoming water cannot be spent a second time.
use super::{BTreeMap, FluidWorld, Ledger, Pos};
use crate::flow::{
    FULL,
    pipe::{allowance, rise},
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::flow) struct Face(Pos, Pos);
impl Face {
    pub(super) fn new(a: Pos, b: Pos) -> Self {
        Self(a.min(b), a.max(b))
    }
}

struct Offer<'a> {
    path: &'a [Pos],
    source: Pos,
    target: Pos,
    room: u32,
    gap: u64,
    limit: u32,
    faces: Vec<Face>,
}

#[derive(Default)]
pub(super) struct Plan<'a> {
    offers: Vec<Offer<'a>>,
}

fn surface(w: &FluidWorld, path: &[Pos]) -> (Pos, Pos, u64, u64) {
    let a = path[0];
    let b = *path.last().unwrap();
    let high = w.head(a);
    let low = w.head(b);
    if low > high {
        (b, a, low, high)
    } else {
        (a, b, high, low)
    }
}

fn riser(base: Pos, n: u64) -> impl Iterator<Item = Face> {
    (0..n).map(move |h| Face::new(rise(base, h), rise(base, h + 1)))
}

// At most half a cell can arrive in one tick. A partial free surface
// can therefore expose just one more face above the current layer.
fn intake(w: &FluidWorld, target: Pos, down: u64, local: &BTreeMap<Face, u32>) -> u32 {
    let at = rise(target, down);
    if !w.connected(rise(target, down - 1), at) {
        return 0;
    }
    let f = w.sample(at).unwrap();
    let room = f.free();
    if room >= FULL / 2 || f.water + room != FULL {
        return room;
    }
    let Some(z) = at[2].checked_sub(1) else {
        return room;
    };
    let above = [at[0], at[1], z];
    if !w.connected(at, above) {
        return room;
    }
    let used = local.get(&Face::new(at, above)).copied().unwrap_or(0);
    room + w
        .sample(above)
        .unwrap()
        .free()
        .min((FULL / 2).saturating_sub(used))
}

impl<'a> Plan<'a> {
    pub fn offer(&mut self, w: &FluidWorld, path: &'a [Pos], local: &BTreeMap<Face, u32>) {
        let (source, target, high, low) = surface(w, path);
        let gap = high - low;
        if gap < 2 {
            return;
        }
        let up = high.div_ceil(u64::from(FULL));
        let down = low / u64::from(FULL) + 1;
        let room = intake(w, target, down, local);
        if room == 0 {
            return;
        }
        let faces = faces(path, source, up, target, down);
        let limit = capacity(&faces, local, gap);
        if limit > 0 {
            self.offers.push(Offer {
                path,
                source,
                target,
                room,
                gap,
                limit,
                faces,
            });
        }
    }

    pub fn commit(
        mut self,
        w: &mut FluidWorld,
        ledger: &mut Ledger<'_>,
        work: &mut impl FnMut(),
    ) -> u64 {
        let n = self.offers.len();
        if n == 0 {
            return 0;
        }
        self.offers.rotate_left((w.tick % n as u64) as usize);
        self.offers.sort_by_key(|a| std::cmp::Reverse(a.gap));
        let mut giving = BTreeSet::new();
        let mut receiving = BTreeSet::new();
        self.offers.retain(|a| {
            if giving.contains(&a.target) || receiving.contains(&a.source) {
                return false;
            }
            giving.insert(a.source);
            receiving.insert(a.target);
            true
        });
        let mut budget = BTreeMap::<Face, Share>::new();
        for a in &mut self.offers {
            work();
            for face in &a.faces {
                let left = (FULL / 2).saturating_sub(ledger.local.get(face).copied().unwrap_or(0));
                budget.entry(*face).or_default().request(left);
            }
            for (p, available) in [(a.source, FULL / 2), (a.target, a.room)] {
                let key = Face(p, p);
                a.faces.push(key);
                budget
                    .entry(key)
                    .or_default()
                    .request(u64::from(available).min(a.gap / 2) as u32);
            }
        }
        let mut total = 0;
        for a in self.offers {
            work();
            let amount = a
                .faces
                .iter()
                .fold(a.limit, |q, f| q.min(budget[f].share()));
            let high = w.head(a.source);
            let low = w.head(a.target);
            let budgeted = u64::from(amount).min(high.saturating_sub(low) / 2);
            let n = w.send_layers(a.source, a.target, high, low, budgeted) as u32;
            for f in &a.faces {
                budget.get_mut(f).unwrap().take(n);
            }
            ledger.report(a.path, a.source, n);
            total += u64::from(n);
        }
        total
    }
}

#[derive(Default)]
struct Share {
    left: u32,
    users: u32,
}
impl Share {
    fn request(&mut self, n: u32) {
        self.left = self.left.max(n);
        self.users += 1;
    }
    fn share(&self) -> u32 {
        self.left.div_ceil(self.users)
    }
    fn take(&mut self, n: u32) {
        self.left -= n;
        self.users -= 1;
    }
}

fn faces(path: &[Pos], source: Pos, up: u64, target: Pos, down: u64) -> Vec<Face> {
    path.windows(2)
        .map(|p| Face::new(p[0], p[1]))
        .chain(riser(source, up))
        .chain(riser(target, down))
        .collect()
}

fn capacity(faces: &[Face], local: &BTreeMap<Face, u32>, gap: u64) -> u32 {
    let used = faces
        .iter()
        .filter_map(|k| local.get(k))
        .copied()
        .max()
        .unwrap_or(0);
    allowance(gap, faces.len() as u64, u64::from(used)) as u32
}

// The breadth-first frontier stops at a deficit until that very cell
// is full. Charge the donor riser too, including a partially drained base.
pub(super) fn prime(w: &mut FluidWorld, path: &[Pos], ledger: &mut Ledger<'_>) -> u32 {
    let source = path[0];
    let high = w.head(source);
    if high == 0 {
        return 0;
    }
    let to = *path.last().unwrap();
    let up = high.div_ceil(u64::from(FULL));
    let faces = faces(path, source, up, to, 0);
    let gap = high + u64::from(FULL - w.sample(to).unwrap().water);
    let q = capacity(&faces, &ledger.local, gap);
    let sent = w.draw_head(source, high, to, u64::from(q)) as u32;
    ledger.report(path, source, sent);
    for f in faces {
        *ledger.local.entry(f).or_default() += sent;
    }
    sent
}
