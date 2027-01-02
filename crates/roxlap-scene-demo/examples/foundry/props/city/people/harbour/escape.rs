//! One reverse search for the whole crowd. The central lanes lead up
//! the temple steps, the two outside lanes skirt the houses to the quay.
use super::{BED, COUNT, GROUND, motion};
use crate::props::city::plan::TEMPLE_STEPS;
use glam::{DVec2, DVec3, IVec2, IVec3};
use roxlap_scene::Grid;
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, f64::consts::PI};

const STRIDE: i32 = 4;
const ORIGIN: IVec2 = IVec2::new(-268, -112);
const WIDTH: i32 = 121;
const HEIGHT: i32 = 57;
const PACE: f64 = 0.58;
const AXES: [IVec2; 4] = [IVec2::X, IVec2::Y, IVec2::NEG_Y, IVec2::NEG_X];

fn index(p: IVec2) -> Option<usize> {
    ((0..WIDTH).contains(&p.x) && (0..HEIGHT).contains(&p.y))
        .then_some((p.y * WIDTH + p.x) as usize)
}
fn centre(p: IVec2) -> IVec2 {
    ORIGIN + p * STRIDE
}

// Dilate obstacles by the width of the shoulders. The shared field is
// built once from the terrain, and actual footing is read at each step.
fn clear(grid: &Grid, p: IVec2) -> bool {
    let at = p.extend(BED - TEMPLE_STEPS - 1);
    !grid.voxel_solid(at)
        && AXES
            .into_iter()
            .all(|d| !grid.voxel_solid(at + d.extend(0) * 4))
}

#[derive(Default)]
pub(super) struct Routes {
    next: Vec<Option<IVec2>>,
}

impl Routes {
    pub fn new(grid: &Grid) -> Self {
        Self::avoiding(grid, |_| false)
    }
    pub fn avoiding(grid: &Grid, blocked: impl Fn(DVec3) -> bool) -> Self {
        let open = |p: IVec2| clear(grid, p) && !blocked(p.as_dvec2().extend(GROUND));
        let n = (WIDTH * HEIGHT) as usize;
        let mut next = vec![None; n];
        let mut seen = vec![false; n];
        let mut queue = VecDeque::new();
        for y in 0..HEIGHT {
            let at = IVec2::new(
                if (ORIGIN.y + y * STRIDE).abs() <= 16 {
                    -196
                } else {
                    -264
                },
                ORIGIN.y + y * STRIDE,
            );
            let p = (at - ORIGIN) / STRIDE;
            let i = index(p).unwrap();
            if open(at) {
                next[i] = Some(p);
                seen[i] = true;
                queue.push_back(p);
            }
        }
        while let Some(p) = queue.pop_front() {
            for step in AXES {
                let from = p + step;
                let Some(i) = index(from) else { continue };
                if std::mem::replace(&mut seen[i], true) || !open(centre(from)) {
                    continue;
                }
                next[i] = Some(p);
                queue.push_back(from);
            }
        }
        Self { next }
    }

    fn direction(&self, at: DVec2) -> DVec2 {
        let here = ((at - ORIGIN.as_dvec2()) / f64::from(STRIDE))
            .round()
            .as_ivec2();
        // A walker can start between two nodes at the edge of a stall.
        // Steer to a reachable neighbour before following the shared path.
        let goal = std::iter::once(here)
            .chain(AXES.map(|d| here + d))
            .find_map(|p| {
                let next = self.next[index(p)?]?;
                Some(if p == here { next } else { p })
            });
        goal.map_or(DVec2::ZERO, |p| {
            (centre(p).as_dvec2() - at).clamp_length_max(PACE)
        })
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Flight {
    at: DVec3,
    last: DVec3,
    steps: u16,
    yaw: f64,
}

impl Flight {
    pub fn new(at: DVec3) -> Self {
        Self {
            at,
            last: at,
            steps: 0,
            yaw: PI,
        }
    }
    pub fn actor(&self, tick: u32, previous: bool) -> motion::Actor {
        let pos = if previous { self.last } else { self.at };
        let moving = self.at != self.last;
        let step = self.steps.saturating_sub(u16::from(previous && moving));
        let person = motion::standing(pos.x, pos.y, pos.z, self.yaw);
        motion::stride(
            person,
            f64::from(step) * PACE,
            if moving { 1.25 } else { 0. },
        )
        .alarmed(f64::from(tick) * 0.12)
    }
    pub fn advance(&mut self, grid: &Grid, routes: &Routes) {
        self.last = self.at;
        let walk = routes.direction(self.at.truncate());
        if walk == DVec2::ZERO {
            return;
        }
        let xy = self.at.truncate() + walk;
        let cell = xy.floor().as_ivec2();
        let top = cell.extend(BED - TEMPLE_STEPS - 1);
        if grid.voxel_solid(top) || grid.voxel_solid(top - IVec3::Z * 13) {
            return;
        }
        let z = (BED - TEMPLE_STEPS..=BED)
            .find(|&z| grid.voxel_solid(cell.extend(z)))
            .unwrap_or(BED);
        self.at = xy.extend(f64::from(z));
        self.yaw = walk.y.atan2(walk.x);
        self.steps = self.steps.saturating_add(1);
    }
    pub fn valid(&self) -> bool {
        self.yaw.is_finite()
            && [self.at, self.last].iter().all(|p| {
                (GROUND - f64::from(TEMPLE_STEPS)..=GROUND).contains(&p.z)
                    && p.x.abs() < 288.
                    && p.y.abs() < 192.
            })
    }
}

// Version 4 encoded a straight westward run by distance from the alarm.
#[derive(Serialize, Deserialize)]
pub(super) struct Straight {
    start: DVec3,
    steps: u16,
    stopped: bool,
}

pub(super) fn upgrade(old: [Option<Straight>; COUNT]) -> [Option<Flight>; COUNT] {
    old.map(|record| {
        record.map(|r| {
            let mut f = Flight::new(r.start - DVec3::X * (f64::from(r.steps) * PACE));
            f.steps = r.steps;
            if !r.stopped && r.steps > 0 {
                f.last.x += PACE;
            }
            f
        })
    })
}
