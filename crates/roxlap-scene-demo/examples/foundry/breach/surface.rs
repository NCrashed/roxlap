//! Project only changed pages to wet column runs, then join the surface
//! across page boundaries. The window receives an immutable complete sheet.
use super::layout::{DIMS, FRONT, SIZE, origin};
use super::{WaterJet, pressure};
use roxlap_fluids::flow::{FULL, FluidPage, Pos, SIDE};
use roxlap_render::{DynSpriteTransform as Pose, SceneRenderer};
use roxlap_scene_demo::pond::{FLOOR, MIN, Patch, Pond, wet_runs};
use roxlap_scene_demo::pool::Pool;
use std::collections::BTreeMap;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub total: u64,
    pub released: u64,
    pub floor: u64,
    pub airborne: u64,
}

#[derive(Default, Debug, PartialEq)]
pub struct Surface {
    pub state: State,
    runs: Vec<(Pos, f32)>,
    jets: Vec<Jet>,
    flight: Vec<WaterJet>,
    tick: u64,
}
pub(super) type Page = Surface;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Jet {
    foot: Pos,
    layers: usize,
    amount: f32,
}
impl Jet {
    // Stretch a falling packet over one more open cell, matching the
    // gravity step. Keep its volume by reducing the cross section.
    fn pose(self) -> Pose {
        let [x, y, z] = origin(self.foot);
        let length = self.layers as f32 + 1.;
        let width = (self.amount / length).sqrt() * SCALE;
        Pose {
            pos: [
                x as f32 + SCALE * 0.5,
                y as f32 + SCALE * 0.5,
                z as f32 + (2. - 0.5 * length) * SCALE,
            ],
            right: [width, 0., 0.],
            up: [0., width, 0.],
            forward: [0., 0., length * SCALE],
        }
    }
}

pub(super) fn project(page: &FluidPage) -> Page {
    let [x0, y0, _] = page.key().map(|n| n * SIDE);
    let mut surface = Surface::default();
    for x in x0..(x0 + SIDE).min(DIMS[0]) {
        for y in y0..(y0 + SIDE).min(DIMS[1]) {
            let column: [u32; DIMS[2] as usize] = std::array::from_fn(|i| {
                page.sample([x, y, DIMS[2] - 1 - i as i32])
                    .unwrap_or_default()
                    .water
            });
            let total = u64::from(column.iter().sum::<u32>());
            surface.state.total += total;
            if x < FRONT {
                surface.state.released += total;
                surface.state.floor += u64::from(column[0]);
            }
            wet_runs(&column, 1, |i, sum| {
                let p = [x, y, DIMS[2] - 1 - i as i32];
                let amount = sum as f32 / FULL as f32;
                if i > 0 && page.sample([x, y, p[2] + 1]).is_some() {
                    let layers = column[i..].iter().take_while(|&&n| n > 0).count();
                    surface.jets.push(Jet {
                        foot: p,
                        layers,
                        amount,
                    });
                } else {
                    surface.runs.push((p, amount));
                }
            });
        }
    }
    surface
}

impl Surface {
    pub(super) fn collect(pages: &BTreeMap<Pos, Page>, flight: Vec<WaterJet>, tick: u64) -> Self {
        let mut s = Self {
            tick: if flight.is_empty() { 0 } else { tick },
            flight,
            ..Self::default()
        };
        for jet in &s.flight {
            let n = u64::from(jet.water());
            s.state.airborne += n;
            s.state.total += n;
            if jet.segment()[1][0] < f64::from(FRONT) {
                s.state.released += n;
            }
        }
        for p in pages.values() {
            s.state.total += p.state.total;
            s.state.released += p.state.released;
            s.state.floor += p.state.floor;
            s.runs.extend_from_slice(&p.runs);
            s.jets.extend_from_slice(&p.jets);
        }
        s
    }
}

const WIDTH: usize = DIMS[0] as usize + 2;
const ROWS: usize = DIMS[1] as usize + 2;
const SCALE: f32 = SIZE as f32;
fn index([x, y, z]: Pos) -> usize {
    ((z as usize * ROWS) + (y + 1) as usize) * WIDTH + (x + 1) as usize
}

pub struct WaterView {
    pond: Pond,
    jets: Pool,
    depth: Vec<f32>,
}
impl WaterView {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            pond: Pond::new(r),
            jets: Pool::medium(r, 0x64_df_ff, 7, 126),
            depth: vec![0.; WIDTH * ROWS * DIMS[2] as usize],
        }
    }
    fn corner(&self, [x, y, z]: Pos, dx: i32, dy: i32) -> f32 {
        let mut n = 0.;
        let mut sum = 0.;
        for u in [x, x + dx] {
            for v in [y, y + dy] {
                let d = self.depth[index([u, v, z])];
                if d >= MIN {
                    sum += d;
                    n += 1.;
                }
            }
        }
        SCALE * sum / n
    }
    fn streams(&mut self, r: &mut SceneRenderer, s: &Surface) {
        for jet in &s.flight {
            let Some(pose) = pressure::pose(jet) else {
                continue;
            };
            self.jets.put(r, pose, 248);
            let [x, y, _] = jet.segment()[1].map(|v| v.floor() as i32);
            let bottom = DIMS[2] - 1;
            let h = self.depth[index([x, y, bottom])];
            if h >= MIN {
                let level = origin([x, y, bottom])[2] as f32 + SCALE * (1. - h);
                pressure::foam(&mut self.pond.foam, r, pose, level, s.tick);
            }
        }
    }

    pub fn draw(&mut self, r: &mut SceneRenderer, s: &Surface) {
        self.depth.fill(0.);
        for &(p, h) in &s.runs {
            self.depth[index(p)] = h;
        }
        for &(p, h) in &s.runs {
            if h < MIN {
                continue;
            }
            let [x, y, z] = origin(p);
            let d = SCALE * 0.5;
            // A chip or a narrow ledge can seal a whole coarse cell.
            // A film here must not look like a solid shelf in mid-air.
            if p[2] < DIMS[2] - 1 && h < 1. {
                let height = SCALE * h;
                let film = Pose {
                    pos: [x as f32 + d, y as f32 + d, (z + SIZE) as f32 - 0.5 * height],
                    right: [SCALE, 0., 0.],
                    up: [0., SCALE, 0.],
                    forward: [0., 0., height],
                };
                self.jets.put(r, film, 204);
                continue;
            }
            let center = [x as f32 + d, y as f32 + d, (FLOOR - z - SIZE) as f32];
            let corners = [-1, 1].map(|dy| [-1, 1].map(|dx| self.corner(p, dx, dy)));
            let patch = Patch::from_corners(center, SCALE, corners);
            let phase = (x * 31 + y * 73 + x * y * 7).rem_euclid(127) as f32 * 0.049;
            let shine = ((phase.cos() - 0.94) * 14.).max(0.);
            self.pond.draw(r, &patch, shine);
        }
        for &jet in &s.jets {
            if jet.amount >= MIN {
                let xf = jet.pose();
                let alpha = (64. + 165. * (xf.right[0] / SCALE).sqrt()) as u8;
                self.jets.put(r, xf, alpha);
            }
        }
        self.streams(r, s);
        self.jets.finish(r);
        self.pond.finish(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_fluids::flow::{FluidWorld, Species};
    #[test]
    fn airborne_layers_make_a_jet_and_only_the_floor_gets_a_skin() {
        let mut w = FluidWorld::default();
        for z in 0..10 {
            w.set_open([5, 4, z], true);
        }
        w.add([5, 4, 3], Species::Water, FULL / 8);
        w.add([5, 4, 9], Species::Water, FULL / 2);
        let s = project(&w.evict([5, 4, 9]).unwrap());
        assert_eq!(s.runs, vec![([5, 4, 9], 0.5)]);
        assert_eq!(s.jets.len(), 1);
        let drop = s.jets[0].pose();
        assert_eq!(
            drop.right[0] * drop.up[1] * drop.forward[2],
            SCALE.powi(3) / 8.
        );
        assert_eq!(s.state.total, u64::from(FULL * 5 / 8));
    }
}
