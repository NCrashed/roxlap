//! Project only changed pages to wet column runs, then join the surface
//! across page boundaries. The window receives an immutable complete sheet.
use super::layout::{COURT_FLOOR, END, FRONT, SIZE, START, origin};
use super::{CutWater, WaterJet, pressure};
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
    pub(super) wet: Vec<CutWater>,
    runs: Vec<(Pos, f32)>,
    skin: Vec<(Pos, f32)>,
    rim: BTreeMap<[i32; 2], f32>,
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
    for x in x0.max(START[0])..(x0 + SIDE).min(END[0]) {
        for y in y0.max(START[1])..(y0 + SIDE).min(END[1]) {
            if page.key()[2] < 0 {
                let p = [x, y, -1];
                let n = page.sample(p).unwrap_or_default().water;
                if n != 0 && super::layout::inside(p) {
                    surface.state.total += u64::from(n);
                    surface.rim.insert([x, y], n as f32 / FULL as f32);
                }
                continue;
            }
            let column: [u32; END[2] as usize] = std::array::from_fn(|i| {
                page.sample([x, y, END[2] - 1 - i as i32])
                    .unwrap_or_default()
                    .water
            });
            let total = u64::from(column.iter().sum::<u32>());
            surface.state.total += total;
            if x < FRONT {
                surface.state.released += total;
                surface.state.floor += u64::from(column[(END[2] - 1 - COURT_FLOOR) as usize]);
            }
            wet_runs(&column, 1, |i, sum| {
                let p = [x, y, END[2] - 1 - i as i32];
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
    pub(super) fn add_cuts(&mut self, wet: Vec<CutWater>) {
        for v in &wet {
            self.state.total += u64::from(v.water);
            if v.voxel[0] < FRONT * SIZE {
                self.state.released += u64::from(v.water);
            }
        }
        self.wet = wet;
    }

    pub(super) fn has_jets(&self) -> bool {
        !self.flight.is_empty()
    }

    pub(super) fn refresh_field(
        &self,
        field: &mut super::Field,
        flow: &super::Flux,
        mask: &super::Cells,
    ) -> Vec<(Pos, f32)> {
        field.refresh(&self.runs, &self.flight, flow);
        field.support(mask)
    }

    pub(super) fn prepare(
        &mut self,
        field: &mut super::Field,
        flow: &super::Flux,
        mask: &super::Cells,
    ) {
        self.skin = self.refresh_field(field, flow, mask);
        if !self.skin.is_empty() {
            self.skin.extend_from_slice(&self.runs);
            join_skin(&mut self.skin);
        }
    }

    pub(super) fn sheet(&self) -> &[(Pos, f32)] {
        if self.skin.is_empty() {
            &self.runs
        } else {
            &self.skin
        }
    }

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
            s.rim.extend(&p.rim);
            s.runs.extend_from_slice(&p.runs);
            s.jets.extend_from_slice(&p.jets);
        }
        s.join_rim();
        s
    }

    fn join_rim(&mut self) {
        if self.rim.is_empty() {
            return;
        }
        // Merge across the seam only when the water reaches layer zero.
        for &mut ([x, y, z], ref mut depth) in &mut self.runs {
            if *depth > z as f32
                && let Some(top) = self.rim.remove(&[x, y])
            {
                *depth += top;
            }
        }
        for ([x, y], depth) in std::mem::take(&mut self.rim) {
            self.runs.push(([x, y, -1], depth));
        }
    }
}

// Only the displayed water occupies the rounded edges of moving solids.
// Keep the highest measured surface and the lowest bed of touching spans.
// A whole empty layer still separates pools, including under a bridge.
fn join_skin(runs: &mut Vec<(Pos, f32)>) {
    runs.sort_unstable_by_key(|&([x, y, z], _)| (x, y, -z));
    runs.dedup_by(|(p, depth), (bed, height)| {
        let steps = (bed[2] - p[2]) as f32;
        if bed[..2] != p[..2] || steps >= *height + 1. {
            return false;
        }
        *height = height.max(steps + *depth);
        true
    });
}

const WIDTH: usize = (END[0] - START[0]) as usize + 2;
const ROWS: usize = (END[1] - START[1]) as usize + 2;
const SCALE: f32 = SIZE as f32;
fn index([x, y, z]: Pos) -> usize {
    (((z + 1) as usize * ROWS) + (y - START[1] + 1) as usize) * WIDTH + (x - START[0] + 1) as usize
}

// Average neighbouring tops relative to the same floor once a pit
// fills to the rim. Keep the actual foot for the submerged geometry.
fn datum([x, y, z]: Pos, depth: f32) -> (Pos, f32) {
    let extra = (z - COURT_FLOOR) as f32;
    if extra > 0. && depth - extra >= MIN {
        ([x, y, COURT_FLOOR], depth - extra)
    } else {
        ([x, y, z], depth)
    }
}

fn cut_pose(v: CutWater) -> Pose {
    let h = v.water as f32 / (FULL / 64) as f32;
    let [x, y, z] = origin([0; 3]);
    let [u, b, c] = v.voxel;
    Pose {
        pos: [
            (x + u) as f32 + 0.5,
            (y + b) as f32 + 0.5,
            (z + c + 1) as f32 - 0.5 * h,
        ],
        right: [1., 0., 0.],
        up: [0., 1., 0.],
        forward: [0., 0., h],
    }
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
            depth: vec![0.; WIDTH * ROWS * (END[2] + 1) as usize],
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
    fn receiving_level(&self, x: i32, y: i32) -> Option<f32> {
        (COURT_FLOOR..END[2]).find_map(|z| {
            let at = [x, y, z];
            let h = self.depth[index(at)];
            (h >= MIN).then(|| origin(at)[2] as f32 + SCALE * (1. - h))
        })
    }

    fn streams(&mut self, r: &mut SceneRenderer, s: &Surface) {
        for &jet in &s.jets {
            if jet.amount >= MIN {
                let xf = jet.pose();
                let alpha = (64. + 165. * (xf.right[0] / SCALE).sqrt()) as u8;
                self.jets.put(r, xf, alpha);
            }
        }
        for &v in &s.wet {
            self.jets.put(r, cut_pose(v), 230);
        }
        for jet in &s.flight {
            let Some(pose) = pressure::pose(jet) else {
                continue;
            };
            self.jets.put(r, pose, 248);
            let [x, y, _] = jet.segment()[1].map(|v| v.floor() as i32);
            if let Some(level) = self.receiving_level(x, y) {
                pressure::foam(&mut self.pond.foam, r, pose, level, s.tick);
            }
        }
    }

    pub fn draw(&mut self, r: &mut SceneRenderer, s: &Surface) {
        self.depth.fill(0.);
        for &(p, h) in s.sheet() {
            let (at, depth) = datum(p, h);
            self.depth[index(at)] = depth;
        }
        for &(p, h) in s.sheet() {
            if h < MIN {
                continue;
            }
            let [x, y, z] = origin(p);
            let d = SCALE * 0.5;
            // A chip or a narrow ledge can seal a whole coarse cell.
            // A film here must not look like a solid shelf in mid-air.
            if p[2] < COURT_FLOOR && h < 1. {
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
            let (at, _) = datum(p, h);
            let extra = SCALE * (p[2] - at[2]) as f32;
            let corners = [-1, 1].map(|dy| [-1, 1].map(|dx| extra + self.corner(at, dx, dy)));
            let patch = Patch::from_corners(center, SCALE, corners);
            let phase = (x * 31 + y * 73 + x * y * 7).rem_euclid(127) as f32 * 0.049;
            let shine = ((phase.cos() - 0.94) * 14.).max(0.);
            self.pond.draw(r, &patch, shine);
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
    fn cut_water_rests_on_the_bottom_of_its_exact_voxel() {
        let v = CutWater {
            voxel: [69, 65, 21],
            water: 256,
            heat: 0,
        };
        let pose = cut_pose(v);
        assert_eq!(pose.pos, [-65.5, 7.5, 141.875]);
        assert_eq!(pose.right, [1., 0., 0.]);
        assert_eq!(pose.up, [0., 1., 0.]);
        assert_eq!(pose.forward, [0., 0., 0.25]);
    }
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

    #[test]
    fn filling_a_hole_joins_the_pool_only_when_the_water_reaches_the_paving() {
        let p = [-3, -4, 12];
        assert_eq!(datum(p, 0.8), (p, 0.8));
        assert_eq!(datum(p, 3.), (p, 3.));
        assert_eq!(datum(p, 3.75), ([-3, -4, 9], 0.75));
        assert_eq!(datum([-2, -4, 9], 0.75), ([-2, -4, 9], 0.75));
        assert_eq!(datum([18, 7, 5], 5.), ([18, 7, 5], 5.));
    }

    #[test]
    fn narrow_pits_beyond_the_old_boundary_are_projected_at_their_actual_depth() {
        let mut w = FluidWorld::default();
        for [x, y, z] in [START, [END[0] - 1, END[1] - 1, 0]] {
            let at = [x, y, END[2] - 1];
            w.set_open(at, true);
            w.add(at, Species::Water, FULL / 4);
            let surface = project(&w.evict(at).unwrap());
            assert_eq!(surface.runs, vec![(at, 0.25)]);
            assert_eq!(surface.state.total, u64::from(FULL / 4));
            assert_eq!(surface.state.floor, 0);
            assert!(index([x - 1, y - 1, z]) < index(at));
            assert!(index([x + 1, y + 1, at[2]]) < WIDTH * ROWS * (END[2] + 1) as usize);
        }
    }

    #[test]
    fn projection_clips_boundary_pages_and_padding_cannot_alias_a_neighbour() {
        let mut w = FluidWorld::default();
        for p in [[-6, -5, 9], [-7, -5, 9], [-6, -6, 9]] {
            w.set_open(p, true);
            w.add(p, Species::Water, FULL);
        }
        let page = project(&w.evict([-6, -5, 9]).unwrap());
        assert_eq!(page.runs, vec![([-6, -5, 9], 1.)]);
        w.set_open([26, 0, 9], true);
        w.add([26, 0, 9], Species::Water, FULL);
        assert_eq!(project(&w.evict([26, 0, 9]).unwrap()).state.total, 0);
        let mut indices = vec![false; WIDTH * ROWS * (END[2] + 1) as usize];
        for x in START[0] - 1..=END[0] {
            for y in START[1] - 1..=END[1] {
                for z in -1..END[2] {
                    let slot = &mut indices[index([x, y, z])];
                    assert!(!*slot);
                    *slot = true;
                }
            }
        }
        assert!(indices.into_iter().all(|filled| filled));
    }
}

#[test]
fn skin_keeps_a_whole_dry_layer_between_stacked_pools() {
    let mut runs = vec![
        ([1, 1, 7], 0.25),
        ([1, 1, 9], 1.),
        ([1, 1, 6], 0.75),
        ([1, 2, 6], 0.5),
    ];
    join_skin(&mut runs);
    assert_eq!(
        runs,
        vec![([1, 1, 9], 1.), ([1, 1, 7], 1.75), ([1, 2, 6], 0.5)]
    );
}
