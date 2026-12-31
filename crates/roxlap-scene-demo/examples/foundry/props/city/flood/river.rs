//! The street grid owns volume below the structures. Only transfers from
//! the surveyed openings may reduce the elevated stores.
use super::super::plan::{Design, TEMPLE_STEPS};
use super::{
    AREA, BED, BRANCH, City, DX, GRAVITY, INITIAL, LAKE, SITES, SIZE, SOUTH, TANK, TROUGH, WEST,
};
use glam::{DVec2, DVec3, IVec3};
use roxlap_fluids::surge::Floodplain;
use roxlap_scene::Grid;
use serde::{Deserialize, Serialize};
use std::io;

const DT: f64 = 1. / 30.;
const EAST: usize = SIZE[0] - 1;
const TANK_FLOOR: i32 = 88;
const PIPE_FLOOR: i32 = 78;

#[derive(Clone, Copy, Default)]
pub(super) struct Jet {
    pub y: i32,
    pub top: f64,
    pub bottom: f64,
    pub width: f64,
    pub speed: f64,
}

#[derive(Default)]
struct Survey {
    revision: Option<u64>,
    gates: Vec<(i32, i32, i32)>,
    walls: Vec<Wall>,
    bed: Vec<f64>,
    breaks: [Option<i32>; 2],
    holes: [Option<IVec3>; 2],
}

struct Wall {
    cell: [usize; 2],
    stone: IVec3,
    site: usize,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Water {
    pub street: Floodplain,
    pub lake: f64,
    pub tanks: [f64; 2],
    pub pipes: [f64; 2],
    pub sea: f64,
    pub discharge: f64,
    pub clock: u64,
    pub hits: u32,
    #[serde(skip)]
    survey: Survey,
    #[serde(skip)]
    pub jets: Vec<Jet>,
    #[serde(skip)]
    pub falls: Vec<(IVec3, f64)>,
}

pub(super) fn cell(x: i32, y: i32) -> [usize; 2] {
    [
        (x - WEST).div_euclid(DX) as usize,
        (y - SOUTH).div_euclid(DX) as usize,
    ]
}

fn inside([x, y]: [usize; 2]) -> bool {
    x < SIZE[0] && y < SIZE[1]
}

impl Survey {
    fn gates(&mut self, grid: &Grid) {
        self.gates.clear();
        // One-voxel straight sight lines across the whole headwall, including
        // the decorative front and the upstream skin. Merge vertical openings.
        for y in SOUTH..-SOUTH {
            let (key, local) = roxlap_scene::voxel_split(IVec3::new(219, y, 0));
            let mut wet = [true; 121];
            wet[120] = false;
            if let Some(chunk) = grid.chunk(key) {
                let row = (local.y * chunk.vsid + local.x) as usize;
                let mut runs = [0; 258];
                for x in (row..row + 17).rev() {
                    roxlap_formats::edit::expandrle(chunk.column_data(x), &mut runs);
                    for pair in runs.as_chunks::<2>().0 {
                        let lo = (pair[0] - 56).clamp(0, 120) as usize;
                        let hi = (pair[1] - 56).clamp(0, 120) as usize;
                        wet[lo..hi].fill(false);
                        if hi == 120 {
                            break;
                        }
                    }
                }
            }
            let mut start = None;
            for (offset, clear) in wet.into_iter().enumerate() {
                let z = offset as i32 + 56;
                if clear {
                    start.get_or_insert(z);
                } else if let Some(top) = start.take() {
                    self.gates.push((y, top, z));
                }
            }
        }
    }

    fn elevated(&mut self, grid: &Grid) {
        for (i, y) in BRANCH.into_iter().enumerate() {
            self.breaks[i] = (8..219)
                .rev()
                .find(|&x| clear(grid, IVec3::new(x, y, PIPE_FLOOR), IVec3::Z, 2));
            self.holes[i] = tank_hole(grid, y);
        }
    }

    // A raised floor stores water above its top course. Resample those
    // columns after cuts so the water can drop into a damaged stair.
    fn floors(&mut self, grid: &Grid) {
        self.bed.resize(SIZE[0] * SIZE[1], 0.);
        for p in SITES.iter().filter(|p| matches!(p.design, Design::Temple)) {
            let [a, b] = p.bounds();
            let [x0, y0] = cell(a.x, a.y);
            let [x1, y1] = cell(b.x, b.y);
            for j in y0..=y1 {
                for i in x0..=x1 {
                    let x = WEST + i as i32 * DX + DX / 2;
                    let y = SOUTH + j as i32 * DX + DX / 2;
                    let h = (1..=TEMPLE_STEPS)
                        .rev()
                        .find(|h| grid.voxel_solid(IVec3::new(x, y, BED - h)))
                        .unwrap_or(0);
                    self.bed[i + j * SIZE[0]] = f64::from(h);
                }
            }
        }
    }

    fn walls(&mut self, grid: &Grid, street: &mut Floodplain) {
        self.walls.clear();
        for (site, p) in SITES.iter().enumerate().skip(3) {
            let [a, b] = p.bounds();
            let [x0, y0] = cell(a.x, a.y);
            let [x1, y1] = cell(b.x, b.y);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let tile = [x, y];
                    let Some(stone) = bearing(grid, tile, site) else {
                        continue;
                    };
                    if street.wall(tile, true) {
                        self.walls.push(Wall {
                            cell: tile,
                            stone,
                            site,
                        });
                    }
                }
            }
        }
    }

    fn refresh(&mut self, grid: &Grid, street: &mut Floodplain) {
        if self.revision == Some(grid.mutation_counter()) {
            return;
        }
        self.revision = Some(grid.mutation_counter());
        self.gates(grid);
        self.elevated(grid);
        self.floors(grid);
        if self.walls.is_empty() {
            self.walls(grid, street);
            return;
        }
        // Destructive edits only remove masonry. Recheck a failed bearing
        // for other solid faces in the same hydraulic cell before opening it.
        self.walls.retain_mut(|w| {
            if grid.voxel_solid(w.stone) {
                return true;
            }
            if let Some(at) = bearing(grid, w.cell, w.site) {
                w.stone = at;
                return true;
            }
            street.wall(w.cell, false);
            false
        });
    }
}

fn bearing(grid: &Grid, [i, j]: [usize; 2], site: usize) -> Option<IVec3> {
    let plot = SITES[site];
    let [a, b] = plot.bounds();
    // A projecting plinth can clip both tiles of the central doorway.
    // Probe the shaft above the base and ignore the one-voxel tile rim.
    let (z, inset) = if matches!(plot.design, Design::Temple) {
        (BED - TEMPLE_STEPS - 4, 1)
    } else {
        (BED - 6, 0)
    };
    let x = WEST + DX * i as i32;
    let y = SOUTH + DX * j as i32;
    for u in ((x + inset).max(a.x)..=(x + DX - 1 - inset).min(b.x)).rev() {
        for v in ((y + inset).max(a.y)..=(y + DX - 1 - inset).min(b.y)).step_by(2) {
            let at = IVec3::new(u, v, z);
            if grid.voxel_solid(at) {
                return Some(at);
            }
        }
    }
    None
}

fn clear(grid: &Grid, p: IVec3, dir: IVec3, thickness: i32) -> bool {
    (0..thickness).all(|n| !grid.voxel_solid(p + dir * n))
}

fn tank_hole(grid: &Grid, y: i32) -> Option<IVec3> {
    for dx in -20..=20 {
        for dy in -20..=20 {
            let p = IVec3::new(-17 + dx, y + dy, TANK_FLOOR);
            if clear(grid, p, IVec3::Z, 4) {
                return Some(p);
            }
        }
    }
    for z in (70..88).rev() {
        for i in -20..=20 {
            for (dx, dy) in [(21, i), (-21, i), (i, 21), (i, -21)] {
                let p = IVec3::new(-17 + dx, y + dy, z);
                let normal = IVec3::new(dx / 21, dy / 21, 0);
                if clear(grid, p, normal, 3) {
                    return Some(p);
                }
            }
        }
    }
    None
}

impl Water {
    pub fn new(grid: &Grid) -> Self {
        let mut street = Floodplain::new(SIZE, DX as f64, GRAVITY);
        let mut survey = Survey::default();
        survey.refresh(grid, &mut street);
        Self {
            street,
            lake: LAKE,
            tanks: [TANK; 2],
            pipes: [TROUGH; 2],
            sea: 0.,
            clock: 0,
            hits: 0,
            discharge: 0.,
            survey,
            jets: Vec::new(),
            falls: Vec::new(),
        }
    }

    pub fn total(&self) -> f64 {
        self.lake
            + self.tanks.iter().sum::<f64>()
            + self.pipes.iter().sum::<f64>()
            + self.street.volume()
            + self.sea
    }

    fn valid_inventory(&self) -> bool {
        (0. ..=LAKE).contains(&self.lake)
            && self.tanks.iter().all(|t| (0. ..=TANK).contains(t))
            && self.pipes.iter().all(|t| (0. ..=TROUGH).contains(t))
            && (0. ..=INITIAL).contains(&self.sea)
            && (self.total() - INITIAL).abs() <= 0.01
    }

    pub fn restore(&mut self, g: &Grid) -> io::Result<()> {
        if !self.street.matches(SIZE, DX as f64, GRAVITY)
            || !self.valid_inventory()
            || self.clock > u64::MAX / 2
            || !(0. ..=f64::MAX).contains(&self.discharge)
        {
            return Err(io::Error::other("invalid flood inventory"));
        }
        // The last structural commit can be newer than the saved water tick.
        // Rebuild every dry obstacle from the restored masonry.
        for j in 0..SIZE[1] {
            for i in 0..SIZE[0] {
                self.street.wall([i, j], false);
            }
        }
        self.survey = Survey::default();
        self.survey.refresh(g, &mut self.street);
        Ok(())
    }

    pub fn channel_start(&self, i: usize) -> i32 {
        self.survey.breaks[i].unwrap_or(8)
    }

    pub fn level(&self) -> f64 {
        f64::from(BED) - self.lake / AREA
    }

    fn release(&mut self) {
        self.jets.clear();
        self.discharge = 0.;
        let level = self.level();
        for &(y, top, sill) in &self.survey.gates {
            let at = [EAST, cell(0, y)[1]];
            let top = level.max(f64::from(top));
            let bottom = f64::from(sill);
            let head = top
                .midpoint(bottom)
                .min(f64::from(BED) - self.street.sample(at).0)
                - level;
            if head <= 0. || top >= bottom {
                continue;
            }
            let speed = (2. * GRAVITY * head).sqrt();
            let volume = (0.83 * DT * speed * (bottom - top)).min(self.lake);
            if self.street.pour(at, volume, [-speed, 0.]) {
                self.lake -= volume;
                self.discharge += volume / DT;
                self.jets.push(Jet {
                    y,
                    top,
                    bottom,
                    width: 1.,
                    speed,
                });
            }
        }
    }

    fn spill(&mut self, p: IVec3, volume: f64) -> f64 {
        if volume <= 0. {
            return 0.;
        }
        for (dx, dy) in [(0, 0), (-8, 0), (8, 0), (0, 8), (0, -8), (-24, 0), (0, 24)] {
            let at = cell(p.x + dx, p.y + dy);
            if inside(at) && self.street.pour(at, volume, [-12., 0.]) {
                self.falls.push((p, volume / DT));
                return volume;
            }
        }
        0.
    }

    fn branch(&mut self, i: usize, y: i32) {
        let supply = (self.lake - (f64::from(BED) - 78.) * AREA).clamp(0., 2500. * DT);
        let supply = supply.min(TROUGH - self.pipes[i]);
        self.lake -= supply;
        self.pipes[i] += supply;
        if let Some(x) = self.survey.breaks[i] {
            self.pipes[i] -= self.spill(
                IVec3::new(x, y, PIPE_FLOOR),
                self.pipes[i].min(18_000. * DT),
            );
        } else {
            let feed = (TANK - self.tanks[i]).min(self.pipes[i]).min(2500. * DT);
            self.pipes[i] -= feed;
            self.tanks[i] += feed;
        }
        if let Some(p) = self.survey.holes[i] {
            let available = self.tanks[i] - f64::from(TANK_FLOOR - p.z) * 41. * 41.;
            self.tanks[i] -= self.spill(p, available.clamp(0., 28_000. * DT));
        }
    }

    pub fn tick(&mut self, g: &Grid) -> bool {
        self.survey.refresh(g, &mut self.street);
        self.falls.clear();
        self.release();
        for (i, y) in BRANCH.into_iter().enumerate() {
            self.branch(i, y);
        }
        if self.discharge == 0. && self.falls.is_empty() && self.street.volume() < 0.001 {
            return false;
        }
        self.sea += self.street.advance_over(DT, &self.survey.bed);
        true
    }

    pub(super) fn elevation(&self, [x, y]: [usize; 2]) -> f64 {
        self.survey.bed[x + y * SIZE[0]]
    }

    // A gate can have several disjoint vertical openings in the same row.
    // Use the wet interval containing the probe, including its outflow speed.
    pub(super) fn through_gate(&self, p: DVec3) -> Option<roxlap_physics::WaterColumn> {
        let y = p.y.floor() as i32;
        let first = self.jets.partition_point(|j| j.y < y);
        let jet = self.jets[first..]
            .iter()
            .take_while(|j| j.y == y)
            .find(|j| (j.top..j.bottom).contains(&p.z))?;
        Some(roxlap_physics::WaterColumn::new(
            jet.top,
            jet.bottom,
            DVec3::NEG_X * jet.speed,
        ))
    }

    pub fn sample(&self, p: DVec3) -> Option<roxlap_physics::WaterColumn> {
        let [x, y] = cell(p.x.floor() as i32, p.y.floor() as i32);
        if !inside([x, y]) {
            return None;
        }
        let (h, [u, v]) = self.street.sample([x, y]);
        (h > 0.05).then(|| {
            let bed = f64::from(BED) - self.elevation([x, y]);
            roxlap_physics::WaterColumn::new(bed - h, bed, DVec3::new(u, v, 0.))
        })
    }

    pub fn pressure(&mut self, town: &mut City) -> io::Result<()> {
        // A wide front can strike both rows of piers at once. Preserve
        // the strongest contact on each half without queuing a load per cell.
        let mut loads = [[(IVec3::ZERO, DVec2::ZERO); 2]; SITES.len()];
        for w in &self.survey.walls {
            if !(self.clock / 2 + w.site as u64).is_multiple_of(9) {
                continue;
            }
            let side = usize::from(w.stone.y >= SITES[w.site].centre.y);
            let peak = &mut loads[w.site][side];
            let f = w.load(&self.street);
            if f.length_squared() > peak.1.length_squared() {
                *peak = (w.stone, f);
            }
        }
        for (i, pair) in loads.into_iter().enumerate() {
            let id = town.buildings[i];
            if town.district.pending_forces(id).is_empty() {
                for (at, f) in pair.into_iter().filter(|(_, f)| f.length() > 8_000.) {
                    town.district.apply_force(id, at, f.extend(0.))?;
                    self.hits |= 1 << i;
                }
            }
        }
        Ok(())
    }
}

impl Wall {
    // Dynamic head plus differential hydrostatic loading on the wetted
    // faces. Opposing pools cancel. Masonry uses Foundry gameplay masses.
    fn load(&self, street: &Floodplain) -> DVec2 {
        let [x, y] = self.cell;
        let mut force = DVec2::ZERO;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let at = [x.wrapping_add_signed(dx), y.wrapping_add_signed(dy)];
            if !inside(at) {
                continue;
            }
            let (h, v) = street.sample(at);
            let dir = DVec2::new(-dx as f64, -dy as f64);
            let u = DVec2::from_array(v).dot(dir).max(0.);
            force += dir * (u * u + 0.5 * GRAVITY * h) * h.min(46.) * 10.;
        }
        force
    }
}
