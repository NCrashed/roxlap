//! Two guided bodies in a sealed 6 × 2.5 × 4 m tank. +Z points down.
//! The actuator prescribes a stroke. Only Rapier determines the float's Z.
use super::super::hall::FLOOR;
use glam::DVec3;
use roxlap_fluids::flow::{FULL, FluidWorld, Pos, RejectedMove, Species};
use roxlap_physics::{Anchor, Body, BodyId, Config, PhysicsWorld, WaterColumn};
use roxlap_scene::Scene;
use std::collections::BTreeSet;

pub const WIDTH: usize = 24;
pub const DEPTH: usize = 10;
pub const CELL: i32 = 4;
const HEIGHT: i32 = 16;
const TOP: i32 = FLOOR - HEIGHT * CELL;
pub const SCALE: f64 = 16.;
pub const CELL_METRES: f64 = CELL as f64 / SCALE;
const UP: i32 = 5;
const DOWN: i32 = 15;
const EDGE: i32 = 5;
const HALF: f64 = (CELL * EDGE) as f64 / 2.;
pub const GUIDE: DVec3 = DVec3::new(26., 2., 0.);
const REGION: [Anchor; 1] = [Anchor {
    center: DVec3::new(GUIDE.x, GUIDE.y, 148.),
    radius: 55.,
}];
type Cells = BTreeSet<Pos>;

// Both bodies fit in one connected tank. Even if entirely submerged
// together they leave >1,000 cells of headroom for the displaced water.
const BUDGET: usize = WIDTH * DEPTH * HEIGHT as usize;
fn prism(x: i32, y: i32, width: i32, top: i32, bottom: i32) -> Cells {
    let mut cells = Cells::new();
    for z in top.max(0)..bottom.min(HEIGHT) {
        for j in y..y + width {
            for i in x..x + width {
                cells.insert([i, j, z]);
            }
        }
    }
    cells
}
fn spawn(physics: &mut PhysicsWorld, z: f64) -> BodyId {
    let mass = 500. * (2. * HALF / SCALE).powi(3);
    let id = physics
        .spawn(Body::cuboid(GUIDE + DVec3::Z * z, DVec3::splat(HALF), mass))
        .unwrap();
    physics.set_damping(id, 0.12, 1.2).unwrap();
    id
}

pub struct Tank {
    pub water: FluidWorld,
    physics: PhysicsWorld,
    id: BodyId,
    remaining: u8,
    block: Cells,
    head: Cells,
    top: i32,
    bottom: i32,
    lowering: bool,
    pub rejected: Option<RejectedMove>,
}
impl Tank {
    pub fn new() -> Self {
        let mut water = FluidWorld::default();
        for x in 0..WIDTH as i32 {
            for y in 0..DEPTH as i32 {
                for z in 0..HEIGHT {
                    water.set_open([x, y, z], true);
                    if z >= 9 {
                        water.add([x, y, z], Species::Water, FULL);
                    }
                }
            }
        }
        let mut physics = PhysicsWorld::new(Config {
            units_per_meter: SCALE,
            max_in_flight: 4,
            ..Config::default()
        })
        .expect("Ballast physics");
        let id = spawn(&mut physics, 151.);
        let head = prism(2, 1, 8, 0, UP);
        let block = prism(16, 3, EDGE, 6, 6 + EDGE);
        water.move_solid(&Cells::new(), &head, BUDGET).unwrap();
        water.move_solid(&Cells::new(), &block, BUDGET).unwrap();
        Self {
            water,
            physics,
            id,
            remaining: 0,
            block,
            head,
            top: 6,
            bottom: UP,
            lowering: false,
            rejected: None,
        }
    }

    pub fn crate_z(&self) -> f64 {
        self.physics.body(self.id).unwrap().position.z
    }
    pub fn piston_z(&self) -> i32 {
        TOP + self.bottom * CELL
    }
    pub fn depth(&self, x: i32, y: i32) -> f64 {
        // A sweep can leave submerged layers a few quanta short of full.
        // Integrate the column instead of stopping at the first such layer.
        let sum: u32 = (0..HEIGHT)
            .filter_map(|z| self.water.sample([x, y, z]))
            .map(|f| f.water)
            .sum();
        f64::from(sum) / f64::from(FULL)
    }

    // Sample the perimeter. Probes inside the displaced footprint would
    // see only the water *under* the crate, suppressing buoyancy.
    pub fn level(&self) -> f64 {
        let sides = (2..=8).map(|y| self.depth(15, y) + self.depth(21, y));
        let ends = (16..=20).map(|x| self.depth(x, 2) + self.depth(x, 8));
        sides.chain(ends).sum::<f64>() / 24.
    }
    pub fn toggle(&mut self) {
        self.lowering = !self.lowering;
    }
    pub fn drop_crate(&mut self) {
        // A drop while terrain is cooking must not restart this tick.
        let z = 122.;
        match self.move_float(z) {
            Ok(()) => self.respawn(z),
            Err(err) => self.rejected = Some(err),
        }
    }
    fn respawn(&mut self, z: f64) {
        self.physics.remove(self.id);
        self.id = spawn(&mut self.physics, z);
    }

    fn stroke(&mut self) -> Result<(), RejectedMove> {
        let target = if self.lowering { DOWN } else { UP };
        if self.bottom != target {
            let next = self.bottom + (target - self.bottom).signum();
            let head = prism(2, 1, 8, 0, next);
            self.water.move_solid(&self.head, &head, BUDGET)?;
            self.head = head;
            self.bottom = next;
        }
        Ok(())
    }
    fn move_float(&mut self, centre: f64) -> Result<(), RejectedMove> {
        let z = (centre - HALF - f64::from(TOP)) / f64::from(CELL);
        // A half world unit of hysteresis keeps a bobbing float on its layer.
        if (z - f64::from(self.top)).abs() > 0.625 {
            let top = z.round() as i32;
            let block = prism(16, 3, EDGE, top, top + EDGE);
            self.water.move_solid(&self.block, &block, BUDGET)?;
            self.block = block;
            self.top = top;
        }
        Ok(())
    }
    pub fn step(&mut self, scene: &Scene) -> bool {
        if self.remaining == 0 {
            if self.water.tick_number().is_multiple_of(4) {
                self.rejected = self.stroke().err();
            }
            self.remaining = 2;
        }
        let bed = f64::from(FLOOR);
        let water = WaterColumn::new(bed - self.level() * f64::from(CELL), bed, DVec3::ZERO);
        while self.remaining > 0 {
            let before = self.crate_z();
            let step = self
                .physics
                .step_with_buoyancy(scene, &REGION, &[self.id], |_| Some(water))
                .expect("Ballast buoyancy");
            if !step.advanced {
                return false;
            }
            if let Err(err) = self.move_float(self.crate_z()) {
                self.rejected = Some(err);
                self.respawn(before);
            }
            self.remaining -= 1;
        }
        self.water.tick();
        true
    }
}

#[test]
fn float_holds_the_same_layer_when_bobbing_near_a_cell_boundary() {
    let mut t = Tank::new();
    for (z, layer) in [(6.625, 6), (6.65, 7), (6.375, 7), (6.35, 6)] {
        t.move_float(f64::from(TOP) + HALF + z * f64::from(CELL))
            .unwrap();
        assert!(t.water.is_solid([16, 3, layer]));
        assert!(!t.water.is_solid([16, 3, layer - 1]));
        assert!(t.water.is_solid([20, 7, layer + EDGE - 1]));
        assert!(!t.water.is_solid([20, 7, layer + EDGE]));
    }
}
