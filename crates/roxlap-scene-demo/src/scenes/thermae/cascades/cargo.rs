//! Two Rapier substeps per fluid tick. Terrain cooks on the normal worker.
//! While a collider is cold, retain the unfinished pair and retry later.
use super::{
    basin::{self, Basin, CELL_METRES, DOOR, EDGE},
    hall::FLOOR,
    store,
    valley::SIZE,
};
use glam::DVec3;
use roxlap_fluids::flow::{FluidWorld, water_load};
use roxlap_physics::{Anchor, Body, BodyId, BodyState, Config, PhysicsWorld, WaterColumn};
use roxlap_scene::Scene;

const SCALE: f64 = SIZE as f64 / CELL_METRES;
const REGION: [Anchor; 1] = [Anchor {
    center: DVec3::new(-28., 14., 125.),
    radius: 185.,
}];
const START: [(i32, i32, i32); 10] = [
    (-43, -41, 74),
    (0, -41, 74),
    (43, -41, 74),
    (-42, -17, 50),
    (42, -17, 50),
    (-37, 20, 32),
    (37, 20, 32),
    (-136, 46, 7),
    (-135, 65, 7),
    (-116, 58, 7),
];
pub const CRATES: usize = START.len();
const S: f64 = SIZE as f64;

fn sample(b: &Basin, p: DVec3) -> Option<WaterColumn> {
    let x = (p.x / S).round() as i32;
    let y = (p.y / S).round() as i32;
    if !basin::contains(x, y) {
        return None;
    }
    let depth = f64::from(b.depth(x, y));
    if depth <= 0. {
        return None;
    }
    let [u, v] = b.flow(x, y);
    let speed = S / (FluidWorld::STEP * depth.max(0.5));
    let velocity = (DVec3::new(u.into(), v.into(), 0.) * speed).clamp_length_max(7. * SCALE);
    let bed = f64::from(FLOOR - b.bottom(x, y) * SIZE);
    Some(WaterColumn::new(bed - depth * S, bed, velocity))
}

pub struct Cargo {
    world: PhysicsWorld,
    ids: Vec<BodyId>,
    remaining: u8,
}
fn spawn(world: &mut PhysicsWorld, position: DVec3, size: DVec3, density: f64) -> (BodyId, f64) {
    let mass = (size / SCALE).element_product() * density;
    let id = world
        .spawn(Body::cuboid(position, size * 0.5, mass))
        .unwrap();
    world.set_damping(id, 0.07, 0.6).unwrap();
    (id, mass)
}
fn crate_at(world: &mut PhysicsWorld, (x, y, h): (i32, i32, i32)) -> BodyId {
    spawn(
        world,
        DVec3::new(x.into(), y.into(), (FLOOR - h).into()),
        DVec3::splat(11.),
        350.,
    )
    .0
}
impl Cargo {
    pub fn new() -> Self {
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: SCALE,
            max_in_flight: 4,
            ..Config::default()
        })
        .expect("start terrain worker");
        let ids = START.map(|p| crate_at(&mut world, p)).to_vec();
        Self {
            world,
            ids,
            remaining: 0,
        }
    }
    pub fn drop_crates(&mut self) {
        for (i, (x, y, _)) in START[..3].iter().copied().enumerate() {
            self.world.remove(self.ids[i]);
            self.ids[i] = crate_at(&mut self.world, (x, y, 162));
        }
    }
    pub fn states(&self) -> impl Iterator<Item = BodyState> + '_ {
        self.ids.iter().map(|&id| self.world.body(id).unwrap())
    }
    pub fn splashes(&self, b: &Basin, mut emit: impl FnMut(f32, f32, f32)) {
        for s in self
            .states()
            .take(CRATES)
            .filter(|s| s.velocity.z > 1.5 * SCALE)
        {
            let p = s.position;
            if let Some(w) = sample(b, p) {
                let contact = p.z + 5.5 - w.surface_z;
                if (0.0..s.velocity.z * FluidWorld::STEP).contains(&contact) {
                    emit(p.x as f32, p.y as f32, FLOOR as f32 - w.surface_z as f32);
                }
            }
        }
    }
    fn break_door(&mut self, b: &Basin, scene: &mut Scene) {
        let grid = scene.grids().next().unwrap().0;
        store::door(scene.grid_mut(grid).unwrap(), false);
        for col in 0..2 {
            for row in 0..3 {
                self.panel(b, col, row);
            }
        }
    }
    fn panel(&mut self, b: &Basin, col: i32, row: i32) {
        let w = store::PANEL;
        let y = store::Y + col * w + w / 2;
        let h = row * w + w / 2;
        let pos = DVec3::new(store::X.into(), y.into(), (FLOOR - h).into());
        let (id, mass) = spawn(&mut self.world, pos, DVec3::new(3.9, 17.8, 17.8), 550.);
        // Integrate this particular board's waterline at the instant
        // of failure. The upper boards may fall under gravity alone.
        let mut push = 0.;
        let mut centre = 0.;
        for j in *DOOR.start() + col * 3..*DOOR.start() + col * 3 + 3 {
            let wet = f64::from(b.depth(-EDGE, j)) * CELL_METRES - f64::from(row * w) / SCALE;
            let load = water_load(CELL_METRES, f64::from(w) / SCALE, wet, 0.);
            push += load.force;
            centre += load.moment;
        }
        if push > 0. {
            let at = pos + DVec3::Z * (f64::from(w) / 2. - centre / push * SCALE);
            // Pressure acts over the travel needed to clear a broken
            // latch. Convert that work to momentum, independent of dt.
            let impulse = (2. * mass * push * (1.5 / SCALE)).sqrt();
            self.world
                .apply_impulse_at(id, -DVec3::X * (impulse * SCALE), at)
                .unwrap();
        }
        self.ids.push(id);
    }
    pub fn ready(&self) -> bool {
        self.remaining == 0
    }
    pub fn advance(&mut self, b: &Basin, scene: &mut Scene) -> bool {
        if self.ready() {
            if b.breached && self.ids.len() == CRATES {
                self.break_door(b, scene);
            }
            self.remaining = 2;
        }
        while self.remaining > 0 {
            let step = self
                .world
                .step_with_buoyancy(scene, &REGION, &self.ids, |p| sample(b, p))
                .expect("step Cascades cargo");
            if !step.advanced {
                return false;
            }
            self.remaining -= 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        basin::{BAYS, CREST},
        valley,
    };
    use super::*;
    use glam::IVec3;
    use std::time::{Duration, Instant};
    #[test]
    fn a_breach_carries_freight_and_lifts_the_stored_boxes() {
        let mut scene = valley::build();
        let grid = scene.grids().next().unwrap().0;
        let mut b = Basin::default();
        let mut cargo = Cargo::new();
        let deadline = Instant::now() + Duration::from_secs(30);
        let point = IVec3::new(store::X, store::Y + 1, FLOOR - 10);
        assert!(scene.grid(grid).unwrap().voxel_solid(point));
        let mut failed = None;
        let total = b.water();
        for tick in 0..570 {
            if let Some(bay) = match tick {
                45 => Some(1),
                57 => Some(0),
                69 => Some(2),
                _ => None,
            } {
                for dx in -3i32..=3 {
                    valley::cut(
                        scene.grid_mut(grid).unwrap(),
                        &mut b,
                        BAYS[bay] + dx,
                        CREST + (dx.abs() - 1).max(0),
                    );
                }
            }
            b.tick();
            while !cargo.advance(&b, &mut scene) {
                assert!(Instant::now() < deadline, "terrain did not warm");
                std::thread::sleep(Duration::from_millis(1));
            }
            if b.breached {
                failed.get_or_insert(tick);
            }
            if tick == 44 {
                assert!(cargo.states().skip(7).all(|s| s.position.z > 170.));
            }
        }
        assert_eq!(b.water(), total);
        let bodies: Vec<_> = cargo.states().collect();
        assert!(failed.is_some_and(|t| (70..300).contains(&t)));
        assert_eq!(bodies.len(), CRATES + 6);
        assert!(!scene.grid(grid).unwrap().voxel_solid(point));
        assert!(bodies[..7].iter().any(|s| s.position.y > 40.));
        assert!(bodies[7..CRATES].iter().all(|s| s.position.z < 164.));
        assert!(
            bodies
                .iter()
                .all(|s| s.position.is_finite() && s.position.z < 181.)
        );
        assert!(bodies[CRATES..].iter().any(|s| s.position.x < -96.));
        cargo.drop_crates();
        assert_eq!(cargo.states().count(), bodies.len());
        assert!(cargo.states().take(3).all(|s| s.position.z < 30.));
        store::door(scene.grid_mut(grid).unwrap(), true);
        assert!(scene.grid(grid).unwrap().voxel_solid(point));
    }
}
