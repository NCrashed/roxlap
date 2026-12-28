//! Read both surfaces before fracture or terrain edits change either one.
//! Only the strongest eligible stone contact in each tick produces a cue.
use super::{GRANITE, Kind, PIVOT, SANDSTONE, SOIL, Works};
use crate::props::Prop;
use crate::sound::city::{Cue, Effect, Size};
use glam::{DVec3, IVec3};
use roxlap_audio::synth::stone::Pair;
use roxlap_physics::{BodyId, Impact, Impacts, PhysicsWorld, TerrainChipping};

#[cfg(test)]
mod tests;

// A yielding surface dominates the sound. Untagged basalt from the vent
// has material zero on the body. Never classify unpainted terrain as rock.
fn response(a: u8, b: u8) -> Option<Pair> {
    match (a, b) {
        (GRANITE, GRANITE) => Some(Pair::Granite),
        (SANDSTONE, GRANITE | SANDSTONE) | (GRANITE, SANDSTONE) => Some(Pair::Sandstone),
        (SOIL, GRANITE | SANDSTONE) | (GRANITE | SANDSTONE, SOIL) => Some(Pair::Soil),
        _ => None,
    }
}

fn floor(material: u8, p: IVec3) -> u8 {
    use super::{coast, country};
    if material == SOIL
        && p.z == country::height(p.x, p.y)
        && matches!(coast::surface(p.x, p.y), coast::Surface::Paved(_))
    {
        GRANITE
    } else {
        material
    }
}

fn material(prop: &Prop, local: DVec3) -> Option<u8> {
    let v = &prop.volume;
    let point = PIVOT.as_dvec3() + local / v.scale;
    let cell = point.floor().as_ivec3();
    // Solver anchors can round onto the outside of an edge. A simplified
    // rubble collider can also span a hole. Never walk the full volume.
    let id = v.grid.material(cell).or_else(|| {
        let delta = IVec3::ONE;
        let dist = |p: IVec3| (p.as_dvec3() + DVec3::splat(0.5)).distance_squared(point);
        let (p, _) = v
            .grid
            .cells_in_box(cell - delta, cell + delta)
            .min_by(|(a, _), (b, _)| dist(*a).total_cmp(&dist(*b)))
            .or_else(|| v.grid.cells().next())?;
        v.grid.material(p)
    })?;
    Some(if id == 0 { GRANITE } else { id })
}

fn debris(works: &Works, id: BodyId) -> Option<&Prop> {
    works
        .props
        .iter()
        .find(|p| p.id == id && p.kind == Kind::DEBRIS)
}

fn mass(p: &Prop) -> f64 {
    f64::from(p.volume.shape.count()) * p.volume.kg_per_cell
}

fn surface_at(world: &PhysicsWorld, p: &Prop, at: DVec3) -> Option<u8> {
    let pose = world.body(p.id)?;
    material(p, pose.rotation.conjugate() * (at - pose.position))
}

#[derive(Default)]
struct Strongest {
    joules: f64,
    cue: Option<Cue>,
}

impl Strongest {
    fn consider(
        &mut self,
        speed: f64,
        impulse: f64,
        contact: impl FnOnce() -> Option<(Pair, f64, DVec3)>,
    ) {
        let work = 0.5 * impulse * speed;
        if speed < 2. || work < 18. || work <= self.joules {
            return;
        }
        let Some((pair, kg, at)) = contact() else {
            return;
        };
        self.joules = work;
        let size = if kg >= 24. { Size::Block } else { Size::Chip };
        // Compress energy into the available headroom. Even a very fast
        // chip has less radiating surface than an entire falling column.
        let level = (work / 18.).log2().clamp(0., 10.);
        let weight = (kg / 45.).sqrt().min(1.);
        let gain = (0.12 + 0.036 * level + 0.11 * weight) as f32;
        self.cue = Some(Cue::new(Effect::Contact(pair, size), at, gain));
    }
}

fn collision(
    world: &PhysicsWorld,
    works: &Works,
    h: &Impact,
    other: BodyId,
) -> Option<(Pair, f64, DVec3)> {
    let a = debris(works, h.body)?;
    let b = debris(works, other)?;
    let pose = world.body(a.id)?;
    let at = pose.position + pose.rotation * h.point;
    let pair = response(material(a, h.point)?, surface_at(world, b, at)?)?;
    let (ma, mb) = (mass(a), mass(b));
    Some((pair, ma * mb / (ma + mb), at))
}

pub(super) fn loudest(
    city: roxlap_scene::GridId,
    world: &PhysicsWorld,
    works: &Works,
    chips: &TerrainChipping,
    hits: &Impacts,
) -> Option<Cue> {
    let mut best = Strongest::default();
    for h in hits.terrain() {
        best.consider(h.speed, h.impulse, || {
            let p = debris(works, h.body)?;
            let moving = surface_at(world, p, h.point)?;
            let fixed = chips.materials.at(h.grid, h.cell);
            let fixed = if h.grid == city {
                floor(fixed, h.cell)
            } else {
                fixed
            };
            Some((response(moving, fixed)?, mass(p), h.point))
        });
    }
    // Both sides report the same work. The strict comparison above keeps
    // a mirrored contact from generating a second sound.
    for h in hits.as_slice() {
        let Some(other) = h.other else { continue };
        best.consider(h.speed, h.impulse, || collision(world, works, h, other));
    }
    best.cue
}
