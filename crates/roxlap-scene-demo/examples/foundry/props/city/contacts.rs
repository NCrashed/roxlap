//! Read both surfaces before fracture or terrain edits change either one.
//! Only the strongest eligible debris contact in each tick produces a cue.
use super::{GRANITE, Kind, PIVOT, SANDSTONE, SOIL, Works};
use crate::props::{
    Prop,
    stonework::{CERAMIC, GLASS, TIMBER},
};
use crate::sound::city::{Cue, Effect, Size};
use glam::{DVec3, IVec3};
use roxlap_audio::synth::contact::Pair;
use roxlap_physics::{BodyId, Impact, Impacts, PhysicsWorld, TerrainChipping};

#[cfg(test)]
mod tests;

// Lower triangle, with columns in row order. No sound for soil on soil.
// The table order is independent of the IDs stored in existing saves.
const RESPONSES: [(u8, &[Pair]); 6] = [
    (GRANITE, &[Pair::Granite]),
    (SANDSTONE, &[Pair::Sandstone, Pair::Sandstone]),
    (SOIL, &[Pair::Soil, Pair::Soil]),
    (
        TIMBER,
        &[
            Pair::WoodStone,
            Pair::WoodStone,
            Pair::WoodSoil,
            Pair::WoodWood,
        ],
    ),
    (
        CERAMIC,
        &[
            Pair::CeramicStone,
            Pair::CeramicStone,
            Pair::CeramicSoil,
            Pair::CeramicWood,
            Pair::CeramicCeramic,
        ],
    ),
    (
        GLASS,
        &[
            Pair::GlassStone,
            Pair::GlassStone,
            Pair::GlassSoil,
            Pair::GlassWood,
            Pair::GlassCeramic,
            Pair::GlassGlass,
        ],
    ),
];

fn response(a: u8, b: u8) -> Option<Pair> {
    let index = |id| RESPONSES.iter().position(|&(material, _)| material == id);
    let (a, b) = (index(a)?, index(b)?);
    RESPONSES[a.max(b)].1.get(a.min(b)).copied()
}

fn masonry(pair: Pair) -> bool {
    matches!(pair, Pair::Granite | Pair::Sandstone | Pair::Soil)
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
        if speed < 2. || work < 1. || work <= self.joules {
            return;
        }
        let Some((pair, kg, at)) = contact() else {
            return;
        };
        let threshold = if masonry(pair) { 18. } else { 1. };
        if work < threshold {
            return;
        }
        self.joules = work;
        let size = if kg >= 24. { Size::Block } else { Size::Chip };
        // Compress energy into the available headroom. Even a very fast
        // chip has less radiating surface than an entire falling column.
        let level = (work / threshold).log2().clamp(0., 10.);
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

fn shot_effect(target: Option<u8>) -> Effect {
    target
        .and_then(|m| response(GRANITE, m))
        .filter(|&p| !masonry(p))
        .map_or(Effect::Ball, Effect::Strike)
}

// Projectiles share the hard contact model but have a separate voice
// budget. A nearby landing must not suppress the player's own hit.
pub(super) fn shot(
    world: &PhysicsWorld,
    works: &Works,
    chips: &TerrainChipping,
    hits: &Impacts,
) -> Option<Cue> {
    let id = works.shot?;
    let h = hits
        .as_slice()
        .iter()
        .filter(|h| h.body == id && h.speed >= 2.)
        .max_by(|a, b| a.impulse.total_cmp(&b.impulse))?;
    let ball = world.body(id)?;
    let at = ball.position + ball.rotation * h.point;
    let target = match h.other {
        Some(other) => debris(works, other).and_then(|p| surface_at(world, p, at)),
        None => hits
            .terrain()
            .iter()
            .filter(|t| t.body == id && t.speed >= 2.)
            .max_by(|a, b| a.impulse.total_cmp(&b.impulse))
            .map(|t| chips.materials.at(t.grid, t.cell)),
    };
    let gain = (0.14 + 0.075 * h.impulse.sqrt()).min(0.52) as f32;
    Some(Cue::new(shot_effect(target), at, gain))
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
