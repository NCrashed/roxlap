//! Read both surfaces before fracture or terrain edits change either one.
//! Only the strongest eligible debris contact in each tick produces a cue.
use super::{GRANITE, Kind, PIVOT, SANDSTONE, SOIL, Works};
use crate::props::{
    Prop,
    stonework::{CERAMIC, GLASS, TIMBER},
};
use glam::{DVec3, IVec3};
use roxlap_audio::impact::{Cues, Surface, Thresholds};
use roxlap_physics::{Impacts, PhysicsWorld, TerrainChipping};

#[cfg(test)]
mod tests;

// Saved material IDs and the paving rule belong to this city.
fn surface(id: u8) -> Option<Surface> {
    match id {
        GRANITE => Some(Surface::Granite),
        SANDSTONE => Some(Surface::Sandstone),
        SOIL => Some(Surface::Soil),
        TIMBER => Some(Surface::Wood),
        CERAMIC => Some(Surface::Ceramic),
        GLASS => Some(Surface::Glass),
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

fn fragment(prop: &Prop, local: DVec3) -> Option<(Surface, f64)> {
    let v = &prop.volume;
    let point = PIVOT.as_dvec3() + local / v.scale;
    // A simplified proxy can bridge a large gap. Retain the representative
    // material for that case and the stone default for unpainted pieces.
    let id = v
        .grid
        .contact_material(point)
        .or_else(|| v.grid.material(v.grid.cells().next()?.0))?;
    let material = surface(if id == 0 { GRANITE } else { id })?;
    Some((material, f64::from(v.shape.count()) * v.kg_per_cell))
}

pub(super) fn cues(
    city: roxlap_scene::GridId,
    world: &PhysicsWorld,
    works: &Works,
    chips: &TerrainChipping,
    hits: &Impacts,
) -> Cues {
    Thresholds::default().cues(
        world,
        hits,
        works.shot,
        |id, local| {
            let p = works
                .props
                .iter()
                .find(|p| p.id == id && p.kind == Kind::DEBRIS)?;
            fragment(p, local)
        },
        |h| {
            let id = chips.materials.at(h.grid, h.cell);
            surface(if h.grid == city {
                floor(id, h.cell)
            } else {
                id
            })
        },
    )
}
