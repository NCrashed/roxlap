//! One horizontal outlet per breached cell in the dam face. Water leaves
//! the reservoir on launch and returns to the grid at the point of impact.
use super::{CutWater, FluidWorld, Flux, WaterJet, io, layout};
use bincode::Options;
use roxlap_fluids::flow::{FULL, JetImpact};
use roxlap_render::DynSpriteTransform as Pose;

pub(super) const LIMIT: usize = 2048;
const SIZE: f32 = layout::SIZE as f32;
pub(super) const GRAVITY: f64 = 9.81 * layout::UNITS_PER_METRE / layout::SIZE as f64;

pub fn step(w: &mut FluidWorld, jets: &mut Vec<WaterJet>) -> Vec<JetImpact> {
    // Follow the local wall thickness so the first segment starts at the
    // outer stone face. A remaining membrane still seals the path.
    for y in 0..layout::DAM_ROWS {
        let length = layout::bore_length(y);
        for z in (0..layout::SILL).rev() {
            if jets.len() >= LIMIT {
                break;
            }
            let bore = [18, 17, 16, 15, 14].map(|x| [x, y, z]);
            // The dam owns this inlet face. Hand it back to the grid when
            // there is no free discharge. Never let both passes drain it.
            w.set_gate(bore[0], bore[1], true);
            if let Some(jet) = w.launch_jet(&bore[..length], GRAVITY) {
                w.set_gate(bore[0], bore[1], false);
                jets.push(jet);
            }
        }
    }
    let mut hits = Vec::new();
    jets.retain_mut(|jet| {
        hits.extend(jet.advance_with_impact(w));
        jet.water() > 0
    });
    hits
}

// 0xff cannot start the original bincode vector length.
const METERED: &[u8] = b"\xffFLOW\x01";

#[derive(Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct Pores {
    pub active: Vec<super::Pos>,
    pub wet: Vec<CutWater>,
}

const REFINED: &[u8] = b"\xffFLOW\x02";
pub fn save(w: &FluidWorld, jets: &[WaterJet], flow: &Flux, pores: &Pores) -> io::Result<Vec<u8>> {
    let mut record = Vec::new();
    let data = attachment(jets, flow, pores)?;
    check_size(&data)?;
    w.write_checkpoint(&mut record, 1, &data)?;
    Ok(record)
}

fn attachment(jets: &[WaterJet], flow: &Flux, pores: &Pores) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    if !pores.active.is_empty() || !pores.wet.is_empty() {
        bytes.extend(REFINED);
        bincode::options().serialize_into(&mut bytes, &(jets, flow, pores))
    } else if !flow.is_empty() {
        bytes.extend(METERED);
        bincode::options().serialize_into(&mut bytes, &(jets, flow))
    } else if !jets.is_empty() {
        bincode::options().serialize_into(&mut bytes, jets)
    } else {
        Ok(())
    }
    .map_err(io::Error::other)?;
    Ok(bytes)
}

fn inside(jet: &WaterJet) -> bool {
    jet.segment()
        .into_iter()
        .all(|p| layout::inside(p.map(|x| x.floor() as i32)))
}

fn check_size(bytes: &[u8]) -> io::Result<()> {
    // bincode skips its reader limit when deserialising a slice.
    if bytes.len() > 1 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized water attachment",
        ));
    }
    Ok(())
}

type Contents = (Vec<WaterJet>, Flux, Pores);
fn decode(bytes: &[u8]) -> io::Result<Contents> {
    // Original Sun Dam checkpoints have an empty attachment.
    if bytes.is_empty() {
        return Ok((Vec::new(), Flux::default(), Pores::default()));
    }
    check_size(bytes)?;
    let (jets, flow, pores): Contents = if let Some(data) = bytes.strip_prefix(REFINED) {
        bincode::options()
            .deserialize(data)
            .map_err(io::Error::other)?
    } else if let Some(data) = bytes.strip_prefix(METERED) {
        let (jets, flow) = bincode::options()
            .deserialize(data)
            .map_err(io::Error::other)?;
        (jets, flow, Pores::default())
    } else {
        (
            bincode::options()
                .deserialize(bytes)
                .map_err(io::Error::other)?,
            Flux::default(),
            Pores::default(),
        )
    };
    Ok((jets, flow, pores))
}

pub fn load(bytes: &[u8]) -> io::Result<Contents> {
    let (jets, flow, pores) = decode(bytes)?;
    if pores
        .wet
        .iter()
        .any(|v| !layout::inside(v.voxel.map(|x| x.div_euclid(layout::SIZE))))
    {
        return Err(io::Error::other("cut water outside the dam"));
    }
    if !flow.valid() {
        return Err(io::Error::other("invalid water current"));
    }
    if jets.len() > LIMIT || !jets.iter().all(inside) {
        return Err(io::Error::other("invalid suspended water parcels"));
    }
    Ok((jets, flow, pores))
}

// A short prism along the actual path. Faster water stretches further and
// narrows. Keep its cross-section proportional to the discharged volume.
pub fn pose(jet: &WaterJet) -> Option<Pose> {
    let [a, b] = jet.segment().map(|p| p.map(|x| x as f32 * SIZE));
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    let dy = b[1] - a[1];
    let length = dx.hypot(dy).hypot(dz);
    if length < 0.001 {
        return None;
    }
    let volume = jet.water() as f32 / FULL as f32 * SIZE.powi(3);
    let width = (volume / length).sqrt().min(SIZE);
    let scale = width / length;
    let base = layout::origin([0; 3]);
    Some(Pose {
        pos: std::array::from_fn(|i| base[i] as f32 + f32::midpoint(a[i], b[i])),
        right: [dx, dy, dz],
        up: if dy == 0. {
            [0., width, 0.]
        } else {
            [width, 0., 0.]
        },
        forward: if dy == 0. {
            [-dz * scale, 0., dx * scale]
        } else {
            [0., dz * scale, -dy * scale]
        },
    })
}

// The last moving segment can end almost a full step above the water.
// Project it onto the receiving surface and break up the contact ring.
pub fn foam(
    pool: &mut roxlap_scene_demo::pool::Pool,
    r: &mut roxlap_render::SceneRenderer,
    pose: Pose,
    level: f32,
    tick: u64,
) {
    let [dx, dy, dz] = pose.right;
    if dz < 0.6 {
        return;
    }
    let [x, y, z] = pose.pos;
    let t = (level - z) / dz;
    if !(0.0..2.0).contains(&t) {
        return;
    }
    let x = x + dx * t;
    let y = y + dy * t;
    let width = glam::Vec3::from_array(pose.up).length();
    let alpha = (1. - (t - 1.).abs()) * (width * 0.55).min(1.);
    for i in 0..8 {
        let age = ((tick + i * 7) % 13) as f32 / 13.;
        let angle = i as f32 * 2.4 + y;
        let (s, c) = angle.sin_cos();
        let radial = (0.45 + 1.35 * age) * width;
        let crest = 4. * age * (1. - age);
        let rise = if i % 2 == 0 { crest * width * 0.75 } else { 0. };
        let fleck = Pose {
            pos: [x + c * radial, y + s * radial, level - 0.17 - rise],
            right: [-s * width * 0.85, c * width * 0.85, 0.],
            up: [-c * 0.65, -s * 0.65, 0.],
            forward: [0., 0., 0.38 + rise * 0.32],
        };
        pool.put(r, fleck, (235. * alpha * crest) as u8);
    }
}
