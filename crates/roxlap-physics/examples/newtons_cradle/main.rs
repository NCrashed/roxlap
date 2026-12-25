//! Five pendulums with Hertz contact, isolated from the general world solver.
//! cargo run --release -p roxlap-physics --example newtons_cradle -- cradle.gif 2
mod model;
#[path = "../support/mod.rs"]
mod support;

use glam::{DQuat, DVec3, IVec3};
use roxlap_scene::{GridId, GridTransform, Scene, SpanOp, VoxColor};
use std::error::Error;
use support::{Film, block};

const BRASS: u32 = 0xdb_9d50;
const PIVOT: DVec3 = DVec3::new(32.5, 32.5, 12.5);

fn stand(scene: &mut Scene) {
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [31, -54, 130], [96, 182, 137], 0x7d_432f);
    block(g, [30, -55, 127], [97, 183, 129], 0xe9_aa67);
    block(g, [32, -53, 123], [95, 181, 126], 0x47_2d2c);
    block(g, [36, -49, 122], [91, 177, 122], 0x25_4556);
    for y in [-47, 174] {
        block(g, [61, y, 10], [66, y + 3, 122], 0x58_808d);
        block(g, [55, y - 4, 115], [72, y + 7, 122], BRASS);
        block(g, [59, y - 2, 7], [68, y + 5, 16], BRASS);
    }
    block(g, [62, -47, 10], [65, 177, 13], 0x95_bdc4);
    for i in -2..=2 {
        let y = 64 + 23 * i;
        block(g, [60, y - 2, 9], [67, y + 2, 15], BRASS);
    }
}

fn pendulum(scene: &mut Scene) -> GridId {
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [32, 32, 12], [32, 32, 95], 0xe4_c49e);
    block(g, [30, 30, 91], [34, 34, 94], BRASS);
    let center = IVec3::new(32, 32, 104);
    g.set_sphere_with_colfunc(center, 11, SpanOp::Insert, |x, y, z| {
        let normal = (IVec3::new(x, y, z) - center)
            .as_dvec3()
            .normalize_or_zero();
        let gloss = normal.dot(DVec3::new(-0.69, -0.46, -0.56)).max(0.).powi(24);
        let stripe = (1. - (normal.z - 0.18).abs() * 6.).max(0.);
        let sky = (0.5 - 0.5 * normal.z).powi(2);
        let shade = DVec3::new(27., 60., 80.)
            + sky * DVec3::new(195., 180., 158.)
            + stripe * DVec3::new(185., 116., 51.)
            + gloss * 220.;
        let [r, g, b] = shade
            .clamp(DVec3::ZERO, DVec3::splat(255.))
            .as_uvec3()
            .to_array();
        VoxColor(0x8000_0000 | r << 16 | g << 8 | b)
    });
    id
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "cradle.gif".into());
    let lift = match args.next().as_deref() {
        None | Some("1") => 1,
        Some("2") => 2,
        _ => return Err("choose one or two lifted balls".into()),
    };
    let mut film = Film::new(&path, [-235., 28., 14.], [64., 64., 70.], 32.)?;
    let mut scene = Scene::new();
    stand(&mut scene);
    let ids: [_; 5] = std::array::from_fn(|_| pendulum(&mut scene));
    let mut toy = model::Cradle::new(lift);
    for _ in 0..104 {
        for (i, &id) in ids.iter().enumerate() {
            let rotation = DQuat::from_rotation_x(-toy.angle[i]);
            let axis = DVec3::new(64., 64. + 23. * (i as f64 - 2.), 12.);
            let t = &mut scene.grid_mut(id).unwrap().transform;
            t.rotation = rotation;
            t.origin = axis - rotation * PIVOT;
        }
        film.frame(&mut scene, 4)?;
        toy.advance();
    }
    println!("Wrote {path}");
    Ok(())
}
