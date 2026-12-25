//! Two adjacent chunks, a stack of dynamic crates and a floor that is cut away.
//! cargo run --release -p roxlap-physics --example physics_lab -- lab.gif
mod support;

use glam::{DVec3, IVec3};
use roxlap_physics::{Anchor, Body, Config, PhysicsWorld};
use roxlap_scene::{GridId, GridTransform, Scene, SpanOp, VoxColor};
use std::error::Error;
use support::{Film, block};

fn stage(scene: &mut Scene) -> GridId {
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [10, 43, 186], [118, 211, 197], 0x2d_4858);
    block(g, [10, 43, 184], [118, 211, 185], 0x69_9899);
    block(g, [18, 55, 126], [108, 200, 132], 0x8e_5732);
    block(g, [18, 55, 124], [108, 200, 125], 0xe8_a95a);
    for y in [57, 189] {
        block(g, [24, y, 133], [102, y + 8, 183], 0x40_6474);
        block(g, [20, y - 3, 175], [106, y + 11, 183], 0x51_7883);
    }
    block(g, [39, 131, 175], [90, 163, 183], 0x52_7f89);
    id
}

fn crate_model(scene: &mut Scene, wood: u32) -> GridId {
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    // Only the rigid body collides. The visual grid is an interpolatable copy.
    g.presentation_only = true;
    g.set_rect_with_colfunc(
        IVec3::splat(8),
        IVec3::splat(23),
        SpanOp::Insert,
        |x, y, z| {
            let (x, y, z) = (x - 8, y - 8, z - 8);
            let edge = |v| !(2..14).contains(&v);
            let edges = [x, y, z].into_iter().filter(|&v| edge(v)).count();
            let rgb = if edges >= 2 {
                0x67_3c32
            } else if x == 0 && (z == y || z + y == 15) {
                0xff_cf80
            } else if z == 0 {
                0xff_dd97
            } else if y == 0 {
                0x98_5139
            } else {
                wood
            };
            VoxColor(0x8000_0000 | rgb)
        },
    );
    id
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "lab.gif".into());
    let mut film = Film::new(&path, [-215., 40., 10.], [64., 128., 119.], 39.)?;
    let mut scene = Scene::new();
    let floor = stage(&mut scene);
    let mut world = PhysicsWorld::new(Config {
        units_per_meter: 16.,
        ..Config::default()
    })?;
    let anchors = [Anchor {
        center: DVec3::new(64., 128., 112.),
        radius: 145.,
    }];
    let mut props = Vec::new();
    let half = DVec3::splat(8.);
    for (i, color) in [0xba_7049, 0xc7_8544, 0xd9_9050, 0xe5_a05c, 0xf5_b86b]
        .into_iter()
        .enumerate()
    {
        let center = DVec3::new(64., 128., 101. - i as f64 * 17.);
        let id = world.spawn(Body::cuboid(center, half, 6.))?;
        props.push((id, crate_model(&mut scene, color)));
    }
    for frame in 0..100 {
        if frame == 40 {
            scene.grid_mut(floor).unwrap().set_rect(
                IVec3::new(18, 103, 124),
                IVec3::new(108, 152, 132),
                None,
            );
        }
        for _ in 0..3 {
            while !world.step(&scene, &anchors)?.advanced {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        for &(id, grid) in &props {
            let b = world.body(id).unwrap();
            let t = &mut scene.grid_mut(grid).unwrap().transform;
            t.origin = b.position - b.rotation * DVec3::splat(16.);
            t.rotation = b.rotation;
        }
        film.frame(&mut scene, 5)?;
    }
    println!("Wrote {path}");
    Ok(())
}
