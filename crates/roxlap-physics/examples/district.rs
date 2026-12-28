//! Run with `cargo run --release -p roxlap-physics --example district`.
//! A player standing on the right page cuts the pier on the left,
//! then leaves. The first structure must finish falling off screen.
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Anchor, Config, Destruction, DestructionBudget, MasonryMaterial, PhysicsWorld, StructureConfig,
    TerrainMaterials,
};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};
use std::{
    io, thread,
    time::{Duration, Instant},
};

fn build(scene: &mut Scene, grid: GridId, x: i32) -> [IVec3; 2] {
    let g = scene.grid_mut(grid).unwrap();
    let paint = Some(VoxColor::rgb(154, 125, 94));
    let corner = IVec3::new(x, 0, 20);
    g.set_rect(corner, corner + IVec3::new(12, 2, 1), paint);
    g.set_rect(corner, corner + IVec3::new(2, 2, 12), paint);
    [corner, corner + IVec3::new(12, 2, 12)]
}

fn main() -> io::Result<()> {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut world = PhysicsWorld::new(Config::default())?;
    let mut district = Destruction::new(DestructionBudget {
        max_resident_cells: 512,
        max_cut_cells: 128,
        ..DestructionBudget::default()
    })?;
    let stone = MasonryMaterial {
        mass_kg: 0.1,
        compression_n: 1000.,
        tension_n: 800.,
    };
    let config = StructureConfig::new(stone, 32);
    let bounds = build(&mut scene, grid, 121);
    let other = build(&mut scene, grid, 510);
    let a = district.register_structure(&scene, grid, bounds, config.clone())?;
    let b = district.register_structure(&scene, grid, other, config)?;
    let paint = TerrainMaterials::default();
    let mut player = Anchor {
        center: DVec3::new(132., 1., 20.),
        radius: 2.,
    };
    let mut cut = false;
    let mut debris = Vec::new();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(10) {
        thread::sleep(Duration::from_millis(1));
        if !world.step(&scene, &[player])?.advanced {
            continue;
        }
        let tick = district.step(&mut world, &mut scene, &paint, &[player], &[])?;
        for release in tick.releases {
            println!(
                "Released {} voxels (body count {})",
                release.cells,
                release.bodies.len()
            );
            debris.extend(release.bodies);
        }
        if !cut && let Some(model) = district.model(a) {
            assert!(model.loose().is_empty() && district.model(b).is_none());
            println!(
                "Beam supported across the seam, {} structural cells",
                tick.resident_cells
            );
            scene
                .grid_mut(grid)
                .unwrap()
                .set_rect([121, 0, 31].into(), [123, 2, 31].into(), None);
            player.center.x = 521.;
            cut = true;
        }
        if tick.pending == 0
            && !debris.is_empty()
            && district.model(a).is_none()
            && district.model(b).is_some()
        {
            let cells: u32 = debris.iter().map(|p| p.shape.count()).sum();
            assert_eq!(cells, 13 * 3 * 2 + 3 * 3 * 9);
            println!("Arrived at the second building. All {cells} loose voxels accounted for.");
            return Ok(());
        }
    }
    Err(io::Error::other("district did not settle"))
}
