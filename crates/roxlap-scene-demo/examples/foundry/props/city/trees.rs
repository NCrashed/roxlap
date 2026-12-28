//! Shots release unsupported trees as rigid debris. The wave turns only
//! surviving wood and foliage into sprites, even outside physics anchors.
use super::{coast, eruption::arrival_at, height, paint};
use crate::{
    edit::Volume,
    props::{
        Works,
        stonework::{CHIP_RADIUS, TIMBER},
    },
};
use glam::{DVec3, IVec3};
use roxlap_physics::{PhysicsWorld, TerrainImpact, VoxelVolume};
use roxlap_render::Kv6;
use roxlap_scene::{Grid, GridId, Scene};
use std::{io, sync::Arc};

struct Tree {
    at: IVec3,
    grow: coast::Grow,
    tick: usize,
}

#[derive(Clone)]
pub(crate) struct Falling {
    pub root: IVec3,
    pub model: Arc<Kv6>,
    pub age: usize,
}

pub(crate) const FALL_TICKS: usize = 66;

pub(super) struct Grove {
    sites: Vec<Tree>,
    pub falling: Vec<Falling>,
}

impl Grove {
    pub fn new() -> Self {
        let mut sites = vec![];
        coast::trees(true, |x, y, grow| {
            let at = IVec3::new(x, y, height(x, y));
            sites.push(Tree {
                at,
                grow,
                tick: arrival_at(at.as_dvec3()),
            });
        });
        Self {
            sites,
            falling: Vec::new(),
        }
    }

    // A projectile cuts only a small mask. Check the surviving crown of
    // nearby trees without enabling global island searches on city masonry.
    pub fn hit(
        &self,
        world: &mut PhysicsWorld,
        grid: &mut Grid,
        works: &mut Works,
        hit: TerrainImpact,
    ) -> io::Result<()> {
        for tree in &self.sites {
            let delta = (tree.at - hit.cell).truncate().abs();
            // The pine trunk extends one voxel either side of the centre.
            if delta.max_element() > i32::from(CHIP_RADIUS) + 1 {
                continue;
            }
            if let Some((origin, mut cells)) = tree.release(grid) {
                cells.fill_material(TIMBER);
                let volume = Volume::debris(cells, grid.transform.voxel_world_size)?;
                let mass = volume.kg_per_cell * f64::from(volume.shape.count());
                let id = works.detach(world, grid.transform, origin, volume, DVec3::ZERO)?;
                // Transfer a fraction of the blow at the cut, not at the
                // centre of mass. Cap the speed even for a small broken tip.
                let impulse = (hit.impulse * 0.4).min(mass * 1.5) * crate::play::SCALE;
                let direction = grid.transform.rotation * -hit.normal.as_dvec3();
                world.apply_impulse_at(id, direction * impulse, hit.point)?;
            }
        }
        Ok(())
    }

    pub fn sweep(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        id: GridId,
        tick: usize,
        front: Option<&super::pressure::Front>,
    ) {
        self.falling.retain_mut(|tree| {
            tree.age += 1;
            tree.age < FALL_TICKS
        });
        for tree in self.sites.iter().filter(|tree| tree.tick == tick) {
            let trunk = tree.at.as_dvec3() - glam::DVec3::Z * 10.;
            if front.is_some_and(|f| f.exposure(trunk) < 0.035) {
                continue;
            }
            if let Some(model) = tree.detach(world, scene, id) {
                self.falling.push(Falling {
                    root: tree.at,
                    model: Arc::new(model),
                    age: 0,
                });
            }
        }
    }
}

impl Tree {
    fn spans(&self) -> Vec<roxlap_scene::ColumnSpan> {
        let mut spans = Vec::new();
        (self.grow)(&mut spans, self.at.x, self.at.y);
        spans
    }

    fn release(&self, grid: &mut Grid) -> Option<(IVec3, VoxelVolume)> {
        let top = self
            .spans()
            .iter()
            .filter(|s| (s.x, s.y) == (self.at.x, self.at.y))
            .map(|s| s.z0.min(s.z1))
            .min()?;
        let seed = (top..self.at.z)
            .map(|z| self.at.with_z(z))
            .find(|&p| grid.voxel_solid(p))?;
        // The pine roots reach two cells below grade. A chip can undercut
        // those too, so require a connection to soil beyond the root ball.
        crate::quarry::release(grid, seed, |p| p.z > self.at.z + 2)
    }

    fn detach(&self, world: &mut PhysicsWorld, scene: &mut Scene, id: GridId) -> Option<Kv6> {
        let grid = scene.grid(id)?;
        let mut cells = vec![];
        // Clip each column to its own slope. The tree generator also puts
        // roots below grade, and some crowns overhang a higher terrace.
        for c in self.spans() {
            let end = c.z0.max(c.z1).min(height(c.x, c.y) - 1);
            for z in c.z0.min(c.z1)..=end {
                let p = IVec3::new(c.x, c.y, z);
                // Keep foreign surfaces, including patches made by the player.
                if grid.voxel_solid(p)
                    && grid
                        .voxel_color(p)
                        .is_none_or(|v| v.rgb_part() == c.color.rgb_part())
                {
                    cells.push((p, c.color));
                }
            }
        }
        let model = sprite(self.at, &cells)?;
        let cut: Vec<_> = cells.into_iter().map(|(p, _)| p).collect();
        world.carve_cells(scene, id, &cut, |p| paint(coast::surface(p.x, p.y).rgb()));
        Some(model)
    }
}

// Use the root as pivot so there is no position jump on the handoff.
fn sprite(root: IVec3, cells: &[(IVec3, roxlap_scene::VoxColor)]) -> Option<Kv6> {
    let (mut lo, mut hi) = (cells.first()?.0, cells[0].0);
    for &(p, _) in cells {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let [nx, ny, nz] = (hi - lo + 1).as_uvec3().to_array();
    let index = |x, y, z| ((x * ny + y) * nz + z) as usize;
    let mut voxels = vec![None; (nx * ny * nz) as usize];
    for &(p, color) in cells {
        let [x, y, z] = (p - lo).as_uvec3().to_array();
        voxels[index(x, y, z)] = Some(color);
    }
    let mut model = Kv6::from_fn(nx, ny, nz, |x, y, z| voxels[index(x, y, z)]);
    let pivot = (root - lo).as_vec3();
    model.xpiv = pivot.x + 0.5;
    model.ypiv = pivot.y + 0.5;
    model.zpiv = pivot.z;
    Some(model)
}

#[test]
fn city_sweeps_both_species_and_never_resurrects_them() {
    use super::eruption::END;
    let (mut scene, _, _) = super::build().unwrap();
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (id, grid) = scene.grids_mut().next().unwrap();
    let mut grove = Grove::new();
    let at = grove.sites[0].at - IVec3::Z * 2;
    let marker = paint(0xf7_07_de);
    grid.set_voxel(at, None);
    grid.set_voxel(at, Some(marker));
    assert_eq!(grid.voxel_color(at), Some(marker));
    let mut count = 0;
    for tick in 0..END {
        grove.sweep(&mut world, &mut scene, id, tick, None);
        count += grove.falling.iter().filter(|t| t.age == 0).count();
    }
    let grid = scene.grid(id).unwrap();
    assert_eq!(count, grove.sites.len());
    assert!(count > 40);
    assert!(grove.falling.is_empty());
    assert_eq!(grid.voxel_color(at), Some(marker));
    for site in &grove.sites {
        assert!(grid.voxel_solid(site.at));
        assert!(
            !grid.voxel_solid(site.at - IVec3::Z * 20),
            "tree at {:?}",
            site.at
        );
    }
    for tick in 0..END {
        grove.sweep(&mut world, &mut scene, id, tick, None);
        assert!(grove.falling.is_empty(), "second fall at {tick}");
    }
}

#[test]
fn city_pine_keeps_one_connected_strip_but_releases_after_the_last_cut() {
    let (mut scene, _, _) = super::build().unwrap();
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (id, grid) = scene.grids_mut().next().unwrap();
    let grove = Grove::new();
    let tree = grove
        .sites
        .iter()
        .find(|tree| {
            let p = tree.at - IVec3::Z * 8;
            grid.voxel_solid(p + IVec3::X)
                && grid.voxel_solid(p - IVec3::X)
                && !grid.voxel_solid(p + IVec3::X * 2)
                && !grid.voxel_solid(p - IVec3::X * 2)
        })
        .unwrap();
    let at = tree.at - IVec3::Z * 8;
    let crown = tree.at - IVec3::Z * 21;
    let stump = at + IVec3::Z;
    assert!(grid.voxel_solid(crown) && grid.voxel_solid(stump));
    grid.set_rect(at - IVec3::new(1, 1, 0), at + IVec3::Y, None);
    assert!(tree.release(grid).is_none());
    assert!(grid.voxel_solid(crown));
    grid.set_rect(at + IVec3::new(1, -1, 0), at + IVec3::new(1, 1, 0), None);
    let (origin, cells) = tree.release(grid).unwrap();
    assert!(cells.voxel_solid(crate::edit::PIVOT + crown - origin));
    assert!(!grid.voxel_solid(crown) && grid.voxel_solid(stump));
    assert!(tree.release(grid).is_none());
    assert!(
        tree.detach(&mut world, &mut scene, id).is_some(),
        "wave can still take the stump"
    );
    assert!(tree.detach(&mut world, &mut scene, id).is_none());
}
