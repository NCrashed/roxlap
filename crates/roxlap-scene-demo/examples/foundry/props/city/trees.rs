//! The grid owns standing trees. The wave turns only the surviving wood
//! and foliage into a short-lived sprite, even outside physics anchors.
use super::{coast, eruption::arrival_at, height, paint};
use glam::IVec3;
use roxlap_render::Kv6;
use roxlap_scene::Grid;
use std::sync::Arc;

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

    pub fn sweep(&mut self, grid: &mut Grid, tick: usize) {
        self.falling.retain_mut(|tree| {
            tree.age += 1;
            tree.age < FALL_TICKS
        });
        for tree in self.sites.iter().filter(|tree| tree.tick == tick) {
            if let Some(model) = tree.detach(grid) {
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
    fn detach(&self, grid: &mut Grid) -> Option<Kv6> {
        let mut spans = Vec::new();
        (self.grow)(&mut spans, self.at.x, self.at.y);
        let mut cells = vec![];
        // Clip each column to its own slope. The tree generator also puts
        // roots below grade, and some crowns overhang a higher terrace.
        for c in spans {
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
        grid.carve_cells_with_colfunc(&cut, |p| paint(coast::surface(p.x, p.y)));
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
    let grid = scene.grids_mut().next().unwrap().1;
    let mut grove = Grove::new();
    let at = grove.sites[0].at - IVec3::Z * 2;
    let marker = paint(0xf7_07_de);
    grid.set_voxel(at, None);
    grid.set_voxel(at, Some(marker));
    assert_eq!(grid.voxel_color(at), Some(marker));
    let mut count = 0;
    for tick in 0..END {
        grove.sweep(grid, tick);
        count += grove.falling.iter().filter(|t| t.age == 0).count();
    }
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
        grove.sweep(grid, tick);
        assert!(grove.falling.is_empty(), "second fall at {tick}");
    }
}
