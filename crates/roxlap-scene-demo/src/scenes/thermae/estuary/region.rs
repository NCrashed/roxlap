//! The worker owns both the editable terrain and the fluid domain.
use super::{super::hall::paint, banks};
use glam::IVec3;
use roxlap_fluids::flow::{FULL, Fill, FluidWorld, Pos, SIDE, Species};
use roxlap_scene::{Scene, TerrainDelta, TerrainMirror, TerrainSync};
use std::{collections::BTreeSet, io, path::PathBuf};

pub(super) const HOME: [f64; 3] = [28., 53., 85.];
pub(super) const FAR: [f64; 3] = [144., 53., 85.];
const GRID: u64 = 0x4553_5455;
const VERSION: u64 = 1;

pub(super) fn window([x, y, z]: [f64; 3]) -> Option<i32> {
    if !(-96.0..128.).contains(&y) || !(32.0..272.).contains(&z) {
        return None;
    }
    Some((x / f64::from(SIDE)).floor() as i32)
}

pub(super) fn wanted(cam: [f64; 3]) -> BTreeSet<Pos> {
    let mut keys = BTreeSet::new();
    let Some(center) = window(cam) else {
        return keys;
    };
    for i in -4i32..=9 {
        if i.abs_diff(center) <= 5 {
            keys.extend([[i, 0, 9], [i, 1, 9]]);
        }
    }
    keys
}
#[derive(Clone, Copy)]
pub(super) enum Action {
    None,
    Breach,
    Edit { center: IVec3, build: bool },
    Save,
    Load,
    Reset,
}
pub(super) struct Change {
    pub replace: Option<TerrainMirror>,
    pub delta: TerrainDelta,
    pub message: &'static str,
    pub parked: usize,
}
pub(super) struct Region {
    scene: Scene,
    sync: TerrainSync,
    path: PathBuf,
}

impl Region {
    pub(super) fn start(path: PathBuf) -> io::Result<(Self, FluidWorld, TerrainMirror)> {
        let mut world = FluidWorld::for_grid(GRID);
        let mut scene = banks::build();
        let (sync, mirror) = scene.terrain_mirror([])?;
        let region = Self { scene, sync, path };
        region.follow(&mut world, HOME)?;
        for x in -60..=-3 {
            for y in 4..=27 {
                for z in 149..=157 {
                    world.add([x, y, z], Species::Water, FULL);
                }
            }
        }
        Ok((region, world, mirror))
    }
    fn follow(&self, w: &mut FluidWorld, cam: [f64; 3]) -> io::Result<()> {
        let (_, grid) = self
            .scene
            .grids()
            .next()
            .ok_or_else(|| io::Error::other("missing canal"))?;
        w.follow_grid(grid, 1, &wanted(cam))
    }

    fn load(&self, cam: [f64; 3]) -> io::Result<(Self, FluidWorld, TerrainMirror)> {
        let (mut w, bytes) = FluidWorld::load(&self.path, GRID, VERSION)?;
        let mut scene = Scene::load_snapshot_compact(&bytes).map_err(io::Error::other)?;
        if scene.grids().count() != 1 {
            return Err(io::Error::other("expected one canal grid"));
        }
        let (sync, mirror) = scene.terrain_mirror([])?;
        let region = Self {
            scene,
            sync,
            path: self.path.clone(),
        };
        region.follow(&mut w, cam)?;
        Ok((region, w, mirror))
    }

    fn brush(&mut self, w: &FluidWorld, center: IVec3, build: bool) -> &'static str {
        let radius = IVec3::splat(if build { 1 } else { 2 });
        let lo = (center - radius).max(IVec3::new(-63, 1, 144));
        let hi = (center + radius).min(IVec3::new(158, 30, 159));
        if !lo.cmple(hi).all() || !loaded(w, lo, hi) {
            return "Move closer to the canal";
        }
        if build && occupied(w, lo, hi) {
            return "Water in the way";
        }
        self.scene
            .grids_mut()
            .next()
            .unwrap()
            .1
            .set_rect(lo, hi, build.then(|| paint(0xff_cc_88)));
        if build { "Built" } else { "Dug" }
    }

    fn command(&mut self, w: &FluidWorld, action: Action) -> io::Result<&'static str> {
        Ok(match action {
            Action::Breach => {
                self.scene.grids_mut().next().unwrap().1.set_rect(
                    [-2, 10, 146].into(),
                    [2, 21, 157].into(),
                    None,
                );
                "Lock open"
            }
            Action::Edit { center, build } => self.brush(w, center, build),
            Action::Save => {
                if let Some(dir) = self.path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                w.checkpoint(&self.path, VERSION, &self.scene.save_snapshot())?;
                "Saved"
            }
            _ => "",
        })
    }

    fn replace_world(
        &mut self,
        w: &mut FluidWorld,
        (region, world, mirror): (Self, FluidWorld, TerrainMirror),
        message: &'static str,
    ) -> (Option<TerrainMirror>, &'static str) {
        *self = region;
        *w = world;
        (Some(mirror), message)
    }

    fn operate(
        &mut self,
        w: &mut FluidWorld,
        cam: [f64; 3],
        action: Action,
    ) -> io::Result<&'static str> {
        self.follow(w, cam)?;
        let status = self.command(w, action)?;
        if matches!(action, Action::Breach | Action::Edit { .. }) {
            self.follow(w, cam)?;
        }
        Ok(status)
    }

    pub(super) fn apply(
        &mut self,
        w: &mut FluidWorld,
        cam: [f64; 3],
        action: Action,
    ) -> io::Result<Change> {
        let (replace, message) = match action {
            Action::Load => self.replace_world(w, self.load(cam)?, "Loaded"),
            Action::Reset => self.replace_world(w, Self::start(self.path.clone())?, "Reset"),
            _ => {
                let status = self.operate(w, cam, action)?;
                (None, status)
            }
        };
        Ok(Change {
            replace,
            delta: self.sync.capture(&mut self.scene)?,
            message,
            parked: w.parked_pages(),
        })
    }
}
fn loaded(w: &FluidWorld, lo: IVec3, hi: IVec3) -> bool {
    let first = lo.x.div_euclid(SIDE);
    let last = hi.x.div_euclid(SIDE);
    (first..=last).all(|x| {
        (lo.y / SIDE..=hi.y / SIDE).all(|y| w.resident_pages().any(|key| key == [x, y, 9]))
    })
}
fn occupied(w: &FluidWorld, lo: IVec3, hi: IVec3) -> bool {
    (lo.x..=hi.x).any(|x| {
        (lo.y..=hi.y).any(|y| {
            (lo.z..=hi.z).any(|z| w.sample([x, y, z]).is_some_and(|s| s != Fill::default()))
        })
    })
}
