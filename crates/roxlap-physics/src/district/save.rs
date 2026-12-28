//! Persist damage and the active frontier, never solver scratch space,
//! in-flight tasks, stale handles or transient external loads.
use super::{Destruction, GridId, IVec3, Site, io, voxel_split};
use crate::checkpoint::{Reader, Writer, damaged};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct State {
    grid: GridId,
    bounds: [IVec3; 2],
    damage: Vec<(IVec3, f64)>,
    frontier: Vec<IVec3>,
    wake_all: bool,
}

impl State {
    fn capture(s: &Site) -> Self {
        let frontier = if !s.ongoing {
            Vec::new()
        } else if s.scan.active() {
            s.scan.keys.clone()
        } else {
            s.roots.clone()
        };
        let mut damage = s.damage.clone();
        if s.staged_forces == 0
            && let Some(model) = &s.model
        {
            damage.retain(|(p, _)| !s.scan.keys.contains(&voxel_split(*p).0));
            damage.extend(model.damage_record());
        }
        damage.sort_unstable_by_key(|(p, _)| p.to_array());
        Self {
            grid: s.grid,
            bounds: s.bounds,
            damage,
            frontier,
            wake_all: s.wake_all,
        }
    }

    fn valid(&self, s: &Site) -> bool {
        self.grid == s.grid
            && self.bounds == s.bounds
            && self.damage.iter().all(|(p, d)| {
                p.cmpge(s.bounds[0]).all() && p.cmple(s.bounds[1]).all() && (0.0..=1.0).contains(d)
            })
            && self.frontier.iter().all(|k| {
                k.cmpge(voxel_split(s.bounds[0]).0).all()
                    && k.cmple(voxel_split(s.bounds[1]).0).all()
            })
    }

    fn install(self, s: &mut Site) {
        s.clear();
        s.forces.clear();
        s.damage = self.damage;
        s.roots = self.frontier;
        s.roots.retain(|k| s.catalog.iter().any(|(p, _)| k == p));
        s.wake_all = self.wake_all;
        s.ongoing = self.wake_all || !s.roots.is_empty();
    }
}

impl Destruction {
    /// Write one damage record per registration, including cold sites.
    /// Save scene geometry, material IDs and released bodies separately.
    ///
    /// # Errors
    /// Checkpoint serialization or write failure.
    pub fn save_damage(&self, out: &mut Writer) -> io::Result<()> {
        out.write(&self.sites.len())?;
        for site in &self.sites {
            out.write(&State::capture(site))?;
        }
        Ok(())
    }

    /// Restore after registering the same structures, in the same order,
    /// against the restored scene. Active collapses resume without anchors.
    ///
    /// # Errors
    /// Rejects incompatible registrations and corrupt data before applying it.
    pub fn load_damage(&mut self, input: &mut Reader) -> io::Result<()> {
        if input.read::<usize>()? != self.sites.len() {
            return Err(damaged());
        }
        let mut states = Vec::with_capacity(self.sites.len());
        for site in &self.sites {
            let state = input.read::<State>()?;
            if !state.valid(site) {
                return Err(damaged());
            }
            states.push(state);
        }
        for (site, state) in self.sites.iter_mut().zip(states) {
            state.install(site);
        }
        Ok(())
    }
}
