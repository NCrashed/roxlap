//! Only detached solids opt in. Original doors, planks, mechanisms and scenery
//! keep their stable handles. A mounted or grabbed fragment is pinned by Rapier.
use super::{Kind, Prop, Works};
use crate::edit::Volume;
use roxlap_physics::{Anchor, Debris, DebrisState, DebrisStream, PhysicsWorld, RestoredDebris};
use std::io;

pub(super) struct Budget {
    max_debris: usize,
    pub min_shard_cells: Option<u32>,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_debris: 64,
            min_shard_cells: None,
        }
    }
}

impl Prop {
    fn restored(piece: RestoredDebris<Kind>) -> Self {
        let volume = Volume::fragment(piece.volume, piece.shape, piece.scale, piece.kg_per_cell);
        Self {
            id: piece.body,
            volume,
            kind: piece.tag,
            fragment: true,
        }
    }

    pub(super) fn debris(&mut self) -> Debris<'_, Kind> {
        Debris {
            body: self.id,
            volume: &mut self.volume.grid,
            shape: &self.volume.shape,
            kg_per_cell: self.volume.kg_per_cell,
            tag: self.kind,
        }
    }
}

impl Works {
    pub fn set_debris_budget(&mut self, max: usize) {
        self.budget.max_debris = max;
    }

    pub fn set_min_shard_cells(&mut self, min: u32) {
        self.budget.min_shard_cells = Some(min);
    }

    pub fn fragments(&self) -> usize {
        self.props.iter().filter(|p| p.fragment).count()
    }

    pub(super) fn chip_slots(&self) -> usize {
        self.budget.max_debris.saturating_sub(self.fragments())
    }

    pub fn debris_summary(&self, cold: usize) -> String {
        let live = self.fragments();
        let merged = self.rubble_count();
        let stones = self.cached_stones();
        if live + cold + merged + stones == 0 {
            return String::new();
        }
        format!(
            "   |   Debris   {} live   {} static   {cold} cached   {merged} merged   {stones} cached stones",
            live.saturating_sub(self.fixed),
            self.fixed
        )
    }

    pub fn stream_debris(
        &mut self,
        stream: &mut DebrisStream<Kind>,
        world: &mut PhysicsWorld,
        anchors: &[Anchor],
    ) -> io::Result<bool> {
        let status = stream.pump(world, anchors, |r| self.props.push(Prop::restored(r)))?;
        self.fixed = 0;
        for i in (0..self.props.len()).rev() {
            if !self.props[i].fragment {
                continue;
            }
            match stream.park(world, self.props[i].debris())? {
                DebrisState::Unloaded => {
                    self.props.swap_remove(i);
                }
                DebrisState::Static => self.fixed += 1,
                _ => {}
            }
        }
        Ok(status.blocking == 0)
    }
}
