//! Foundry owns one slot per location. Restore into an isolated, freshly
//! configured playground. The caller swaps it in only after complete decoding.
use super::{Arcade, Experiment, Location, Playground, walker};
use glam::DVec3;
use roxlap_physics::{
    Anchor,
    checkpoint::{Reader, Writer},
};
use roxlap_scene::{GridId, Scene};
use serde::{Deserialize, Serialize};
use std::{io, path::Path};

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    location: Location,
    experiment: Experiment,
    seed: Option<u32>,
    player: DVec3,
    yaw: f64,
    pitch: f64,
    court_active: bool,
}

impl Playground {
    fn ground(&self) -> GridId {
        self.scene
            .grids()
            .find(|(id, _)| !self.works.is_rubble(*id))
            .unwrap()
            .0
    }

    pub fn save(&mut self, path: &Path) -> io::Result<()> {
        let mut out = Writer::create(path)?;
        out.write(&Header {
            version: 2,
            location: self.location,
            experiment: self.experiment,
            seed: self.arcade.as_ref().and_then(Arcade::seed),
            player: self.centre(),
            yaw: self.yaw,
            pitch: self.pitch,
            court_active: self.anchors.len() > 1,
        })?;
        out.write(&self.scene.save_snapshot())?;
        if let Some(arcade) = &self.arcade {
            arcade.save_damage(&mut out)?;
        }
        self.works
            .save_pile(&mut self.world, &mut self.scene, &mut self.chips, &mut out)?;
        self.works.save_props(&self.world, &self.debris, &mut out)?;
        out.commit()
    }

    pub fn load(location: Location, path: &Path) -> io::Result<Self> {
        let mut input = Reader::open(path)?;
        let header = Header::read(&mut input, location)?;
        let mut p = Self::open(location)?;
        p.restore_ground(&mut input, &header)?;
        p.works.load_pile(&mut p.scene, &mut p.chips, &mut input)?;
        p.works
            .load_props(&mut p.world, &mut p.debris, &mut input)?;
        input.finish()?;
        p.restore_player(&header)?;
        Ok(p)
    }

    fn restore_ground(&mut self, input: &mut Reader, header: &Header) -> io::Result<()> {
        let mut saved =
            Scene::load_snapshot_compact(&input.read::<Vec<u8>>()?).map_err(io::Error::other)?;
        let ground = self.ground();
        let base = saved
            .remove_grid(ground)
            .ok_or_else(|| io::Error::other("missing saved foundation"))?;
        if base.transform != self.scene.grid(ground).unwrap().transform {
            return Err(io::Error::other("misaligned saved foundation"));
        }
        *self.scene.grid_mut(ground).unwrap() = base;
        if let Some(arcade) = &mut self.arcade {
            if header.version == 1 {
                arcade.repair_legacy_ground(&mut self.scene);
            }
            arcade.rebind(&mut self.scene, header.seed)?;
            arcade.load_damage(input, header.version)?;
        }
        Ok(())
    }

    fn restore_player(&mut self, header: &Header) -> io::Result<()> {
        self.world.remove(self.walker);
        self.walker = walker(&mut self.world, header.player)?;
        // An explicit temple preset overrides the saved respawn point.
        if Location::selected() != Some(Location::Temple) {
            self.experiment = header.experiment;
        }
        self.yaw = header.yaw;
        self.pitch = header.pitch;
        self.anchors[0].center = header.player;
        if header.court_active {
            self.anchors.push(Anchor {
                center: Arcade::court_center(),
                radius: self.anchors[0].radius,
            });
        }
        Ok(())
    }
}

impl Header {
    fn read(input: &mut Reader, location: Location) -> io::Result<Self> {
        let header = input.read::<Header>()?;
        if !matches!(header.version, 1 | 2)
            || header.location != location
            || !header.player.is_finite()
            || !header.yaw.is_finite()
            || !header.pitch.is_finite()
        {
            return Err(io::Error::other("incompatible Foundry checkpoint"));
        }
        Ok(header)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_rejects_an_unsupported_version_before_loading_the_scene() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slot");
        let mut out = Writer::create(&path).unwrap();
        out.write(&Header {
            version: 3,
            location: Location::Temple,
            experiment: Experiment::Default,
            seed: None,
            player: DVec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            court_active: false,
        })
        .unwrap();
        out.commit().unwrap();
        let mut input = Reader::open(path).unwrap();
        assert!(Header::read(&mut input, Location::Temple).is_err());
    }
}
