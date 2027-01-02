//! Foundry owns one slot per location. Restore into an isolated, freshly
//! configured playground. The caller swaps it in only after complete decoding.
use super::{Arcade, Experiment, Location, Playground, walker};
use glam::DVec3;
use roxlap_physics::{
    Anchor,
    checkpoint::{Reader, SaveStats},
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

    #[cfg(test)]
    pub fn save(&mut self, path: &Path) -> io::Result<SaveStats> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.save_async(path, move |r| {
            let _ = tx.send(r);
        })?;
        rx.recv().map_err(io::Error::other)?
    }

    fn save_header(&self) -> Header {
        Header {
            version: Header::latest(self.location),
            location: self.location,
            experiment: self.experiment,
            seed: self.arcade.as_ref().and_then(Arcade::seed),
            player: self.centre(),
            yaw: self.yaw,
            pitch: self.pitch,
            court_active: self.location == Location::Temple && self.anchors.len() > 1,
        }
    }

    pub fn save_async(
        &mut self,
        path: &Path,
        done: impl FnOnce(io::Result<SaveStats>) + Send + 'static,
    ) -> io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut out = self.journal.begin(path)?;
        out.write(&self.save_header())?;
        // Settled rubble has its own streamed records below.
        let ground = self.ground();
        out.write_scene(&self.scene, |id| id == ground)?;
        self.save_objects(&mut out)?;
        self.journal.submit(out, done)
    }

    fn save_objects(&mut self, out: &mut roxlap_physics::checkpoint::Writer) -> io::Result<()> {
        if let Some(port) = &self.port {
            port.save(out)?;
        }
        if let Some(city) = &self.city {
            city.save(out)?;
        }
        if let Some(arcade) = &self.arcade {
            arcade.save_damage(out)?;
        }
        self.save_debris_and_water(out)
    }

    fn save_debris_and_water(
        &mut self,
        out: &mut roxlap_physics::checkpoint::Writer,
    ) -> io::Result<()> {
        // Drain any last water tick before snapshotting body velocities.
        let water = self
            .water
            .as_mut()
            .map(|w| w.save_world(&mut self.world, &self.scene))
            .transpose()?;
        self.works
            .save_pile(&mut self.world, &mut self.scene, &mut self.chips, out)?;
        self.works.save_props(&self.world, &self.debris, out)?;
        if let Some(record) = water {
            out.write(&record)?;
        }
        Ok(())
    }

    pub fn load(location: Location, path: &Path) -> io::Result<Self> {
        let mut input = Reader::open(path)?;
        let header = Header::read(&mut input, location)?;
        let mut p = Self::open(location)?;
        p.restore_ground(&mut input, &header)?;
        p.works.load_pile(&mut p.scene, &mut p.chips, &mut input)?;
        p.works
            .load_props(&mut p.world, &mut p.debris, &mut input)?;
        if location == Location::Breach {
            p.water = Some(crate::breach::Basin::new(&p.scene, Some(&input.read()?))?);
        }
        input.finish()?;
        p.restore_player(&header)?;
        Ok(p)
    }

    fn restore_ground(&mut self, input: &mut Reader, header: &Header) -> io::Result<()> {
        let mut saved = header.scene(input)?;
        let ground = self.ground();
        let base = saved
            .remove_grid(ground)
            .ok_or_else(|| io::Error::other("missing saved foundation"))?;
        if base.transform != self.scene.grid(ground).unwrap().transform {
            return Err(io::Error::other("misaligned saved foundation"));
        }
        *self.scene.grid_mut(ground).unwrap() = base;
        self.restore_structures(input, header)
    }

    fn restore_structures(&mut self, input: &mut Reader, header: &Header) -> io::Result<()> {
        if self.location == Location::Flood {
            self.port = Some(crate::props::city::flood::Port::load(
                &self.scene,
                input,
                header.version,
            )?);
        }
        if self.location == Location::Dune {
            self.city
                .as_mut()
                .unwrap()
                .load_tanit(&mut self.scene, input)?;
        }
        if self.location == Location::City {
            self.city = Some(super::City::load(&mut self.scene, input, header.version)?);
        }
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
    fn latest(location: Location) -> u32 {
        match location {
            Location::City => 7,
            Location::Flood => 5,
            _ => 3,
        }
    }

    fn scene(&self, input: &mut Reader) -> io::Result<Scene> {
        if self.version >= 3 {
            input.read_scene()
        } else {
            Scene::load_snapshot_compact(&input.read::<Vec<u8>>()?).map_err(io::Error::other)
        }
    }

    fn read(input: &mut Reader, location: Location) -> io::Result<Self> {
        let header = input.read::<Header>()?;
        if !(1..=Self::latest(location)).contains(&header.version)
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
    use roxlap_physics::checkpoint::Writer;
    #[test]
    fn old_workshop_upgrades_on_f5_and_a_repeat_reuses_all_terrain() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slot");
        let mut p = Playground::open(Location::Foundry).unwrap();
        let mut out = Writer::create(&path).unwrap();
        out.write(&Header {
            version: 2,
            location: p.location,
            experiment: p.experiment,
            seed: None,
            player: p.centre(),
            yaw: 0.75,
            pitch: 0.,
            court_active: false,
        })
        .unwrap();
        out.write(&p.scene.save_snapshot()).unwrap();
        p.works
            .save_pile(&mut p.world, &mut p.scene, &mut p.chips, &mut out)
            .unwrap();
        p.works.save_props(&p.world, &p.debris, &mut out).unwrap();
        out.commit().unwrap();
        drop(p);
        let mut loaded = Playground::load(Location::Foundry, &path).unwrap();
        assert_eq!(loaded.yaw, 0.75);
        let initial = loaded.save(&path).unwrap();
        assert!(initial.captured_chunks > 0);
        loaded.yaw = -1.;
        let next = loaded.save(&path).unwrap();
        assert_eq!(next.captured_chunks, 0);
        assert_eq!(next.written, 1);
        assert_eq!(Playground::load(Location::Foundry, &path).unwrap().yaw, -1.);
    }

    #[test]
    fn checkpoint_rejects_an_unsupported_version_before_loading_the_scene() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slot");
        let mut out = Writer::create(&path).unwrap();
        out.write(&Header {
            version: 4,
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
