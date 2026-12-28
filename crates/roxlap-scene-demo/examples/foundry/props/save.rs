//! Durable tags and link roles. Body and joint handles are local to one world.
use super::{Kind, OnCut, Prop, Works};
use crate::edit::Volume;
use glam::IVec3;
use roxlap_physics::{
    DebrisStream, JointId, PhysicsWorld, TerrainChipping,
    checkpoint::{Reader, Writer},
};
use roxlap_scene::Scene;
use serde::{Deserialize, Serialize};
use std::io;

impl Kind {
    fn from_name(name: &str) -> io::Result<Self> {
        [
            Self::DECK,
            Self::GATE,
            Self::BELL,
            Self::CLAPPER,
            Self::GLASS,
            Self::STONE,
            Self::RAM,
            Self::CARGO,
            Self::BALANCE,
            Self::CHAIN,
            Self::WEIGHT,
            Self::DEBRIS,
            Self::BOMB,
        ]
        .into_iter()
        .find(|k| k.name == name)
        .ok_or_else(|| io::Error::other("unknown saved prop"))
    }
}

#[derive(Serialize, Deserialize)]
struct Links {
    cables: Vec<usize>,
    hinges: Vec<usize>,
    supports: Vec<(usize, IVec3, OnCut)>,
    latch: Option<usize>,
    bell: Option<usize>,
}

impl Links {
    fn capture(w: &Works, links: &[JointId]) -> Self {
        let index = |id: &JointId| links.iter().position(|v| v == id);
        Self {
            cables: w.cables.iter().filter_map(index).collect(),
            hinges: w.hinges.iter().filter_map(index).collect(),
            supports: w
                .supports
                .iter()
                .filter_map(|(id, p, rule)| Some((index(id)?, *p, *rule)))
                .collect(),
            latch: w.latch.as_ref().and_then(index),
            bell: w.bell.as_ref().and_then(index),
        }
    }

    fn install(self, w: &mut Works, links: &[JointId]) -> io::Result<()> {
        let at = |i: usize| {
            links
                .get(i)
                .copied()
                .ok_or_else(|| io::Error::other("missing saved joint"))
        };
        w.cables = self.cables.into_iter().map(at).collect::<io::Result<_>>()?;
        w.hinges = self.hinges.into_iter().map(at).collect::<io::Result<_>>()?;
        w.supports = self
            .supports
            .into_iter()
            .map(|(i, p, rule)| Ok((at(i)?, p, rule)))
            .collect::<io::Result<_>>()?;
        w.latch = self.latch.map(at).transpose()?;
        w.bell = self.bell.map(at).transpose()?;
        Ok(())
    }
}

impl Prop {
    fn load(world: &mut PhysicsWorld, input: &mut Reader) -> io::Result<Self> {
        let (name, fragment): (String, bool) = input.read()?;
        let kind = Kind::from_name(&name)?;
        let prop = world.load_voxels(input)?;
        let volume = Volume::fragment(prop.volume, prop.shape, prop.scale, prop.kg_per_cell);
        Ok(Self {
            id: prop.body,
            kind,
            fragment,
            volume,
        })
    }
}

impl Works {
    pub fn save_props(
        &self,
        world: &PhysicsWorld,
        stream: &DebrisStream<Kind>,
        out: &mut Writer,
    ) -> io::Result<()> {
        out.write(&self.props.len())?;
        let mut ids = Vec::new();
        for p in &self.props {
            let v = &p.volume;
            out.write(&(p.kind.name, p.fragment))?;
            world.save_voxels(p.id, &v.grid, &v.shape, v.kg_per_cell, out)?;
            ids.push(p.id);
        }
        let links = world.save_joints(&ids, out)?;
        out.write(&Links::capture(self, &links))?;
        stream.save(out, |kind| kind.name)
    }

    pub fn load_props(
        &mut self,
        world: &mut PhysicsWorld,
        stream: &mut DebrisStream<Kind>,
        input: &mut Reader,
    ) -> io::Result<()> {
        for p in self.props.drain(..) {
            world.remove(p.id);
        }
        let mut ids = Vec::new();
        for _ in 0..input.read::<usize>()? {
            let prop = Prop::load(world, input)?;
            ids.push(prop.id);
            self.props.push(prop);
        }
        let links = world.load_joints(&ids, input)?;
        input.read::<Links>()?.install(self, &links)?;
        stream.load(input, |name: String| Kind::from_name(&name))
    }

    pub fn save_pile(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        out: &mut Writer,
    ) -> io::Result<()> {
        out.write(&self.rubble.is_some())?;
        if self.rubble.is_some() {
            // Publish all the islands of a cut spanning several deposits.
            while self.release_stone(world, scene, chips)? {}
            self.rubble
                .as_ref()
                .unwrap()
                .layer
                .save(scene, &chips.materials, out)?;
        }
        Ok(())
    }

    pub fn load_pile(
        &mut self,
        scene: &mut Scene,
        chips: &mut TerrainChipping,
        input: &mut Reader,
    ) -> io::Result<()> {
        if input.read::<bool>()? {
            let pile = self
                .rubble
                .as_mut()
                .ok_or_else(|| io::Error::other("this save requires rubble enabled"))?;
            pile.layer.load(scene, &mut chips.materials, input)?;
        }
        Ok(())
    }
}
