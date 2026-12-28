//! Animated characters: a skeleton with models and clips on its bones.
use crate::{
    Character, CharacterId, DynSpriteTransform, KfaSprite, MeshRef, SceneRenderer, Sprite,
    SpriteInstanceId, SpriteModelId, VoxelClipId, clips::ClipClock,
};
use roxlap_core::kfa_draw::{compose_attachment, solve_kfa_limbs};
use roxlap_formats::{character::ClipPlayback, xform::BoneXform};

struct AttachInst {
    bone: usize,
    local_offset: BoneXform,
    inst: SpriteInstanceId,
    /// `None` for a static mesh.
    clip: Option<ClipClock>,
}

pub(crate) struct CharInstance {
    skeleton: KfaSprite,
    /// Animation time below a millisecond, the skeleton's own unit.
    pending_ms: f64,
    attaches: Vec<AttachInst>,
    models: Vec<SpriteModelId>,
    clips: Vec<VoxelClipId>,
}

impl CharInstance {
    #[cfg(test)]
    pub(crate) fn bare(skeleton: KfaSprite) -> Self {
        Self {
            skeleton,
            pending_ms: 0.0,
            attaches: Vec::new(),
            models: Vec::new(),
            clips: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn time(&self) -> i32 {
        self.skeleton.kfatim
    }

    fn advance(&mut self, renderer: &mut SceneRenderer, dt: f64) {
        self.pending_ms += dt * 1000.0;
        let whole = self.pending_ms.trunc();
        self.pending_ms -= whole;
        self.skeleton.animsprite(whole as i32);
        self.place(renderer);
        for attach in &mut self.attaches {
            if let Some(clip) = &mut attach.clip {
                renderer.set_clip_instance_frame(attach.inst, clip.tick(dt));
            }
        }
    }

    /// Solve the skeleton and move everything attached to it.
    fn place(&mut self, renderer: &mut SceneRenderer) {
        solve_kfa_limbs(&mut self.skeleton);
        for attach in &self.attaches {
            let limb = &self.skeleton.limbs[attach.bone];
            let xf = attachment_transform(limb, &attach.local_offset);
            renderer.set_sprite_instance_transform(attach.inst, xf);
        }
    }
}

fn attachment_transform(limb: &Sprite, offset: &BoneXform) -> DynSpriteTransform {
    let (right, up, forward, pos) = compose_attachment(limb.s, limb.h, limb.f, limb.p, offset);
    DynSpriteTransform {
        pos,
        right,
        up,
        forward,
    }
}

impl SceneRenderer {
    /// Register an animated character (RKC v3): upload its meshes as sprite
    /// models + its embedded voxel clips as flipbooks, then spawn one
    /// renderer instance **per bone attachment** — a static mesh sits at
    /// its bone, a clip attachment plays back on its own clock. `clip`
    /// selects a skeletal animation clip to drive the bones (`None` =
    /// rest pose). Returns a [`CharacterId`]; advance it each frame with
    /// [`advance_character`](Self::advance_character).
    ///
    /// Like clips, this works before any [`set_sprites`](Self::set_sprites);
    /// a later `set_sprites` drops all registered characters.
    pub fn add_character(&mut self, ch: &Character, clip: Option<usize>) -> CharacterId {
        let models: Vec<_> = ch.meshes.iter().map(|m| self.add_sprite_model(m)).collect();
        // `None` for a clip that can't be decoded.
        let clips: Vec<_> = ch
            .voxel_clips
            .iter()
            .map(|c| Some(self.add_voxel_clip(&c.decode().ok()?)))
            .collect();
        let mut skeleton = ch.to_kfa_sprite(clip);
        solve_kfa_limbs(&mut skeleton);

        let mut attaches = Vec::new();
        for (bone, (limb, def)) in skeleton.limbs.iter().zip(&ch.bones).enumerate() {
            for attachment in &def.attachments {
                let xf = attachment_transform(limb, &attachment.local_offset);
                let spawned = match attachment.target {
                    MeshRef::Static(i) => models
                        .get(i)
                        .and_then(|&model| self.add_sprite_instance_posed(model, xf))
                        .map(|inst| (inst, None)),
                    MeshRef::Clip(i) => clips
                        .get(i)
                        .and_then(|&clip| self.spawn_attached_clip(clip?, xf, attachment.playback)),
                };
                if let Some((inst, clip)) = spawned {
                    attaches.push(AttachInst {
                        bone,
                        local_offset: attachment.local_offset,
                        inst,
                        clip,
                    });
                }
            }
        }
        self.characters.insert(CharInstance {
            skeleton,
            pending_ms: 0.0,
            attaches,
            models,
            clips: clips.into_iter().flatten().collect(),
        })
    }

    fn spawn_attached_clip(
        &mut self,
        clip: VoxelClipId,
        xf: DynSpriteTransform,
        playback: ClipPlayback,
    ) -> Option<(SpriteInstanceId, Option<ClipClock>)> {
        let inst = self.add_clip_instance_posed(clip, xf)?;
        let info = &self.clips.get(clip)?.info;
        let clock = ClipClock::new(
            &info.durations,
            info.loop_mode,
            playback.speed_q8,
            playback.start_phase_ms.into(),
        );
        Some((inst, Some(clock)))
    }

    /// Remove a character, dropping all its attachment instances **and**
    /// freeing the sprite models + voxel clips it registered. Returns
    /// `false` if `id` is stale.
    pub fn remove_character(&mut self, id: CharacterId) -> bool {
        let Some(character) = self.characters.remove(id) else {
            return false;
        };
        for attach in character.attaches {
            self.remove_sprite_instance(attach.inst);
        }
        // Only this character uses its models and clips.
        for model in character.models {
            self.remove_sprite_model(model);
        }
        for clip in character.clips {
            self.remove_voxel_clip(clip);
        }
        true
    }

    /// Advance a character by `dt` seconds: tick its skeletal animation +
    /// each clip attachment's clock, then re-pose every attachment
    /// (bone × local_offset) and select each clip's current frame. No-op on
    /// a stale id.
    pub fn advance_character(&mut self, id: CharacterId, dt: f64) {
        let mut characters = std::mem::take(&mut self.characters);
        if let Some(character) = characters.get_mut(id) {
            character.advance(self, dt);
        }
        self.characters = characters;
    }

    pub(crate) fn advance_characters(&mut self, dt: f64) {
        let mut characters = std::mem::take(&mut self.characters);
        for character in characters.values_mut() {
            character.advance(self, dt);
        }
        self.characters = characters;
    }

    /// Move/re-orient a character to a new world transform `xf` (the root
    /// limb's world pose) **without** ticking its animation or clip clocks —
    /// a teleport that holds the current animation frame (e.g. dragging a
    /// paused character in an editor). Re-solves the skeleton from the new
    /// root + re-poses every attachment; clip frames are left as-is. No-op on
    /// a stale id.
    pub fn set_character_world_transform(&mut self, id: CharacterId, xf: DynSpriteTransform) {
        let mut characters = std::mem::take(&mut self.characters);
        if let Some(character) = characters.get_mut(id) {
            let skeleton = &mut character.skeleton;
            skeleton.p = xf.pos;
            skeleton.s = xf.right;
            skeleton.h = xf.up;
            skeleton.f = xf.forward;
            character.place(self);
        }
        self.characters = characters;
    }
}
