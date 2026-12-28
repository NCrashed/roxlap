//! Handles of registered things, and the maps that resolve them. A handle that
//! outlived its target resolves to nothing instead of to a newer entry.
use std::marker::PhantomData;

/// Stable handle to a registered sprite model, returned (one per
/// [`SpriteSet::models`](crate::SpriteSet::models) entry, in order) by
/// [`SceneRenderer::set_sprites`](crate::SceneRenderer::set_sprites). Pass it to
/// [`refresh_sprite_model`](crate::SceneRenderer::refresh_sprite_model) to
/// re-register that model's geometry after a content edit — so callers
/// never track the positional `usize` index themselves. Opaque on
/// purpose: there is no arithmetic to do on it.
///
/// Also returned by [`SceneRenderer::add_sprite_model`](crate::SceneRenderer::add_sprite_model) for an
/// incrementally registered model, and accepted by
/// [`remove_sprite_model`](crate::SceneRenderer::remove_sprite_model). A handle
/// to a removed model is **stale**: it resolves to nothing, so passing
/// it anywhere is a safe no-op. [`SceneRenderer::set_sprites`](crate::SceneRenderer::set_sprites) makes all
/// earlier handles stale.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SpriteModelId {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
}

/// Stable handle to a **dynamically added** sprite instance — the result
/// of [`SceneRenderer::add_sprite_instance`](crate::SceneRenderer::add_sprite_instance), passed to
/// [`remove_sprite_instance`](crate::SceneRenderer::remove_sprite_instance).
///
/// Backends remove instances by swap (O(1)), which moves another instance
/// into the freed slot; this handle survives that because the facade keeps
/// the id↔slot mapping up to date. The generation guards against a stale
/// handle aliasing a recycled slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SpriteInstanceId {
    slot: u32,
    generation: u32,
}

/// Stable handle to a registered animated voxel clip (VCL.4) — the
/// result of [`SceneRenderer::add_voxel_clip`](crate::SceneRenderer::add_voxel_clip), passed to
/// [`add_clip_instance_posed`](crate::SceneRenderer::add_clip_instance_posed)
/// and [`remove_voxel_clip`](crate::SceneRenderer::remove_voxel_clip). Like
/// [`SpriteModelId`], a removed clip's handle is stale → a safe no-op.
/// Reset by [`set_sprites`](crate::SceneRenderer::set_sprites) (which drops the
/// dynamic + clip layers).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VoxelClipId {
    slot: u32,
    generation: u32,
}

/// Stable handle to a registered animated character (VCL.6) — the result
/// of [`SceneRenderer::add_character`](crate::SceneRenderer::add_character), advanced each frame with
/// [`advance_character`](crate::SceneRenderer::advance_character) and dropped with
/// [`remove_character`](crate::SceneRenderer::remove_character). Reset by
/// [`set_sprites`](crate::SceneRenderer::set_sprites).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CharacterId {
    slot: u32,
    generation: u32,
}

/// Stable handle to a registered **streaming** voxel clip (follow-up #3) —
/// the result of [`SceneRenderer::add_streaming_clip`](crate::SceneRenderer::add_streaming_clip), advanced with
/// [`set_streaming_clip_frame`](crate::SceneRenderer::set_streaming_clip_frame) and
/// dropped with
/// [`remove_streaming_clip`](crate::SceneRenderer::remove_streaming_clip). Reset by
/// [`set_sprites`](crate::SceneRenderer::set_sprites).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StreamingClipId {
    slot: u32,
    generation: u32,
}

/// Stable handle to a [`BillboardActor`](crate::SceneRenderer::add_billboard_actor)
/// — a high-level directional billboard managed by the renderer (it owns one
/// clip instance, picks the directional clip by view angle, and plays a
/// named-state animation). Reset by [`set_sprites`](crate::SceneRenderer::set_sprites);
/// a removed actor's handle is stale → a safe no-op.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BillboardActorId {
    slot: u32,
    generation: u32,
}

/// A handle made of a slot and the generation it was given out in.
pub(crate) trait SlotHandle: Copy {
    fn mint(slot: u32, generation: u32) -> Self;
    fn parts(self) -> (u32, u32);
}

macro_rules! impl_slot_handle {
    ($($t:ty),+ $(,)?) => {$(
        impl SlotHandle for $t {
            fn mint(slot: u32, generation: u32) -> Self {
                Self { slot, generation }
            }
            fn parts(self) -> (u32, u32) {
                (self.slot, self.generation)
            }
        }
    )+};
}

impl_slot_handle!(
    SpriteModelId,
    SpriteInstanceId,
    VoxelClipId,
    CharacterId,
    StreamingClipId,
    BillboardActorId,
);

/// Values whose slots are never reused, in the order the backend registered
/// them. `reset` starts a new epoch, so older handles go stale.
pub(crate) struct EpochSlotMap<I, T> {
    /// `None` once removed.
    slots: Vec<Option<T>>,
    epoch: u32,
    handle: PhantomData<I>,
}

impl<I, T> Default for EpochSlotMap<I, T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            epoch: 0,
            handle: PhantomData,
        }
    }
}

impl<I: SlotHandle, T> EpochSlotMap<I, T> {
    pub(crate) fn insert(&mut self, value: T) -> I {
        let slot = self.slots.len() as u32;
        self.slots.push(Some(value));
        I::mint(slot, self.epoch)
    }

    /// Insert what the backend just registered as `index`.
    pub(crate) fn insert_at(&mut self, index: usize, value: T) -> I {
        debug_assert_eq!(self.slots.len(), index);
        self.insert(value)
    }

    /// The backend index of a live entry.
    pub(crate) fn index(&self, id: I) -> Option<usize> {
        let (slot, generation) = id.parts();
        let index = slot as usize;
        (generation == self.epoch && self.at(index).is_some()).then_some(index)
    }

    pub(crate) fn at(&self, index: usize) -> Option<&T> {
        self.slots.get(index)?.as_ref()
    }

    pub(crate) fn get(&self, id: I) -> Option<&T> {
        self.at(self.index(id)?)
    }

    pub(crate) fn get_mut(&mut self, id: I) -> Option<&mut T> {
        let index = self.index(id)?;
        self.slots[index].as_mut()
    }

    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots.iter_mut().flatten()
    }

    pub(crate) fn remove(&mut self, id: I) -> Option<T> {
        let index = self.index(id)?;
        self.slots[index].take()
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        for slot in &mut self.slots {
            slot.take_if(|value| !keep(value));
        }
    }

    pub(crate) fn reset(&mut self) {
        self.slots.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }
}

/// Dynamic sprite instances. The backends keep them in a dense list and fill
/// a hole with the last one, so an instance's index changes over time.
#[derive(Default)]
pub(crate) struct InstanceSlotMap {
    /// Per slot: its generation and the instance's current index.
    slots: Vec<(u32, Option<usize>)>,
    /// The slot of each instance, in backend order.
    order: Vec<u32>,
    free: Vec<u32>,
}

impl InstanceSlotMap {
    /// Insert the instance the backend just added as `index`.
    pub(crate) fn insert(&mut self, index: usize) -> SpriteInstanceId {
        debug_assert_eq!(self.order.len(), index);
        let slot = self.free.pop().unwrap_or_else(|| {
            self.slots.push((0, None));
            (self.slots.len() - 1) as u32
        });
        self.order.push(slot);
        let entry = &mut self.slots[slot as usize];
        entry.1 = Some(index);
        SpriteInstanceId::mint(slot, entry.0)
    }

    pub(crate) fn index(&self, id: SpriteInstanceId) -> Option<usize> {
        let (generation, index) = *self.slots.get(id.slot as usize)?;
        index.filter(|_| generation == id.generation)
    }

    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns the index to `swap_remove` from every parallel list.
    pub(crate) fn remove(&mut self, id: SpriteInstanceId) -> Option<usize> {
        let index = self.index(id)?;
        let slot = self.order.swap_remove(index);
        self.release(slot);
        if let Some(&moved) = self.order.get(index) {
            self.slots[moved as usize].1 = Some(index);
        }
        Some(index)
    }

    pub(crate) fn reset(&mut self) {
        for slot in std::mem::take(&mut self.order) {
            self.release(slot);
        }
    }

    fn release(&mut self, slot: u32) {
        let (generation, index) = &mut self.slots[slot as usize];
        *generation = generation.wrapping_add(1);
        *index = None;
        self.free.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_handles_follow_swap_removes() {
        let mut map = InstanceSlotMap::default();
        // What a backend does with its dense list.
        let mut payloads: Vec<u32> = (0..6).collect();
        let mut live: Vec<_> = payloads
            .iter()
            .map(|&p| (map.insert(p as usize), p))
            .collect();

        // Two that move the last instance, then the last one itself.
        for victim in [2, 4, 5, 0] {
            let at = live.iter().position(|&(_, p)| p == victim).unwrap();
            let (id, _) = live.remove(at);
            let index = map.remove(id).unwrap();
            assert_eq!(payloads.swap_remove(index), victim);
            assert_eq!(map.index(id), None);
            assert_eq!(map.remove(id), None);
            for &(id, payload) in &live {
                assert_eq!(payloads[map.index(id).unwrap()], payload);
            }
        }
        assert_eq!(map.len(), 2);

        // A reused slot gets a new handle, also after a reset.
        let old = live[0].0;
        map.reset();
        assert_eq!(map.len(), 0);
        let new: Vec<_> = (0..6).map(|i| map.insert(i)).collect();
        assert_eq!(map.index(old), None);
        assert!(!new.contains(&old));
        assert!(
            new.iter()
                .enumerate()
                .all(|(i, &id)| map.index(id) == Some(i))
        );
    }

    #[test]
    fn removed_and_older_entries_stay_gone() {
        let mut map = EpochSlotMap::<VoxelClipId, char>::default();
        let (a, b) = (map.insert('a'), map.insert_at(1, 'b'));
        assert_eq!((map.index(a), map.index(b)), (Some(0), Some(1)));
        assert_eq!(map.remove(a), Some('a'));
        assert_eq!(map.get(a), None);
        assert_eq!(map.remove(a), None);
        assert_eq!(
            (map.get(b), map.at(0), map.at(1)),
            (Some(&'b'), None, Some(&'b'))
        );

        // Slots aren't reused, so the index stays the backend's.
        let c = map.insert('c');
        assert_eq!(map.index(c), Some(2));
        map.retain(|v| {
            *v = v.to_ascii_uppercase();
            *v != 'B'
        });
        assert_eq!((map.get(b), map.get(c)), (None, Some(&'C')));
        assert_eq!(map.values_mut().count(), 1);

        map.reset();
        assert_eq!(map.get(c), None);
        let again = map.insert('d');
        assert_eq!(map.index(again), Some(0));
        assert_eq!(map.get(a), None, "same slot, older epoch");
        assert_eq!(map.get(VoxelClipId::mint(99, 1)), None);
    }
}
