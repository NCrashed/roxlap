//! Stackless BVH for terrain shadow rays. Leaves point into the visible
//! instance buffer. Sorting the leaves never reorders the draw list.
use super::{SpriteInstanceGpu, SpriteModelMeta, SpriteRegistryResident, storage_dst_pod_cap};
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DVec3, Vec3};
use roxlap_formats::sprite::SPRITE_FLAG_NO_SHADOW_CAST;

const BRANCH: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    lo: [f32; 3],
    end: u32,
    hi: [f32; 3],
    instance: u32,
}

impl Node {
    fn leaf(id: u32, pose: &SpriteInstanceGpu, model: &SpriteModelMeta) -> Self {
        // A degenerate public transform must not hide a valid sibling.
        let (center, radius) =
            super::occupied::transformed_box(pose, model, [0.; 3], DMat3::IDENTITY)
                .unwrap_or((DVec3::ZERO, DVec3::splat(f64::from(f32::MAX))));
        Self {
            lo: (center - radius).as_vec3().to_array(),
            hi: (center + radius).as_vec3().to_array(),
            instance: id,
            end: 0,
        }
    }

    fn include(mut self, other: &Self) -> Self {
        self.lo = Vec3::from(self.lo).min(other.lo.into()).to_array();
        self.hi = Vec3::from(self.hi).max(other.hi.into()).to_array();
        self
    }
}

// Depth-first order lets the GPU jump to the first node beyond a missed
// subtree. Splitting at the median also bounds recursion for coincident chips.
fn emit(nodes: &mut Vec<Node>, leaves: &mut [Node]) {
    let i = nodes.len();
    let bounds = leaves[1..].iter().fold(leaves[0], Node::include);
    nodes.push(bounds);
    if leaves.len() > 1 {
        nodes[i].instance = BRANCH;
        let axis = (Vec3::from(bounds.hi) - Vec3::from(bounds.lo)).max_position();
        let key = |n: &Node| n.lo[axis] + n.hi[axis];
        let mid = leaves.len() / 2;
        leaves.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)));
        let (left, right) = leaves.split_at_mut(mid);
        emit(nodes, left);
        emit(nodes, right);
    }
    nodes[i].end = nodes.len() as u32;
}

#[derive(Default)]
pub(super) struct Casters {
    leaves: Vec<Node>,
    nodes: Vec<Node>,
    buffer: Option<wgpu::Buffer>,
}

impl Casters {
    pub fn invalidate(&mut self) {
        self.nodes.clear();
    }

    fn build(&mut self, visible: &[SpriteInstanceGpu], meta: &[SpriteModelMeta]) {
        self.leaves.clear();
        for (i, p) in visible.iter().enumerate() {
            if p.flags & SPRITE_FLAG_NO_SHADOW_CAST == 0 {
                self.leaves
                    .push(Node::leaf(i as u32, p, &meta[p.model_id as usize]));
            }
        }
        if !self.leaves.is_empty() {
            emit(&mut self.nodes, &mut self.leaves);
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let data = bytemuck::cast_slice(&self.nodes);
        if let Some(buf) = &self.buffer
            && buf.size() >= data.len() as u64
        {
            queue.write_buffer(buf, 0, data);
        } else {
            self.buffer = Some(storage_dst_pod_cap(
                device,
                "roxlap-gpu sprite casters",
                &self.nodes,
                (self.nodes.len() as u32).next_power_of_two(),
            ));
        }
    }
}

impl SpriteRegistryResident {
    pub(crate) fn shadow_nodes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(&wgpu::Buffer, u32)> {
        let tree = &mut self.casters;
        if tree.nodes.is_empty() {
            tree.build(&self.scratch.visible, &self.meta);
            if tree.nodes.is_empty() {
                return None;
            }
            tree.upload(device, queue);
        }
        Some((tree.buffer.as_ref()?, tree.nodes.len() as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_sprite_model, sprite_model::occupied::Occupied};
    use roxlap_formats::{VoxColor, kv6::Kv6};

    fn model() -> SpriteModelMeta {
        let kv = Kv6::from_fn(8, 8, 8, |x, y, z| {
            (x == 7 && y == 3 && z == 4).then_some(VoxColor(0x80_ff_80_40))
        });
        SpriteModelMeta {
            occupied: Occupied::from_model(&build_sprite_model(&kv)),
            pivot: [4.; 3],
            voxel_world_size: 2.,
            ..SpriteModelMeta::zeroed()
        }
    }

    fn pose(x: f32) -> SpriteInstanceGpu {
        SpriteInstanceGpu {
            inv_rot0: [0., -1., 0., 0.],
            inv_rot1: [-0.5, 0., 0., 0.],
            inv_rot2: [0., 0., 2., 0.],
            pos: [x, 20., 30.],
            ..SpriteInstanceGpu::zeroed()
        }
    }

    #[test]
    fn shadow_box_tracks_a_mirrored_scaled_voxel_away_from_its_pivot() {
        let leaf = Node::leaf(42, &pose(10.), &model());
        assert_eq!(leaf.instance, 42);
        for (i, (lo, hi)) in [(10., 12.), (4., 8.), (30., 31.)].into_iter().enumerate() {
            assert!(leaf.lo[i] < lo && leaf.lo[i] > lo - 0.001);
            assert!(leaf.hi[i] > hi && leaf.hi[i] < hi + 0.001);
        }
    }

    #[test]
    fn missed_subtrees_skip_to_the_next_sibling_and_keep_draw_ids() {
        let mut tree = Casters::default();
        let mut poses = [
            pose(100.),
            pose(50.),
            pose(0.),
            pose(10.),
            pose(10.),
            pose(110.),
        ];
        poses[1].flags = SPRITE_FLAG_NO_SHADOW_CAST;
        tree.build(&poses, &[model()]);
        assert_eq!(tree.nodes.len(), 9);
        // Trace a column of parallel rays through individual leaves,
        // overlapping chips, gaps and the hidden instance.
        let query = |x| {
            let mut ids = Vec::new();
            let mut index = 0;
            let mut visits = 0;
            while index < tree.nodes.len() {
                let n = tree.nodes[index];
                assert!((index + 1..=tree.nodes.len()).contains(&(n.end as usize)));
                visits += 1;
                if x < n.lo[0] || x > n.hi[0] {
                    index = n.end as usize;
                } else {
                    if n.instance != BRANCH {
                        ids.push(n.instance);
                    }
                    index += 1;
                }
            }
            ids.sort_unstable();
            (ids, visits)
        };
        assert_eq!(query(-1.), (vec![], 1));
        assert_eq!(query(1.).0, [2]);
        assert_eq!(query(11.).0, [3, 4]);
        assert_eq!(query(51.).0, []);
        assert_eq!(query(101.).0, [0]);
        assert_eq!(query(111.).0, [5]);
        tree.invalidate();
        tree.build(&poses[1..2], &[model()]);
        assert!(tree.nodes.is_empty());
    }
}
