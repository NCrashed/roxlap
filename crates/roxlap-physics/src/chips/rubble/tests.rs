use super::*;
use crate::{Anchor, Attachment, BodyId, Config, Joint, VoxelVolume};
use glam::{DQuat, DVec3, IVec3};
use roxlap_scene::{GridTransform, VoxColor};

const RED: VoxColor = VoxColor(0x80e0_4030);
const GOLD: VoxColor = VoxColor(0x80ff_c000);

struct Court {
    world: PhysicsWorld,
    scene: Scene,
    materials: TerrainMaterials,
    pile: RubbleLayer,
}

impl Court {
    fn new() -> Self {
        Self::with_policy(RubblePolicy::default())
    }

    fn with_policy(policy: RubblePolicy) -> Self {
        let mut scene = Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        scene
            .grid_mut(base)
            .unwrap()
            .set_rect([-8, -8, 12].into(), [8, 8, 13].into(), Some(RED));
        let pile = RubbleLayer::with_policy(&mut scene, base, policy).unwrap();
        Self {
            scene,
            pile,
            materials: TerrainMaterials::default(),
            world: PhysicsWorld::with_paged_terrain(Config::default()).unwrap(),
        }
    }

    fn stone(&mut self, pos: DVec3, rotation: DQuat) -> (BodyId, VoxelVolume) {
        let mut volume = VoxelVolume::default();
        for x in 0..3 {
            let at = IVec3::new(x, 0, 0);
            volume.set_voxel(at, Some(if x == 2 { GOLD } else { RED }));
            volume.set_material(at, 2 + x as u8);
        }
        let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        let id = self
            .world
            .spawn_voxels(pos, rotation, DVec3::ZERO, &shape, 1.)
            .unwrap();
        self.world.sim.bodies[id.0].sleep();
        (id, volume)
    }

    fn settle(&mut self, (body, volume): &mut (BodyId, VoxelVolume)) -> bool {
        let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        let fragment = Debris {
            body: *body,
            volume,
            shape: &shape,
            kg_per_cell: 1.,
            tag: (),
        };
        self.pile
            .try_settle(
                &mut self.world,
                &mut self.scene,
                &mut self.materials,
                &fragment,
                |p| p.z == 12,
            )
            .unwrap()
    }

    fn pack(&mut self, (body, volume): &mut (BodyId, VoxelVolume)) -> bool {
        let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        let fragment = Debris {
            body: *body,
            volume,
            shape: &shape,
            kg_per_cell: 1.,
            tag: (),
        };
        self.pile
            .try_pack(
                &mut self.world,
                &mut self.scene,
                &mut self.materials,
                &fragment,
                |p| p.z == 12,
            )
            .unwrap()
    }

    fn wake(&mut self) -> Option<TerrainFragments> {
        self.pile
            .release(&mut self.world, &mut self.scene, &mut self.materials)
            .unwrap()
    }

    fn load(&mut self) {
        let start = std::time::Instant::now();
        let anchor = Anchor {
            center: DVec3::ZERO,
            radius: 40.,
        };
        while !self.world.pump(&self.scene, &[anchor]).unwrap().is_ready() {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

#[test]
fn eighty_stones_share_one_static_box_and_reopen_individually() {
    let mut c = Court::new();
    c.scene.grid_mut(c.pile.base).unwrap().set_rect(
        [0, 0, 12].into(),
        [14, 15, 12].into(),
        Some(RED),
    );
    c.load();
    let bodies = c.world.sim.bodies.len();
    let colliders = c.world.sim.colliders.len();
    let mut stones = Vec::new();
    for x in (0..15).step_by(3) {
        for y in 0..16 {
            stones.push(c.stone([f64::from(x), f64::from(y), 11.].into(), DQuat::IDENTITY));
        }
    }
    assert_eq!(c.world.sim.bodies.len(), bodies + 80);
    assert_eq!(c.world.sim.colliders.len(), colliders + 80);
    for stone in &mut stones {
        // Model the same resting poses every time. Collider insertion can wake neighbours.
        c.world.sim.bodies[stone.0.0].sleep();
        assert!(c.settle(stone));
        if c.pile.len() == 1 {
            c.load();
        }
    }
    c.load();
    assert_eq!(c.world.sim.bodies.len(), bodies);
    assert_eq!(c.world.sim.colliders.len(), colliders + 1);
    assert_eq!(c.pile.len(), 80);
    let id = c.pile.grid();
    let layer = c.scene.grid(id).unwrap();
    let cell = IVec3::new(5, 1, 11);
    assert_eq!(layer.voxel_color(cell), Some(GOLD));
    assert_eq!(c.materials.at(id, cell), 4);
    assert!(!c.scene.grid(c.pile.base).unwrap().voxel_solid(cell));
    let shapes: Vec<_> = c
        .world
        .sim
        .colliders
        .iter()
        .filter(|(h, _)| c.world.terrain.owner(*h).is_some_and(|o| o.0 == id))
        .collect();
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0].1.shape().as_compound().unwrap().shapes().len(), 1);
    let bounds = shapes[0].1.compute_aabb();
    assert_eq!(
        bounds.maxs - bounds.mins,
        crate::raw(DVec3::new(15., 16., 1.))
    );
    assert!(c.wake().is_none());
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_voxel(cell + IVec3::Z, None);
    let cut = c.wake().unwrap();
    assert_eq!(cut.rebuilt_pages, 1);
    assert_eq!(cut.pieces.len(), 1);
    assert_eq!(cut.pieces[0].cells.len(), 3);
    assert_eq!(c.pile.len(), 79);
    let layer = c.scene.grid(id).unwrap();
    assert!(!layer.voxel_solid(cell));
    assert!(layer.voxel_solid(cell + IVec3::X));
    assert!(c.wake().is_none());
}

#[test]
fn cutting_a_rotated_deposit_across_a_seam_restores_only_the_surviving_islands() {
    let mut c = Court::new();
    let mut stone = c.stone(
        [0., -1., 11.].into(),
        DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
    );
    assert!(c.settle(&mut stone));
    let id = c.pile.grid();
    let at = IVec3::new(-1, 0, 11);
    assert_eq!(
        c.scene.grid(id).unwrap().voxel_color(at + IVec3::Y),
        Some(GOLD)
    );
    let mut chips = crate::TerrainChipping::default();
    chips.limits.loose = 0;
    chips.materials = std::mem::take(&mut c.materials);
    let g = c.scene.grid(id).unwrap();
    let chunk = voxel_split(at).0;
    let impact = crate::TerrainImpact {
        body: c
            .world
            .spawn(crate::Body::ball([0., 0., 4.].into(), 1., 1.))
            .unwrap(),
        grid: id,
        chunk,
        cell: at,
        normal: IVec3::NEG_Z,
        point: at.as_dvec3(),
        impulse: 50.,
        speed: 10.,
        scene: c.scene.instance(),
        version: g.chunk_version(chunk),
        transform: g.transform,
    };
    let cut = chips
        .apply(&mut c.world, &mut c.scene, &[impact], |material| {
            (material == 3).then_some(crate::ChipMaterial {
                threshold: 1.,
                radius: 0,
                joules_per_cell: 1.,
                pattern: &|_, _| FractureAction::Crush,
            })
        })
        .unwrap()
        .unwrap();
    assert_eq!(cut.dust.len(), 1);
    assert_eq!((cut.dust[0].at, cut.dust[0].material), (at, 3));
    c.materials = chips.materials;
    let cut = c.wake().unwrap();
    assert_eq!(cut.pieces.len(), 2);
    assert!(cut.pieces.iter().all(|p| p.loose && p.cells.len() == 1));
    let tip = cut
        .pieces
        .iter()
        .map(|p| &p.cells[0])
        .find(|c| c.at == at + IVec3::Y)
        .unwrap();
    assert_eq!((tip.color, tip.material), (GOLD, 4));
    for y in -1..=1 {
        assert!(!c.scene.grid(id).unwrap().voxel_solid(at.with_y(y)));
        assert_eq!(c.materials.at(id, at.with_y(y)), 0);
    }
    assert!(c.wake().is_none());
}

#[test]
fn undermining_the_paving_releases_a_stack_from_the_bottom_up() {
    let mut c = Court::new();
    for z in [11., 10.] {
        let mut stone = c.stone([1., 1., z].into(), DQuat::IDENTITY);
        assert!(c.settle(&mut stone));
    }
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_rect([1, 1, 12].into(), [3, 1, 13].into(), None);
    for z in [11, 10] {
        let cut = c.wake().unwrap();
        assert_eq!(cut.pieces[0].cells.len(), 3);
        assert_eq!(cut.pieces[0].cells[0].at.z, z);
    }
    assert!(c.pile.is_empty());
    assert!(c.wake().is_none());
}

#[test]
fn moving_pinned_unsupported_and_overlapping_bodies_are_left_alone() {
    let mut c = Court::new();
    let mut stone = c.stone([1., 1., 11.].into(), DQuat::IDENTITY);
    let id = stone.0;
    c.world.sim.bodies[id.0].wake_up(true);
    assert!(!c.settle(&mut stone));
    c.world.sim.bodies[id.0].sleep();
    c.world.sim.bodies[id.0].set_enabled(false);
    assert!(!c.settle(&mut stone));
    c.world.sim.bodies[id.0].set_enabled(true);
    let link = c
        .world
        .connect(
            Attachment::Local(id, DVec3::ZERO),
            Attachment::World([1., 1., 11.].into()),
            Joint::Ball,
        )
        .unwrap();
    c.world.sim.bodies[id.0].sleep();
    assert!(!c.settle(&mut stone));
    c.world.disconnect(link);
    c.world.sim.bodies[id.0].sleep();
    assert!(c.settle(&mut stone));
    for z in [11., 12., 6.] {
        let mut other = c.stone([2., 1., z].into(), DQuat::IDENTITY);
        assert!(!c.settle(&mut other));
        assert!(c.world.body(other.0).is_some());
    }
    assert_eq!(c.pile.len(), 1);
}

#[test]
fn demolition_of_an_entire_stone_never_duplicates_its_cells_or_its_neighbour() {
    use crate::{ChipLimits, TerrainDemolition};
    let mut c = Court::new();
    for x in [1., 4.] {
        let mut stone = c.stone([x, 1., 11.].into(), DQuat::IDENTITY);
        assert!(c.settle(&mut stone));
    }
    let grid = c.pile.grid();
    let line = (1..=3).map(|x| (IVec3::new(x, 1, 11), FractureAction::Detach(1)));
    let mut task = TerrainDemolition::new(
        &c.scene,
        grid,
        line,
        ChipLimits {
            loose: 0,
            ..ChipLimits::default()
        },
    )
    .unwrap();
    let cut = task
        .poll(&mut c.world, &mut c.scene, &c.materials, 32)
        .unwrap()
        .unwrap();
    assert_eq!(cut.pieces.len(), 1);
    let cells = &cut.pieces[0].cells;
    assert_eq!(cells.len(), 3);
    let end = cells.iter().find(|p| p.at.x == 3).unwrap();
    assert_eq!((end.material, end.color), (4, GOLD));
    assert!(c.wake().unwrap().pieces.is_empty());
    assert!(c.wake().is_none());
    assert_eq!(c.pile.len(), 1);
    assert_eq!(c.materials.at(grid, IVec3::new(1, 1, 11)), 0);
    assert_eq!(c.materials.at(grid, IVec3::new(4, 1, 11)), 2);
}

#[test]
fn replacing_the_material_map_rejects_edits_before_losing_any_stone() {
    let mut c = Court::new();
    let mut stone = c.stone([1., 1., 11.].into(), DQuat::IDENTITY);
    assert!(c.settle(&mut stone));
    let mut wrong = TerrainMaterials::default();
    assert!(
        c.pile
            .release(&mut c.world, &mut c.scene, &mut wrong)
            .is_err()
    );
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_voxel(IVec3::new(2, 1, 12), None);
    assert_eq!(c.wake().unwrap().pieces[0].cells.len(), 3);
}

#[test]
fn picking_a_buried_stone_frees_it_and_the_one_above() {
    let mut c = Court::new();
    for z in [11., 10.] {
        let mut stone = c.stone([1., 1., z].into(), DQuat::IDENTITY);
        assert!(c.settle(&mut stone));
    }
    let at = IVec3::new(1, 1, 11);
    let picked = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
        .unwrap()
        .unwrap();
    assert_eq!(picked.cells.len(), 3);
    assert!(picked.cells.iter().all(|v| v.at.z == 11));
    assert!(
        c.pile
            .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
            .unwrap()
            .is_none()
    );
    assert_eq!(c.wake().unwrap().pieces[0].cells[0].at.z, 10);
    assert!(c.wake().is_none());
}

#[test]
fn oblique_projection_rejects_a_thin_diagonal_but_handles_a_block() {
    let mut c = Court::new();
    let angle = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
    let mut thin = c.stone([0., 0., 11.].into(), angle);
    assert!(!c.settle(&mut thin));
    assert!(c.world.body(thin.0).is_some());
    let mut volume = VoxelVolume::default();
    for x in 0..10 {
        for y in 0..10 {
            volume.set_voxel([x, y, 0].into(), Some(GOLD));
        }
    }
    let pos = DVec3::new(0., -7., 11.);
    let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
    let id = c
        .world
        .spawn_voxels(pos, angle, DVec3::ZERO, &shape, 1.)
        .unwrap();
    c.world.sim.bodies[id.0].sleep();
    let mut block = (id, volume);
    assert!(!c.settle(&mut block));
    assert!(c.world.remove(thin.0));
    assert!(c.settle(&mut block));
    let layer = c.scene.grid(c.pile.grid()).unwrap();
    assert!(layer.voxel_solid([0, 0, 11].into()));
    assert!(!layer.voxel_solid([6, 6, 11].into()));
}

#[test]
fn passable_colours_cannot_replace_a_solid_or_hold_it_up() {
    let mut c = Court::new();
    let mut stone = c.stone([1., 1., 11.].into(), DQuat::IDENTITY);
    c.world.terrain.policy.passable = Some(|color| color == GOLD);
    assert!(!c.settle(&mut stone));
    stone.1.set_voxel(IVec3::new(2, 0, 0), Some(RED));
    let replace = |c: &mut Court, color| {
        let grid = c.scene.grid_mut(c.pile.base).unwrap();
        let lo = IVec3::new(1, 1, 12);
        let hi = IVec3::new(3, 1, 12);
        grid.set_rect(lo, hi, None);
        grid.set_rect(lo, hi, Some(color));
        assert_eq!(grid.voxel_color(lo), Some(color));
    };
    replace(&mut c, GOLD);
    assert!(!c.settle(&mut stone));
    replace(&mut c, RED);
    assert!(c.settle(&mut stone));
    replace(&mut c, GOLD);
    assert_eq!(c.wake().unwrap().pieces[0].cells.len(), 3);
}

mod packing;
mod streaming;

#[test]
fn packing_closes_small_gaps_and_keeps_each_layer_individually_editable() {
    let mut c = Court::new();
    let mut low = c.stone([0., 0., 12.].into(), DQuat::IDENTITY);
    assert!(!c.settle(&mut low));
    assert!(c.pack(&mut low));
    let mut high = c.stone([0., 0., 8.].into(), DQuat::IDENTITY);
    assert!(!c.settle(&mut high));
    assert!(c.pack(&mut high));
    let at = IVec3::new(2, 0, 10);
    assert_eq!(c.materials.at(c.pile.grid, at), 4);
    assert_eq!(
        c.scene.grid(c.pile.grid).unwrap().voxel_color(at),
        Some(GOLD)
    );
    let piece = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at + IVec3::Z)
        .unwrap()
        .unwrap();
    assert_eq!(piece.cells.len(), 3);
    assert_eq!(c.wake().unwrap().pieces[0].cells.len(), 3);
    assert!(c.pile.is_empty());
}

#[test]
fn packing_uses_parked_sleepers_but_never_grabs_or_suspended_flight() {
    let mut c = Court::new();
    let mut stone = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    let id = stone.0;
    c.world.sim.bodies[id.0].set_enabled(false);
    assert!(!c.pack(&mut stone));
    c.world.sim.bodies[id.0].set_enabled(true);
    let link = c
        .world
        .connect(
            Attachment::Local(id, DVec3::ZERO),
            Attachment::World([0., 0., 11.].into()),
            Joint::Ball,
        )
        .unwrap();
    c.world.sim.bodies[id.0].sleep();
    assert!(!c.pack(&mut stone));
    c.world.disconnect(link);
    c.world.sim.bodies[id.0].wake_up(true);
    assert!(!c.pack(&mut stone));
    let b = &mut c.world.sim.bodies[id.0];
    b.sleep();
    b.set_body_type(crate::rp::RigidBodyType::Fixed, false);
    assert!(!c.settle(&mut stone));
    assert!(c.pack(&mut stone));
    assert!(c.world.body(id).is_none());
}

#[test]
fn packing_stops_at_nonbearing_roofs_and_unsupported_air() {
    let mut c = Court::new();
    let mut high = c.stone([0., 0., 8.].into(), DQuat::IDENTITY);
    assert!(!c.pack(&mut high));
    c.scene.grid_mut(c.pile.base).unwrap().set_rect(
        [0, 0, 10].into(),
        [2, 0, 10].into(),
        Some(GOLD),
    );
    let mut above = c.stone([0., 0., 9.].into(), DQuat::IDENTITY);
    assert!(!c.pack(&mut above));
    assert!(c.pile.is_empty());
}

#[test]
fn packing_uses_real_contact_before_full_sleep_not_merely_low_velocity() {
    let mut c = Court::new();
    let mut stone = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    let id = stone.0;
    c.world.sim.bodies[id.0].wake_up(true);
    let center = DVec3::new(0., 0., 11.);
    let anchor = Anchor { center, radius: 5. };
    c.load();
    assert!(!c.pack(&mut stone));
    for _ in 0..80 {
        assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
        if c.world.body(id).unwrap().sleeping {
            break;
        }
        if c.pack(&mut stone) {
            return;
        }
    }
    panic!("no supported deposit before solver sleep");
}

#[test]
fn packing_a_diagonal_keeps_each_original_voxel_and_material_once() {
    let mut c = Court::new();
    let mut stone = c.stone(
        [0., 0., 11.].into(),
        DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4),
    );
    assert!(!c.settle(&mut stone));
    assert!(c.pack(&mut stone));
    let at = c.pile.stones[0].cells[0];
    let mut piece = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
        .unwrap()
        .unwrap();
    piece.cells.sort_by_key(|v| v.material);
    assert_eq!(
        piece
            .cells
            .iter()
            .map(|v| (v.material, v.color))
            .collect::<Vec<_>>(),
        [(2, RED), (3, RED), (4, GOLD)]
    );
}

#[test]
fn packing_never_glues_disconnected_source_islands() {
    let mut c = Court::new();
    let mut stone = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    stone.1.set_voxel(IVec3::X, None);
    assert!(!c.pack(&mut stone));
    assert!(c.world.body(stone.0).is_some());
}

#[test]
fn packing_preserves_a_rotated_mixed_slab_and_stops_at_two_cells() {
    let mut c = Court::new();
    let mut volume = VoxelVolume::default();
    for x in 0..10 {
        for y in 0..10 {
            let p = IVec3::new(x, y, 0);
            volume.set_voxel(p, Some(GOLD));
            volume.set_material(p, (10 * x + y) as u8);
        }
    }
    let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
    let body = c
        .world
        .spawn_voxels(
            [0., -7., 9.].into(),
            DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4),
            DVec3::ZERO,
            &shape,
            1.,
        )
        .unwrap();
    c.world.sim.bodies[body.0].sleep();
    assert!(c.pack(&mut (body, volume)));
    assert_eq!(c.pile.voxel_count(), 100);
    let mut c = reload(&mut c);
    assert_eq!(c.pile.voxel_count(), 100);
    assert!(c.wake().is_none());
    let at = c.pile.stones[0].cells[0];
    let piece = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
        .unwrap()
        .unwrap();
    let mut ids: Vec<_> = piece.cells.iter().map(|v| v.material).collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..100).collect::<Vec<_>>());
    assert_eq!(c.pile.voxel_count(), 0);
}

fn reload(c: &mut Court) -> Court {
    use crate::checkpoint::{Reader, Writer};
    let slot = tempfile::tempdir().unwrap();
    let path = slot.path().join("slab");
    let mut writer = Writer::create(&path).unwrap();
    c.pile.save(&c.scene, &c.materials, &mut writer).unwrap();
    writer.commit().unwrap();
    let mut restored = Court::new();
    let mut reader = Reader::open(&path).unwrap();
    restored
        .pile
        .load(&mut restored.scene, &mut restored.materials, &mut reader)
        .unwrap();
    reader.finish().unwrap();
    restored
}

#[test]
fn terrain_policy_blocks_lifting_but_releases_an_undercut_diagonal() {
    let mut c = Court::with_policy(RubblePolicy::terrain());
    let mut diagonal = c.stone(
        [0., 0., 11.].into(),
        DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4),
    );
    assert!(c.pack(&mut diagonal));
    let at = c.pile.stones[0].cells[0];
    for _ in 0..3 {
        assert!(
            c.pile
                .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
                .unwrap()
                .is_none()
        );
        assert_eq!(c.pile.voxel_count(), 3);
    }
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_rect([-8, -8, 12].into(), [8, 8, 13].into(), None);
    let broken = c.wake().unwrap();
    assert_eq!(broken.pieces.len(), 1);
    assert_eq!(broken.pieces[0].cells.len(), 3);
    assert!(c.pile.is_empty());
}

#[test]
fn angular_limit_uses_grid_space_and_snaps_the_whole_object() {
    let mut c = Court::with_policy(RubblePolicy {
        max_angle_degrees: Some(5.),
        ..RubblePolicy::default()
    });
    let turn = DQuat::from_rotation_y(0.7);
    let mut t = GridTransform::identity();
    t.rotation = turn;
    t.origin = DVec3::new(12., -25., 42.);
    for id in [c.pile.grid, c.pile.base] {
        c.scene.grid_mut(id).unwrap().transform = t;
    }
    let pos = t.origin + turn * DVec3::new(1., -2., 11.);
    let mut bad = c.stone(pos, turn * DQuat::from_rotation_z(84.9_f64.to_radians()));
    assert!(!c.pack(&mut bad));
    assert!(!c.settle(&mut bad));
    assert!(c.world.body(bad.0).is_some());
    assert!(c.pile.is_empty());
    let mut good = c.stone(pos, turn * DQuat::from_rotation_z(85_f64.to_radians()));
    assert!(!c.pack(&mut good));
    assert!(c.world.remove(bad.0));
    assert!(c.pack(&mut good));
    for y in 0..3 {
        assert_eq!(
            c.materials.at(c.pile.grid, IVec3::new(0, y - 2, 11)),
            (y + 2) as u8
        );
    }
}

#[test]
fn strict_alignment_preserves_a_long_beam_instead_of_bending_the_ends() {
    let mut c = Court::with_policy(RubblePolicy {
        max_angle_degrees: Some(6.),
        ..RubblePolicy::default()
    });
    let mut v = VoxelVolume::default();
    for x in -18..=18 {
        v.set_voxel(IVec3::X * x, Some(GOLD));
    }
    let shape = v.bake(DVec3::ZERO, 1.).unwrap().unwrap();
    let id = c
        .world
        .spawn_voxels(
            [0., 0., 11.].into(),
            DQuat::from_rotation_z(5_f64.to_radians()),
            DVec3::ZERO,
            &shape,
            1.,
        )
        .unwrap();
    c.world.sim.bodies[id.0].sleep();
    assert!(c.pack(&mut (id, v)));
    let stone = &c.pile.stones[0];
    assert_eq!(stone.hi - stone.lo, IVec3::X * 36);
    assert_eq!(stone.cells.len(), 37);
}

#[test]
fn size_and_vertical_limits_leave_rejected_bodies_in_the_world() {
    let mut c = Court::with_policy(RubblePolicy {
        max_cells: 2,
        ..RubblePolicy::terrain()
    });
    let mut big = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    assert!(!c.pack(&mut big));
    assert!(!c.settle(&mut big));
    assert!(c.world.body(big.0).is_some());
    let mut c = Court::with_policy(RubblePolicy {
        max_cells: 3,
        max_vertical_shift: 1,
        ..RubblePolicy::terrain()
    });
    let mut high = c.stone([0., 0., 9.].into(), DQuat::IDENTITY);
    assert!(!c.pack(&mut high));
    assert!(c.world.body(high.0).is_some());
    let mut low = c.stone([0., 0., 10.].into(), DQuat::IDENTITY);
    assert!(c.pack(&mut low));
}

#[test]
fn invalid_policy_does_not_add_a_grid() {
    let mut c = Court::new();
    for policy in [
        RubblePolicy {
            max_vertical_shift: 3,
            ..RubblePolicy::terrain()
        },
        RubblePolicy {
            max_angle_degrees: Some(f64::NAN),
            ..RubblePolicy::terrain()
        },
        RubblePolicy {
            max_angle_degrees: Some(-1.),
            ..RubblePolicy::terrain()
        },
        RubblePolicy {
            max_angle_degrees: Some(46.),
            ..RubblePolicy::terrain()
        },
        RubblePolicy {
            max_cells: 0,
            ..RubblePolicy::terrain()
        },
    ] {
        assert!(RubbleLayer::with_policy(&mut c.scene, c.pile.base, policy).is_err());
        assert!(c.pile.set_policy(policy).is_err());
        assert_eq!(c.pile.policy(), RubblePolicy::default());
    }
    assert_eq!(c.scene.grids().count(), 2);
}

#[test]
fn changing_policy_keeps_existing_voxels_and_controls_lifting() {
    let mut c = Court::new();
    let mut stone = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    assert!(c.pack(&mut stone));
    let before = c.pile.stones[0].cells.clone();
    let at = before[0];
    c.pile
        .set_policy(RubblePolicy {
            max_cells: 1,
            ..RubblePolicy::terrain()
        })
        .unwrap();
    assert!(
        c.pile
            .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
            .unwrap()
            .is_none()
    );
    assert_eq!(c.pile.stones[0].cells, before);
    let mut next = c.stone([4., 0., 11.].into(), DQuat::IDENTITY);
    assert!(!c.pack(&mut next));
    c.pile.set_policy(RubblePolicy::default()).unwrap();
    assert!(c.pack(&mut next));
    assert!(
        c.pile
            .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
            .unwrap()
            .is_some()
    );
}

#[test]
fn sleep_only_policy_waits_through_quiet_contacts() {
    let mut c = Court::with_policy(RubblePolicy {
        require_sleep: true,
        ..RubblePolicy::terrain()
    });
    let mut stone = c.stone([0., 0., 11.].into(), DQuat::IDENTITY);
    let id = stone.0;
    c.world.sim.bodies[id.0].wake_up(true);
    let anchor = Anchor {
        center: [0., 0., 11.].into(),
        radius: 5.,
    };
    c.load();
    let mut quiet = false;
    for _ in 0..300 {
        assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
        if c.world.body(id).unwrap().sleeping {
            assert!(quiet);
            assert!(c.pack(&mut stone));
            return;
        }
        quiet |= c.world.quiet_on(id, c.pile.base, c.pile.grid);
        assert!(!c.pile.ready_to_pack(&c.world, id));
    }
    panic!("no sleep");
}

#[test]
fn rigid_repacking_preserves_shape_and_materials_through_repeated_lifts() {
    let mut c = Court::with_policy(RubblePolicy {
        max_angle_degrees: Some(5.),
        ..RubblePolicy::default()
    });
    let mut volume = VoxelVolume::default();
    for x in -18..=18 {
        let p = IVec3::X * x;
        volume.set_voxel(p, Some(if x == 18 { GOLD } else { RED }));
        volume.set_material(p, (x + 19) as u8);
    }
    for i in 0..12 {
        let shape = volume.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        let angle = DQuat::from_rotation_z((90. * f64::from(i) + 4.).to_radians());
        let id = c
            .world
            .spawn_voxels([0., 0., 11.].into(), angle, DVec3::ZERO, &shape, 1.)
            .unwrap();
        c.world.sim.bodies[id.0].sleep();
        assert!(c.pack(&mut (id, volume)));
        let at = c.pile.stones[0].cells[0];
        let mut piece = c
            .pile
            .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
            .unwrap()
            .unwrap();
        piece.cells.sort_by_key(|v| v.material);
        assert_eq!(piece.cells.len(), 37);
        let step = piece.cells[1].at - piece.cells[0].at;
        assert_eq!(step.length_squared(), 1);
        assert_eq!(piece.cells.last().unwrap().color, GOLD);
        let center = piece.cells[18].at;
        volume = VoxelVolume::default();
        for (index, v) in piece.cells.into_iter().enumerate() {
            let p = v.at - center;
            assert_eq!(p, step * (index as i32 - 18));
            assert_eq!(v.material, index as u8 + 1);
            volume.set_voxel(p, Some(v.color));
            volume.set_material(p, v.material);
        }
    }
}

#[test]
fn rounding_a_stone_must_not_push_out_its_neighbour() {
    let mut c = Court::new();
    c.load();
    c.world.sim.gravity = crate::rp::Vector::ZERO;
    // The true gap is 0.01. Rounding the bar left would embed the other
    // body 0.48 cells deep even though both were previously at rest.
    let mut bar = c.stone([0.49, 0., 11.].into(), DQuat::IDENTITY);
    let start = DVec3::new(-2.52, 0., 11.);
    let other = c.stone(start, DQuat::IDENTITY).0;
    c.world.sim.bodies[bar.0.0].sleep();
    assert!(c.pile.ready_to_pack(&c.world, bar.0));
    let installed = c.pack(&mut bar);
    c.load();
    let anchor = Anchor {
        center: DVec3::ZERO,
        radius: 40.,
    };
    for _ in 0..30 {
        assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
        let b = c.world.body(other).unwrap();
        assert!(b.velocity.length() < 1e-6);
        assert!(b.position.distance(start) < 1e-6);
    }
    assert!(!installed);
    assert!(c.world.body(bar.0).is_some());
    assert_eq!(c.pile.voxel_count(), 0);
}

#[test]
fn clearance_uses_the_final_height_and_allows_touching_and_empty_space() {
    let mut c = Court::new();
    let mut bar = c.stone([0., 0., 9.].into(), DQuat::IDENTITY);
    let ball = c
        .world
        .spawn(crate::Body::ball([0.5, 0.5, 11.5].into(), 0.3, 1.))
        .unwrap();
    c.world.sim.bodies[ball.0].set_enabled(false);
    assert!(
        !c.pack(&mut bar),
        "the gap correction intersects a suspended ball"
    );
    c.world.remove(ball);
    // This cube only touches the final top face. The ball's bounding
    // box clips the end corner of the bar but the sphere itself is clear.
    c.world
        .spawn(crate::Body::cuboid(
            [0.5, 0.5, 10.5].into(),
            DVec3::splat(0.5),
            1.,
        ))
        .unwrap();
    c.world
        .spawn(crate::Body::ball([3.2, 1.2, 11.5].into(), 0.25, 1.))
        .unwrap();
    assert!(c.pack(&mut bar));
    assert_eq!(c.pile.voxel_count(), 3);
}

#[test]
fn extending_a_page_keeps_unrelated_resting_supports() {
    let mut c = Court::new();
    let mut support = c.stone([1., 1., 11.].into(), DQuat::IDENTITY);
    assert!(c.pack(&mut support));
    c.load();
    let id = c.stone([1., 1., 10.].into(), DQuat::IDENTITY).0;
    c.world.sim.bodies[id.0].wake_up(true);
    let anchor = Anchor {
        center: DVec3::ZERO,
        radius: 40.,
    };
    for _ in 0..180 {
        assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
        if c.world.rest_debris(id, |grid, _| grid == c.pile.grid()) {
            break;
        }
    }
    assert!(
        c.world.resting_debris(id),
        "must start on a tracked support"
    );
    let mut far = c.stone([5., 7., 11.].into(), DQuat::IDENTITY);
    assert!(c.pack(&mut far));
    assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
    assert!(c.world.resting_debris(id), "changed an unrelated support");
    c.pile
        .lift(
            &mut c.world,
            &mut c.scene,
            &mut c.materials,
            IVec3::new(1, 1, 11),
        )
        .unwrap()
        .unwrap();
    c.load();
    assert!(c.world.step(&c.scene, &[anchor]).unwrap().advanced);
    assert!(!c.world.resting_debris(id));
}

#[test]
fn rounding_checks_the_tip_omitted_from_a_distant_proxy() {
    let mut c = Court::new();
    let mut elbow = VoxelVolume::default();
    for x in -3..0 {
        elbow.set_voxel(IVec3::X * x, Some(GOLD));
    }
    elbow.set_voxel(IVec3::new(-1, 1, 0), Some(GOLD));
    let shape = elbow.bake(DVec3::ZERO, 1.).unwrap().unwrap();
    let id = c
        .world
        .spawn_voxels(
            [0.46, 0., 11.].into(),
            DQuat::IDENTITY,
            DVec3::ZERO,
            &shape,
            1.,
        )
        .unwrap();
    assert!(
        c.world
            .simplify_debris_with_limit(id, &shape, std::num::NonZeroUsize::MIN)
    );
    let mut bar = c.stone([0.49, 1., 11.].into(), DQuat::IDENTITY);
    let merged = c.pack(&mut bar);
    assert!(c.world.set_voxel_shape(id, &shape, 1.).unwrap());
    assert!(!merged, "projection occupied the hidden tip");
    assert!(c.world.remove(id));
    c.world.sim.bodies[bar.0.0].sleep();
    assert!(c.pack(&mut bar));
}
