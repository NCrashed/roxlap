use super::*;
use crate::{DebrisConfig, DebrisStatus};
use std::time::{Duration, Instant};

const CONFIG: DebrisConfig = DebrisConfig {
    prefetch: 4.,
    retain: 12.,
    max_in_flight: 1,
};
const HOME: Anchor = Anchor {
    center: DVec3::new(0., 1., 11.),
    radius: 2.,
};
const AWAY: Anchor = Anchor {
    center: DVec3::splat(900.),
    radius: 5.,
};

impl Court {
    fn pump(&mut self, anchors: &[Anchor]) -> io::Result<DebrisStatus> {
        self.pile
            .pump(&self.world, &mut self.scene, &mut self.materials, anchors)
    }

    fn drain(&mut self, anchors: &[Anchor]) -> DebrisStatus {
        let start = Instant::now();
        loop {
            let state = self.pump(anchors).unwrap();
            assert!(state.in_flight <= 1);
            if state.is_ready() && state.in_flight == 0 {
                return state;
            }
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn build_piles(&mut self, count: i32) {
        let sites = (0..count).map(|i| IVec3::new(i * 256, 0, 0));
        let base = self.scene.grid_mut(self.pile.base).unwrap();
        for at in sites.clone() {
            base.set_rect(at + 12 * IVec3::Z, at + IVec3::new(14, 15, 12), Some(RED));
        }
        for at in sites {
            for z in [11, 10, 9] {
                for x in (0..15).step_by(3) {
                    for y in 0..16 {
                        let pos = at + IVec3::new(x, y, z);
                        let mut stone = self.stone(pos.as_dvec3(), DQuat::IDENTITY);
                        assert!(self.settle(&mut stone));
                    }
                }
            }
        }
    }

    fn stack(&mut self) {
        for z in [11., 10.] {
            let mut stone = self.stone([-1., 1., z].into(), DQuat::IDENTITY);
            assert!(self.settle(&mut stone));
        }
    }
}

#[test]
fn disk_round_trip_keeps_a_stack_whole_across_chunk_seams() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Court::new();
    c.pile.enable_streaming_in(CONFIG, dir.path()).unwrap();
    c.stack();
    let id = c.pile.grid();
    let tip = IVec3::new(1, 1, 11);
    c.drain(&[AWAY, HOME]);
    assert_eq!(c.pile.len(), 2);
    c.drain(&[AWAY]);
    assert_eq!((c.pile.archived(), c.pile.len()), (2, 0));
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    assert_eq!(c.scene.grid(id).unwrap().chunk_count(), 0);
    assert_eq!(c.materials.at(id, tip), 0);
    assert!(c.wake().is_none());
    assert_eq!(c.pump(&[HOME, HOME]).unwrap().blocking, 1);
    c.drain(&[HOME]);
    assert_eq!(c.pile.archived(), 0);
    assert_eq!(c.pile.len(), 2);
    assert_eq!(c.scene.grid(id).unwrap().chunk_count(), 2);
    assert_eq!(c.materials.at(id, tip), 4);
    assert!(c.wake().is_none());
    let stone = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, tip)
        .unwrap()
        .unwrap();
    assert_eq!(stone.cells.len(), 3);
    assert!(
        stone
            .cells
            .iter()
            .any(|v| v.at == tip && v.color == GOLD && v.material == 4)
    );
    assert_eq!(c.wake().unwrap().pieces[0].cells[0].at.z, 10);
    assert!(c.wake().is_none());
    drop(c);
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[test]
fn dense_pile_retires_and_rebuilds_one_collider_with_buried_stones_intact() {
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.build_piles(1);
    c.load();
    let colliders = c.world.sim.colliders.len();
    let id = c.pile.grid();
    for _ in 0..2 {
        c.drain(&[AWAY]);
        assert_eq!(c.pile.archived(), 240);
        assert_eq!(c.scene.grid(id).unwrap().chunk_count(), 0);
        // Keep requesting the same terrain address so stale colliders are observable.
        c.load();
        assert_eq!(c.world.sim.colliders.len(), colliders - 1);
        c.drain(&[HOME]);
        assert_eq!(c.pile.len(), 240);
        assert!(c.wake().is_none());
        c.load();
        assert_eq!(c.world.sim.colliders.len(), colliders);
    }
    let at = IVec3::new(5, 6, 10);
    let stone = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
        .unwrap()
        .unwrap();
    assert!(
        stone
            .cells
            .iter()
            .any(|v| v.at == at && v.color == GOLD && v.material == 4)
    );
    let above = c.wake().unwrap();
    assert_eq!(above.pieces[0].cells[0].at.z, 9);
    assert!(c.wake().is_none());
    assert_eq!(c.pile.len(), 238);
}

#[test]
#[ignore = "32 piles of 240 stones, run with --release --ignored"]
fn travel_across_settled_rubble() {
    let dir = tempfile::tempdir().unwrap();
    let files = || dir.path().read_dir().unwrap().count();
    let mut c = Court::new();
    let config = DebrisConfig {
        max_in_flight: 4,
        ..CONFIG
    };
    c.pile.enable_streaming_in(config, dir.path()).unwrap();
    c.build_piles(32);
    assert_eq!(c.pile.len(), 7680);
    for visit in 0..128 {
        let at = IVec3::new((visit % 32) * 256 + 5, 6, 10);
        let here = Anchor {
            center: at.as_dvec3(),
            radius: 16.,
        };
        let start = Instant::now();
        loop {
            let status = c.pump(&[here]).unwrap();
            assert!(status.in_flight <= config.max_in_flight);
            if status.blocking == 0 {
                assert!(c.wake().is_none());
            }
            if status.is_ready() && status.in_flight == 0 && c.pile.len() == 240 {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(c.pile.archived(), 7440);
        let id = c.pile.grid();
        assert_eq!(c.scene.grid(id).unwrap().chunk_count(), 1);
        assert_eq!(c.materials.at(id, at), 4);
        // Installation queues file removal. No further pump is needed to finish it.
        while files() > 31 {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(files(), 31);
    }
    drop(c);
    assert_eq!(files(), 0);
}

#[test]
fn prefetch_can_be_cancelled_and_an_undercut_while_away_releases_bottom_first() {
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.stack();
    let near = Anchor {
        center: HOME.center + DVec3::X * 7.,
        ..HOME
    };
    let band = Anchor {
        center: HOME.center + DVec3::X * 13.,
        ..HOME
    };
    assert_eq!(c.pump(&[AWAY]).unwrap().in_flight, 1);
    assert_eq!(c.pump(&[HOME]).unwrap().blocking, 1);
    c.drain(&[AWAY]);
    assert_eq!(c.pile.archived(), 2);
    let status = c.pump(&[near]).unwrap();
    assert_eq!((status.pending, status.blocking), (1, 0));
    c.drain(&[AWAY]);
    assert_eq!(c.pile.archived(), 2);
    c.drain(&[near]);
    assert!(c.wake().is_none());
    c.drain(&[band]);
    assert_eq!(c.pile.len(), 2);
    c.drain(&[AWAY]);
    c.scene
        .grid_mut(c.pile.base)
        .unwrap()
        .set_voxel([1, 1, 12].into(), None);
    assert!(c.wake().is_none());
    c.drain(&[HOME]);
    for z in [11, 10] {
        assert_eq!(c.wake().unwrap().pieces[0].cells[0].at.z, z);
    }
    assert!(c.wake().is_none());
}

#[test]
fn unwritable_directory_retains_the_only_copy_and_can_still_restore_it() {
    let mut c = Court::new();
    let file = tempfile::NamedTempFile::new().unwrap();
    c.pile.enable_streaming_in(CONFIG, file.path()).unwrap();
    c.stack();
    assert_eq!(c.drain(&[]).memory_fallbacks, 1);
    assert_eq!(c.pile.archived(), 2);
    assert_eq!(c.drain(&[HOME]).memory_fallbacks, 0);
    assert_eq!(c.pile.len(), 2);
    assert!(c.wake().is_none());
}

#[test]
fn pending_cuts_cannot_be_archived_as_intact_stone() {
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.stack();
    c.scene
        .grid_mut(c.pile.grid())
        .unwrap()
        .set_voxel([0, 1, 11].into(), None);
    c.drain(&[AWAY]);
    assert_eq!(c.pile.archived(), 0);
    assert_eq!(c.wake().unwrap().pieces.len(), 2);
    assert_eq!(c.wake().unwrap().pieces.len(), 1);
    assert!(c.wake().is_none());
}

#[test]
fn damaged_record_never_publishes_a_prefix_and_can_be_retried() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Court::new();
    c.pile.enable_streaming_in(CONFIG, dir.path()).unwrap();
    c.stack();
    c.drain(&[]);
    let path = dir
        .path()
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let data = std::fs::read(&path).unwrap();
    let mut wrong = data.clone();
    wrong[12] ^= 1;
    let mut extra = data.clone();
    extra.push(0);
    for bytes in [&data[..10], &wrong[..], &extra[..]] {
        std::fs::write(&path, bytes).unwrap();
        let start = Instant::now();
        while let Ok(status) = c.pump(&[HOME]) {
            assert_eq!(status.blocking, 1);
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!((c.pile.len(), c.pile.archived()), (0, 2));
        assert_eq!(c.scene.grid(c.pile.grid()).unwrap().chunk_count(), 0);
    }
    std::fs::write(&path, data).unwrap();
    c.drain(&[HOME]);
    assert_eq!(c.pile.len(), 2);
    assert!(c.wake().is_none());
}

#[test]
fn landing_body_outside_the_anchor_pins_the_predicted_contact() {
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.stack();
    c.drain(&[]);
    let at = DVec3::new(0., 1., -10.);
    let mut sphere = crate::Body::ball(at, 0.5, 1.);
    sphere.velocity = DVec3::Z * 1350.;
    let id = c.world.spawn(sphere).unwrap();
    let a = Anchor {
        center: at,
        radius: 1.,
    };
    assert_eq!(c.pump(&[a]).unwrap().blocking, 1);
    c.drain(&[a]);
    assert_eq!(c.pile.len(), 2);
    assert!(c.wake().is_none());
    let start = Instant::now();
    while !c.world.step(&c.scene, &[a]).unwrap().advanced {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(c.world.body(id).unwrap().position.z < 10.);
}

#[test]
fn moving_and_rescaling_the_grid_keeps_prefetch_in_world_units() {
    let mut c = Court::new();
    c.stack();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.drain(&[]);
    let t = GridTransform {
        origin: [430., 300., 250.].into(),
        rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        voxel_world_size: 2.,
    };
    for id in [c.pile.grid(), c.pile.base] {
        c.scene.grid_mut(id).unwrap().transform = t;
    }
    let edge = t.origin + t.rotation * (DVec3::new(2., 1.5, 11.) * 2.);
    let at = |distance| Anchor {
        center: edge + DVec3::Y * distance,
        radius: 0.,
    };
    assert!(c.pump(&[HOME, at(5.)]).unwrap().is_ready());
    assert_eq!(c.pump(&[at(3.)]).unwrap().pending, 1);
    c.drain(&[at(3.)]);
    assert!(c.wake().is_none());
    assert_eq!(c.pile.len(), 2);
    c.drain(&[at(12.)]);
    assert_eq!(c.pile.len(), 2);
    c.drain(&[at(12.1)]);
    assert_eq!(c.pile.archived(), 2);
}

#[test]
fn independent_chunks_page_selectively_and_restore_the_latest_edit() {
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    let n = 24;
    let sites: Vec<_> = (0..n).map(|i| IVec3::new(i * 256 + 1, 1, 11)).collect();
    for &at in &sites {
        let below = at + IVec3::Z;
        c.scene
            .grid_mut(c.pile.base)
            .unwrap()
            .set_rect(below, below + 2 * IVec3::X, Some(RED));
    }
    for &at in &sites {
        let mut stone = c.stone(at.as_dvec3(), DQuat::IDENTITY);
        assert!(c.settle(&mut stone));
    }
    let grid = c.pile.grid();
    let last = Anchor {
        center: sites.last().unwrap().as_dvec3(),
        radius: 2.,
    };
    c.drain(&[HOME, last]);
    assert_eq!((c.pile.len(), c.pile.archived()), (2, n as usize - 2));
    assert_eq!(c.scene.grid(grid).unwrap().chunk_count(), 2);
    let at = sites[5];
    let mut overlap = c.stone(at.as_dvec3(), DQuat::IDENTITY);
    assert!(!c.settle(&mut overlap));
    c.world.remove(overlap.0);
    let visit = Anchor {
        center: at.as_dvec3(),
        radius: 2.,
    };
    c.drain(&[visit]);
    assert!(c.wake().is_none());
    c.drain(&[visit]);
    assert_eq!(c.pile.len(), 1);
    let old = c.scene.grid(grid).unwrap().chunk_version(voxel_split(at).0);
    let _ = c
        .pile
        .lift(&mut c.world, &mut c.scene, &mut c.materials, at)
        .unwrap()
        .unwrap();
    assert!(c.wake().is_none());
    let mut replacement = c.stone(at.as_dvec3(), DQuat::IDENTITY);
    replacement.1.set_material(IVec3::ZERO, 37);
    assert!(c.settle(&mut replacement));
    c.drain(&[]);
    c.drain(&[visit]);
    assert_eq!(c.materials.at(grid, at), 37);
    assert!(c.scene.grid(grid).unwrap().chunk_version(voxel_split(at).0) > old);
    assert_eq!(c.pile.len(), 1);
}

#[test]
fn invalid_requests_leave_a_live_stream_usable() {
    let mut c = Court::new();
    c.stack();
    assert!(c.pump(&[AWAY]).unwrap().is_ready());
    assert!(
        c.pile
            .enable_streaming(DebrisConfig {
                retain: 4.,
                ..CONFIG
            })
            .is_err()
    );
    c.pile.enable_streaming(CONFIG).unwrap();
    assert!(
        c.pump(&[Anchor {
            radius: -1.,
            ..AWAY
        }])
        .is_err()
    );
    c.drain(&[]);
    assert!(c.pile.enable_streaming(CONFIG).is_err());
    c.drain(&[HOME]);
    assert_eq!(c.pile.len(), 2);
}

#[test]
fn checkpoint_keeps_a_cold_stack_even_when_the_store_or_load_is_in_flight() {
    use crate::checkpoint::{Reader, Writer};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stack");
    let mut c = Court::new();
    c.pile.enable_streaming(CONFIG).unwrap();
    c.stack();
    c.pump(&[]).unwrap();
    for anchors in [&[][..], &[HOME][..]] {
        if !anchors.is_empty() {
            assert_eq!(c.pump(anchors).unwrap().blocking, 1);
        }
        let mut writer = Writer::create(&path).unwrap();
        c.pile.save(&c.scene, &c.materials, &mut writer).unwrap();
        writer.commit().unwrap();
        assert_eq!(c.pile.archived(), 2);
    }
    drop(c);
    let mut other = Court::new();
    other.pile.enable_streaming(CONFIG).unwrap();
    let mut reader = Reader::open(&path).unwrap();
    other
        .pile
        .load(&mut other.scene, &mut other.materials, &mut reader)
        .unwrap();
    reader.finish().unwrap();
    assert_eq!(other.pile.archived(), 2);
    assert_eq!(
        other.scene.grid(other.pile.grid()).unwrap().chunk_count(),
        0
    );
    other
        .scene
        .grid_mut(other.pile.base)
        .unwrap()
        .set_voxel([1, 1, 12].into(), None);
    other.drain(&[HOME]);
    for z in [11, 10] {
        let cut = other.wake().unwrap();
        assert_eq!(cut.pieces[0].cells[0].at.z, z);
        assert!(
            cut.pieces[0]
                .cells
                .iter()
                .any(|v| v.color == GOLD && v.material == 4)
        );
    }
}

#[test]
fn checkpoint_restores_a_resident_stack_and_rejects_an_unreleased_cut() {
    use crate::checkpoint::{Reader, Writer};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stack");
    let mut c = Court::new();
    c.stack();
    let mut writer = Writer::create(&path).unwrap();
    c.pile.save(&c.scene, &c.materials, &mut writer).unwrap();
    writer.commit().unwrap();
    let tip = IVec3::new(1, 1, 11);
    c.scene
        .grid_mut(c.pile.grid())
        .unwrap()
        .set_voxel(tip, None);
    let mut writer = Writer::create(&path).unwrap();
    assert!(c.pile.save(&c.scene, &c.materials, &mut writer).is_err());
    drop(writer);
    let mut restored = Court::new();
    let mut reader = Reader::open(&path).unwrap();
    restored
        .pile
        .load(&mut restored.scene, &mut restored.materials, &mut reader)
        .unwrap();
    reader.finish().unwrap();
    assert_eq!(restored.pile.len(), 2);
    assert_eq!(restored.materials.at(restored.pile.grid(), tip), 4);
    assert!(restored.wake().is_none());
}
