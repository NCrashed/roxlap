//! Keyframe playback for KFA sprites and skeletal character clips.

use super::{KfaSprite, Seq};
use crate::xform::BoneXform;

impl KfaSprite {
    /// Advance playback by `ti` milliseconds and update child bone transforms.
    ///
    /// Negative sequence entries jump to another entry. Starting on such a
    /// marker blends from the pose at [`Self::okfatim`]. A previous time
    /// before the first key uses that key's pose. Both timelines use
    /// 16.16 fractions and [`BoneXform::blend`] for the local transforms.
    /// Root transforms and the host's previous animation time stay untouched.
    ///
    /// Files can hold bad indices: a jump past the sequence stops playback
    /// and a frame past the table plays the last one.
    ///
    /// Without both tables from [`Self::set_animation`] this is a no-op.
    pub fn animsprite(&mut self, ti: i32) {
        if self.seq.is_empty() || self.frmval.is_empty() {
            return;
        }

        self.kfatim = advance(&self.seq, self.kfatim, ti);
        let current = Segment::at(&self.seq, self.kfatim);
        let (base, previous) = current.source(&self.seq, self.okfatim);
        for (i, hinge) in self.hinges.iter().enumerate() {
            if hinge.parent < 0 {
                continue;
            }
            let mut pose = frame(&self.frmval, base)[i];
            if let Some(segment) = previous {
                pose = segment.blend(pose, &self.frmval, i);
            }
            self.kfaval[i] = current.blend(pose, &self.frmval, i);
        }
    }
}

fn frame(frames: &[Vec<BoneXform>], index: usize) -> &[BoneXform] {
    &frames[index.min(frames.len() - 1)]
}

/// Index reached on crossing a key. A jump to itself or past the sequence
/// stops playback.
fn destination(seq: &[Seq], index: usize) -> Option<usize> {
    let frm = seq[index].frm;
    if frm >= 0 {
        return Some(index);
    }
    let target = (!frm) as usize;
    (target != index && target < seq.len()).then_some(target)
}

fn advance(seq: &[Seq], mut time: i32, mut remaining: i32) -> i32 {
    let mut index = kfatime2seq(seq, time);
    while remaining > 0 {
        let next = index + 1;
        let Some(key) = seq.get(next) else { break };
        let delta = i64::from(key.tim) - i64::from(time);
        if delta <= 0 {
            break;
        }
        if i64::from(remaining) < delta {
            return time + remaining;
        }
        let Some(target) = destination(seq, next) else {
            break;
        };
        remaining -= delta as i32;
        index = target;
        time = seq[index].tim;
    }
    time
}

/// The current and previous timelines use the same bracketing rules.
/// A missing start denotes a cross-fade marker.
#[derive(Clone, Copy)]
struct Segment {
    start: Option<usize>,
    end: usize,
    weight: f32,
}

impl Segment {
    fn at(seq: &[Seq], time: i32) -> Self {
        let index = kfatime2seq(seq, time);
        let key = seq[index];
        let next = index + 1;
        let mut segment = Self {
            start: usize::try_from(key.frm).ok(),
            end: 0,
            weight: 0.0,
        };
        if let Some(&upper) = seq.get(next)
            && let Some(target) = destination(seq, next)
            && let Ok(end) = usize::try_from(seq[target].frm)
        {
            // A jump changes the destination pose, but its own timestamp
            // still marks the end of the segment. A jump to another jump
            // has no pose to blend to.
            segment.end = end;
            segment.weight = fraction(time, key.tim, upper.tim);
        }
        segment
    }

    fn source(self, seq: &[Seq], previous_time: i32) -> (usize, Option<Self>) {
        if let Some(frame) = self.start {
            return (frame, None);
        }
        let previous = Self::at(seq, previous_time);
        match previous.start {
            Some(frame) => (frame, Some(previous)),
            // A second marker resolves to its endpoint without another fade.
            None => (previous.end, None),
        }
    }

    fn blend(self, pose: BoneXform, frames: &[Vec<BoneXform>], bone: usize) -> BoneXform {
        if self.weight > 0.0 {
            pose.blend(frame(frames, self.end)[bone], self.weight)
        } else {
            pose
        }
    }
}

/// Voxlap's signed shldiv16 truncates toward zero before conversion to float.
fn fraction(time: i32, start: i32, end: i32) -> f32 {
    let [time, start, end] = [time, start, end].map(i64::from);
    if end == start {
        return 0.0;
    }
    let fixed = (((time - start) << 16) / (end - start)) as i32;
    fixed as f32 / 65536.0
}

/// The last key is always an upper bound, even after playback reaches it.
/// A single-key sequence holds index zero.
fn kfatime2seq(seq: &[Seq], time: i32) -> usize {
    seq[..seq.len() - 1]
        .partition_point(|key| key.tim <= time)
        .saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kfatime2seq_brackets_from_below() {
        let seq = vec![
            Seq { tim: 0, frm: 0 },
            Seq { tim: 100, frm: 1 },
            Seq { tim: 200, frm: 2 },
            Seq { tim: 300, frm: 3 },
        ];
        assert_eq!(kfatime2seq(&seq, 0), 0);
        assert_eq!(kfatime2seq(&seq, 99), 0);
        assert_eq!(kfatime2seq(&seq, 100), 1);
        assert_eq!(kfatime2seq(&seq, 250), 2);
        // Never returns the final index: the last entry is always the
        // *upper* bracket, so beyond it we stay on the last segment.
        assert_eq!(kfatime2seq(&seq, 9999), 2, "last segment's lower bracket");
    }

    /// One child bone. Frame `n` moves it to `x = n`.
    fn play(seq: &[(i32, i32)], ti: i32) -> f32 {
        let point = super::super::Point3 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        };
        let hinge = |parent| super::super::Hinge {
            parent,
            p: [point; 2],
            v: [point; 2],
            vmin: 0,
            vmax: 0,
            htype: 0,
            filler: [0; 7],
        };
        let mesh = || {
            let kv6 = crate::kv6::Kv6::from_fn(1, 1, 1, |_, _, _| None);
            crate::sprite::Sprite::axis_aligned(kv6, [0.0; 3])
        };
        let mut sprite = KfaSprite::new(vec![mesh(), mesh()], vec![hinge(-1), hinge(0)], [0.0; 3]);
        let frames = [0.0, 1.0].map(|x| {
            let mut pose = BoneXform::IDENTITY;
            pose.t[0] = x;
            vec![pose; 2]
        });
        let seq = seq.iter().map(|&(tim, frm)| Seq { tim, frm }).collect();
        sprite.set_animation(frames.to_vec(), seq);
        sprite.animsprite(ti);
        sprite.kfaval[1].t[0]
    }

    #[test]
    fn bad_indices_from_files_do_not_panic() {
        assert_eq!(play(&[(0, 0), (100, 9)], 50), 0.5, "past the frames");
        assert_eq!(play(&[(0, 1), (100, !9)], 500), 1.0, "past the sequence");
        assert_eq!(play(&[(0, !1), (50, !0)], 10), 0.0, "jump to a jump");
        assert_eq!(
            play(&[(0, 1), (50, !2), (60, !0)], 25),
            1.0,
            "jump to a jump"
        );
    }

    #[test]
    fn keys_can_span_the_whole_clock() {
        assert_eq!(play(&[(i32::MIN, 0), (i32::MAX, 1)], 0), 0.5);
    }
}
