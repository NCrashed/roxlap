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
            let mut pose = self.frmval[base][i];
            if let Some(segment) = previous {
                pose = segment.blend(pose, &self.frmval, i);
            }
            self.kfaval[i] = current.blend(pose, &self.frmval, i);
        }
    }
}

impl Seq {
    /// Index reached on crossing this key. A jump to itself stops playback.
    fn destination(self, index: usize) -> Option<usize> {
        if self.frm >= 0 {
            return Some(index);
        }
        let target = (!self.frm) as usize;
        (target != index).then_some(target)
    }
}

fn advance(seq: &[Seq], mut time: i32, mut remaining: i32) -> i32 {
    let mut index = kfatime2seq(seq, time);
    while remaining > 0 {
        let next = index + 1;
        let Some(key) = seq.get(next) else { break };
        let delta = key.tim - time;
        if delta <= 0 {
            break;
        }
        if remaining < delta {
            return time + remaining;
        }
        let Some(target) = key.destination(next) else {
            break;
        };
        remaining -= delta;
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
            && let Some(target) = upper.destination(next)
        {
            // A jump changes the destination pose, but its own timestamp
            // still marks the end of the segment.
            segment.end = seq[target].frm as usize;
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
            pose.blend(frames[self.end][bone], self.weight)
        } else {
            pose
        }
    }
}

/// Voxlap's signed shldiv16 truncates toward zero before conversion to float.
fn fraction(time: i32, start: i32, end: i32) -> f32 {
    let span = end - start;
    if span == 0 {
        return 0.0;
    }
    let fixed = ((i64::from(time - start) << 16) / i64::from(span)) as i32;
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
}
