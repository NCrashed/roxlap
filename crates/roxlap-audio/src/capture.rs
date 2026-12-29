//! A passive tap after the sends, listener filters and silence guard.
//! Attach and retire queues on the host. The audio callback never waits,
//! allocates, frees an old ring or touches a file.
use rtrb::{Consumer, Producer, RingBuffer};

const FRAMES: usize = 128;

/// A consecutive run of stereo samples from the output mixer.
pub struct MixBlock {
    start: u64,
    rate: u32,
    len: usize,
    samples: [[f32; 2]; FRAMES],
}

impl MixBlock {
    /// Offset in stereo frames since this capture started. A gap means
    /// that the consumer fell behind and a block was discarded.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.start
    }

    /// The output device's rate, in frames per second.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Interleaved left/right frames, before device format conversion.
    #[must_use]
    pub fn stereo(&self) -> &[[f32; 2]] {
        &self.samples[..self.len]
    }
}

/// A bounded, single-reader stream. Drop it to stop copying the mix.
/// At 48 kHz it can absorb about two seconds of stalls.
pub struct MixCapture(Consumer<MixBlock>);

impl MixCapture {
    /// Take the oldest available block without waiting for the mixer.
    pub fn pop(&mut self) -> Option<MixBlock> {
        self.0.pop().ok()
    }
}

/// Host endpoint for opening single-reader mix streams.
pub struct MixControl {
    attach: Producer<Producer<MixBlock>>,
    retired: Consumer<Producer<MixBlock>>,
}

impl MixControl {
    /// Queue a new reader, replacing the previous one at the next buffer.
    /// Returns None if a request is pending or the output has closed.
    pub fn capture(&mut self) -> Option<MixCapture> {
        while self.retired.pop().is_ok() {}
        if self.attach.is_abandoned() || self.attach.is_full() {
            return None;
        }
        let (tx, rx) = RingBuffer::new(768);
        self.attach.push(tx).ok()?;
        Some(MixCapture(rx))
    }
}

/// Producer owned by a stereo output callback. Create one per device.
pub struct MixTap {
    requests: Consumer<Producer<MixBlock>>,
    release: Producer<Producer<MixBlock>>,
    current: Option<Producer<MixBlock>>,
    position: u64,
}

impl MixTap {
    /// Split the device endpoint from the host control before playback starts.
    #[must_use]
    pub fn new() -> (Self, MixControl) {
        let (attach, requests) = RingBuffer::new(1);
        let (release, retired) = RingBuffer::new(2);
        (
            Self {
                requests,
                release,
                current: None,
                position: 0,
            },
            MixControl { attach, retired },
        )
    }

    /// Keep a gap on the mix timeline when a device is replaced. Call
    /// before writing the first buffer on the new stream at the same rate.
    pub fn skip(&mut self, frames: u64) {
        if self.current.is_some() {
            self.position = self.position.saturating_add(frames);
        }
    }

    /// Start one callback. Pass the final left/right samples to the writer
    /// before device format conversion. Dropping it flushes the last run.
    pub fn buffer(&mut self, rate: u32) -> MixWriter<'_> {
        self.update();
        let start = self.position;
        MixWriter {
            tap: self,
            block: MixBlock {
                rate,
                start,
                len: 0,
                samples: [[0.; 2]; FRAMES],
            },
        }
    }

    fn update(&mut self) {
        if self.release.is_full() {
            return;
        }
        let next = self.requests.pop().ok();
        if next.is_some() || self.current.as_ref().is_some_and(Producer::is_abandoned) {
            if let Some(old) = self.current.take() {
                let _ = self.release.push(old);
            }
            self.current = next;
            self.position = 0;
        }
    }
}

/// A stack buffer for a single output callback.
pub struct MixWriter<'a> {
    tap: &'a mut MixTap,
    block: MixBlock,
}

impl MixWriter<'_> {
    /// Copy one stereo sample. A slow reader loses blocks without blocking playback.
    #[inline]
    pub fn push(&mut self, stereo: [f32; 2]) {
        if self.tap.current.is_none() {
            return;
        }
        self.block.samples[self.block.len] = stereo;
        self.block.len += 1;
        if self.block.len == FRAMES {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let Some(tx) = &mut self.tap.current else {
            return;
        };
        if self.block.len == 0 {
            return;
        }
        self.tap.position += self.block.len as u64;
        if !tx.is_full() {
            let _ = tx.push(MixBlock { ..self.block });
        }
        self.block.start = self.tap.position;
        self.block.len = 0;
    }
}

impl Drop for MixWriter<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn callbacks_preserve_stereo_partial_blocks_and_device_loss() {
        let (mut tap, mut control) = MixTap::new();
        tap.buffer(44100).push([9., 9.]);
        let mut reader = control.capture().unwrap();
        assert!(control.capture().is_none());
        {
            let mut buffer = tap.buffer(44100);
            for i in 0..129 {
                buffer.push([i as f32, -(i as f32)]);
            }
        }
        let block = reader.pop().unwrap();
        assert_eq!(
            (block.position(), block.sample_rate(), block.stereo().len()),
            (0, 44100, 128)
        );
        let tail = reader.pop().unwrap();
        assert_eq!(tail.position(), 128);
        assert_eq!(tail.stereo(), &[[128., -128.]]);
        assert!(reader.pop().is_none());
        tap.skip(44_100);
        tap.buffer(44100).push([0.75, 0.25]);
        let resumed = reader.pop().unwrap();
        assert_eq!(resumed.position(), 44_229);
        assert_eq!(resumed.stereo(), &[[0.75, 0.25]]);
        drop(tap);
        assert!(control.capture().is_none());
    }
}
