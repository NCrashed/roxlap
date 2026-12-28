//! A passive tap after the sends, listener filters and silence guard.
//! Attach and retire queues on the host. The audio callback never waits,
//! allocates, frees an old ring or touches a file.
use kira::{
    Frame,
    effect::{Effect, EffectBuilder},
};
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

pub(super) struct Control {
    attach: Producer<Producer<MixBlock>>,
    retired: Consumer<Producer<MixBlock>>,
}

impl Control {
    pub fn capture(&mut self) -> Option<MixCapture> {
        while self.retired.pop().is_ok() {}
        let (tx, rx) = RingBuffer::new(768);
        self.attach.push(tx).ok()?;
        Some(MixCapture(rx))
    }
}

pub(super) struct Tap;

impl EffectBuilder for Tap {
    type Handle = Control;
    fn build(self) -> (Box<dyn Effect>, Control) {
        let (attach, requests) = RingBuffer::new(1);
        let (release, retired) = RingBuffer::new(2);
        (
            Box::new(Output {
                requests,
                release,
                current: None,
                position: 0,
                rate: 0,
            }),
            Control { attach, retired },
        )
    }
}

struct Output {
    requests: Consumer<Producer<MixBlock>>,
    release: Producer<Producer<MixBlock>>,
    current: Option<Producer<MixBlock>>,
    position: u64,
    rate: u32,
}

impl Output {
    fn write(&mut self, frames: &[Frame]) {
        let Some(tx) = &mut self.current else { return };
        for chunk in frames.chunks(FRAMES) {
            let start = self.position;
            self.position += chunk.len() as u64;
            if tx.is_full() {
                continue;
            }
            let mut block = MixBlock {
                start,
                rate: self.rate,
                len: chunk.len(),
                samples: [[0.; 2]; FRAMES],
            };
            for (dst, s) in block.samples.iter_mut().zip(chunk) {
                *dst = [s.left, s.right];
            }
            let _ = tx.push(block);
        }
    }
}

impl Effect for Output {
    fn init(&mut self, rate: u32, _: usize) {
        self.rate = rate;
    }
    fn on_change_sample_rate(&mut self, rate: u32) {
        self.rate = rate;
    }

    fn on_start_processing(&mut self) {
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

    fn process(&mut self, frames: &mut [Frame], _: f64, _: &kira::info::Info) {
        self.write(frames);
    }
}
