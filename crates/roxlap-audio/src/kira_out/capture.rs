use crate::capture::{MixControl, MixTap};
use kira::{
    Frame,
    effect::{Effect, EffectBuilder},
};
pub(super) struct Tap;

impl EffectBuilder for Tap {
    type Handle = MixControl;
    fn build(self) -> (Box<dyn Effect>, MixControl) {
        let (tap, control) = MixTap::new();
        (Box::new(Output { tap, rate: 0 }), control)
    }
}

struct Output {
    tap: MixTap,
    rate: u32,
}

impl Effect for Output {
    fn init(&mut self, rate: u32, _: usize) {
        self.rate = rate;
    }
    fn on_change_sample_rate(&mut self, rate: u32) {
        self.rate = rate;
    }

    fn process(&mut self, frames: &mut [Frame], _: f64, _: &kira::info::Info) {
        let mut buffer = self.tap.buffer(self.rate);
        for frame in frames {
            buffer.push([frame.left, frame.right]);
        }
    }
}
