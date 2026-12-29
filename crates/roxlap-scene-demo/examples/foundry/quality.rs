//! Foundry presets for the interactive window and benchmarks.
use roxlap_render::DynamicResolution;

pub(super) fn initial(low_power: bool, native: bool, fixed: bool) -> DynamicResolution {
    let mut q = DynamicResolution::new(&[180, 216, 270, 360, 450, 540], 360, 60)
        .expect("valid Foundry resolution presets");
    if native {
        q.use_native();
    } else {
        if low_power {
            q.start_low();
        }
        if fixed {
            q.manual(0);
        }
    }
    q
}
