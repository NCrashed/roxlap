//! Foundry presets for the interactive window and benchmarks.
use roxlap_render::DynamicResolution;
use winit::keyboard::KeyCode;

pub(super) struct Settings {
    pub quality: DynamicResolution,
    pub shadows: bool,
    pub hud: bool,
}

impl Settings {
    pub fn key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Minus | KeyCode::NumpadSubtract => self.quality.manual(-1),
            KeyCode::Equal | KeyCode::NumpadAdd => self.quality.manual(1),
            KeyCode::Digit0 | KeyCode::Numpad0 => self.quality.resume(),
            KeyCode::KeyL => {
                self.shadows = !self.shadows;
                self.quality.reset_timing();
            }
            KeyCode::KeyH => self.hud = !self.hud,
            _ => {}
        }
    }
}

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

#[test]
fn display_shortcuts_cover_the_number_pad_and_preserve_unrelated_settings() {
    use winit::keyboard::KeyCode::*;
    for (down, up, auto) in [(Minus, Equal, Digit0), (NumpadSubtract, NumpadAdd, Numpad0)] {
        let mut view = Settings {
            quality: initial(false, false, false),
            shadows: false,
            hud: true,
        };
        view.key(down);
        assert_eq!(view.quality.height(), Some(270));
        assert!(!view.quality.automatic());
        view.key(up);
        assert_eq!(view.quality.height(), Some(360));
        view.key(auto);
        assert!(view.quality.automatic());
        assert!(!view.shadows && view.hud);
        view.key(KeyL);
        assert!(view.shadows && view.hud);
        view.key(KeyH);
        view.key(KeyW);
        assert!(view.shadows && !view.hud && view.quality.automatic());
    }
}
