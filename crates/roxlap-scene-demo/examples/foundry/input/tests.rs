use super::*;
use MouseButton::{Left, Middle, Right};
use winit::{dpi::PhysicalPosition, keyboard::KeyCode::*};

#[test]
fn one_press_per_key_until_release_or_focus_loss() {
    let mut keys = Bindings::default();
    let b = PhysicalKey::Code(KeyB);
    assert_eq!(keys.key(b, true), Some(KeyB));
    assert_eq!(keys.key(b, true), None);
    assert_eq!(keys.key(b, false), None);
    assert_eq!(keys.key(b, true), Some(KeyB));
    keys.blur();
    assert_eq!(keys.key(b, true), Some(KeyB));
    assert_eq!(
        keys.key(
            PhysicalKey::Unidentified(winit::keyboard::NativeKeyCode::Unidentified),
            true
        ),
        None
    );
}

#[test]
fn both_shifts_fire_heavy_and_drag_ends_on_release() {
    let mut input = Bindings::default();
    let now = Instant::now();
    for shift in [ShiftLeft, ShiftRight] {
        assert!(matches!(
            input.button(Right, true, false, now),
            Some(Action::Fire(false))
        ));
        input.key(shift.into(), true);
        assert!(matches!(
            input.button(Right, true, false, now),
            Some(Action::Fire(true))
        ));
        assert!(input.button(Right, false, false, now).is_none());
        input.key(shift.into(), false);
    }
    assert!(matches!(
        input.button(Left, true, false, now),
        Some(Action::Grab)
    ));
    assert!(matches!(
        input.button(Left, false, false, now),
        Some(Action::Drop)
    ));
    assert!(input.button(Middle, true, false, now).is_none());
    assert!(input.repeat(now + Duration::from_secs(1)).is_none());
}

#[test]
fn a_stroke_fires_immediately_then_repeats_without_catching_up() {
    let mut input = Bindings::default();
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    assert!(matches!(
        input.button(Left, true, true, start),
        Some(Action::Edit(false))
    ));
    assert!(input.repeat(at(329)).is_none());
    assert!(matches!(input.repeat(at(330)), Some(Action::Edit(false))));
    assert!(input.repeat(at(444)).is_none());
    assert!(matches!(input.repeat(at(445)), Some(Action::Edit(false))));
    assert!(matches!(input.repeat(at(1000)), Some(Action::Edit(false))));
    assert!(input.repeat(at(1001)).is_none());
    assert!(input.button(Left, false, true, at(1002)).is_none());
    assert!(input.repeat(at(2000)).is_none());
}

#[test]
fn switching_buttons_replaces_the_stroke_and_blur_cancels_it() {
    let mut input = Bindings::default();
    let now = Instant::now();
    assert!(input.button(Middle, true, true, now).is_none());
    input.button(Left, true, true, now);
    assert!(matches!(
        input.button(Right, true, true, now),
        Some(Action::Edit(true))
    ));
    assert!(input.button(Left, false, true, now).is_none());
    assert!(matches!(
        input.repeat(now + Duration::from_secs(1)),
        Some(Action::Edit(true))
    ));
    input.blur();
    assert!(input.repeat(now + Duration::from_secs(2)).is_none());
}

#[test]
fn movement_uses_held_keys_and_preserves_pending_edges() {
    let mut input = Bindings::default();
    for k in [KeyW, KeyA, ArrowLeft, ArrowDown] {
        input.key(k.into(), true);
    }
    let mut controls = Controls {
        jump: true,
        ..Default::default()
    };
    let (x, y) = input.motion(&mut controls, 0.05);
    assert!((x + 0.09).abs() < 1e-10 && (y - 0.07).abs() < 1e-10);
    assert!(controls.forward > 0. && controls.right < 0. && controls.jump);
    for k in [KeyS, KeyD, ArrowRight, ArrowUp] {
        input.key(k.into(), true);
    }
    let (x, y) = input.motion(&mut controls, 0.05);
    assert!(x.abs() + y.abs() + controls.forward.abs() + controls.right.abs() < 1e-10);
}

#[test]
fn trackpad_and_wheel_use_the_same_scroll_units() {
    let lines = MouseScrollDelta::LineDelta(3., -1.5);
    let pixels = MouseScrollDelta::PixelDelta(PhysicalPosition::new(240., -60.));
    for delta in [pixels, lines] {
        let Action::Scroll(amount) = scroll(delta) else {
            panic!("expected scroll")
        };
        assert!((amount + 1.5).abs() < 1e-10);
    }
}

#[test]
fn vertical_swimming_is_held_and_clears_on_release_or_focus_loss() {
    let mut input = Bindings::default();
    let mut c = Controls::default();
    input.key(Space.into(), true);
    input.motion(&mut c, 0.);
    assert_eq!(c.swim, 1.);
    input.key(Space.into(), false);
    for code in [ControlLeft, ControlRight] {
        input.key(code.into(), true);
        input.motion(&mut c, 0.);
        assert_eq!(c.swim, -1.);
        input.blur();
        input.motion(&mut c, 0.);
        assert_eq!(c.swim, 0.);
    }
}
