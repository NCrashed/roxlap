//! Held keys and brush timing belong to the window. Only discrete actions
//! and the latest movement reach the fixed-step simulation.
use crate::{live::Action, play::Controls};
use std::{
    collections::HashSet,
    time::{Duration, Instant},
};
use winit::{
    event::{MouseButton, MouseScrollDelta},
    keyboard::{KeyCode, PhysicalKey},
};

#[cfg(test)]
mod tests;

#[derive(Default)]
pub(super) struct Bindings {
    held: HashSet<KeyCode>,
    stroke: Option<(MouseButton, Instant)>,
}

impl Bindings {
    pub fn key(&mut self, key: PhysicalKey, down: bool) -> Option<KeyCode> {
        let PhysicalKey::Code(code) = key else {
            return None;
        };
        if !down {
            self.held.remove(&code);
            return None;
        }
        self.held.insert(code).then_some(code)
    }

    pub fn blur(&mut self) {
        self.held.clear();
        self.cancel_stroke();
    }

    pub fn cancel_stroke(&mut self) {
        self.stroke = None;
    }

    pub fn button(
        &mut self,
        button: MouseButton,
        pressed: bool,
        editing: bool,
        now: Instant,
    ) -> Option<Action> {
        if editing {
            return self.brush(button, pressed, now);
        }
        match (button, pressed) {
            (MouseButton::Right, true) => Some(Action::Fire(
                self.held.contains(&KeyCode::ShiftLeft) || self.held.contains(&KeyCode::ShiftRight),
            )),
            (MouseButton::Left, true) => Some(Action::Grab),
            (MouseButton::Left, false) => Some(Action::Drop),
            _ => None,
        }
    }

    fn brush(&mut self, button: MouseButton, pressed: bool, now: Instant) -> Option<Action> {
        if pressed && matches!(button, MouseButton::Left | MouseButton::Right) {
            self.stroke = Some((button, now + Duration::from_millis(330)));
            return Some(Action::Edit(button == MouseButton::Right));
        }
        if self.stroke.is_some_and(|(active, _)| active == button) {
            self.cancel_stroke();
        }
        None
    }

    pub fn repeat(&mut self, now: Instant) -> Option<Action> {
        let (button, next) = self.stroke.as_mut()?;
        if now < *next {
            return None;
        }
        // Issue at most one edit after a slow frame.
        *next = now + Duration::from_millis(115);
        Some(Action::Edit(*button == MouseButton::Right))
    }

    pub fn motion(&self, controls: &mut Controls, elapsed: f64) -> (f64, f64) {
        use KeyCode::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp, KeyA, KeyD, KeyS, KeyW};
        let axis = |a, b| f64::from(self.held.contains(&a)) - f64::from(self.held.contains(&b));
        controls.forward = axis(KeyW, KeyS);
        controls.right = axis(KeyD, KeyA);
        let dive =
            self.held.contains(&KeyCode::ControlLeft) || self.held.contains(&KeyCode::ControlRight);
        controls.swim = f64::from(self.held.contains(&KeyCode::Space)) - f64::from(dive);
        (
            axis(ArrowRight, ArrowLeft) * elapsed * 1.8,
            axis(ArrowDown, ArrowUp) * elapsed * 1.4,
        )
    }
}

pub(super) fn scroll(delta: MouseScrollDelta) -> Action {
    Action::Scroll(match delta {
        MouseScrollDelta::LineDelta(_, y) => f64::from(y),
        MouseScrollDelta::PixelDelta(point) => point.y / 40.,
    })
}
