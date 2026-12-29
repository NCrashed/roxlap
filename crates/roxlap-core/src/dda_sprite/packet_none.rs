//! Used where there is no packet version: every ray goes through
//! [`super::ray::first_solid`].

use glam::{Mat3, Vec3};

use super::SpriteDense;
use crate::camera_math::CameraState;
use crate::grid_walk::GridWalk;
use crate::opticast::OpticastSettings;

pub(super) type Packets<'a> = Unavailable;
pub(super) enum Unavailable {}
pub(super) enum Hits {}

impl Unavailable {
    pub(super) fn new(
        _: &SpriteDense,
        _: &CameraState,
        _: &OpticastSettings,
        _: Mat3,
        _: Vec3,
    ) -> Option<Self> {
        None
    }

    pub(super) fn cast8(&self, _: u32, _: u32) -> Option<Hits> {
        match *self {}
    }
}

impl Hits {
    pub(super) fn get(&self, _: usize) -> Option<GridWalk> {
        match *self {}
    }
}
