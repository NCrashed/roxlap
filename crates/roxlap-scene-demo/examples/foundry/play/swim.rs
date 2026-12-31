//! Keep the same upright Rapier capsule and contacts on land and in water.
//! The stroke sets a horizontal target and a damped vertical impulse.
use super::{Controls, MASS, Playground, SCALE, WalkerDrive};
use glam::DVec3;
use roxlap_physics::{DT, WaterColumn};
use std::io;

impl Playground {
    fn pool(&self) -> Option<WaterColumn> {
        let port = self.port.as_ref()?;
        let at = self.centre();
        let c = port.sample(at)?;
        (c.bed_z - c.surface_z >= 20. && at.z >= c.surface_z - 1. && at.z < c.bed_z).then_some(c)
    }

    pub fn swimming(&self) -> bool {
        self.pool().is_some()
    }

    fn stroke(
        &mut self,
        input: &Controls,
        mut drive: WalkerDrive,
        pool: WaterColumn,
    ) -> io::Result<WalkerDrive> {
        let body = self.world.body(self.walker).unwrap();
        let depth = body.position.z - pool.surface_z;
        let dv = vertical(depth, body.velocity.z, input.swim);
        self.world
            .apply_impulse(self.walker, DVec3::Z * (dv * MASS))?;
        drive.target = drive.target * (2.5 / 3.6)
            + (pool.velocity.truncate() * 0.5).clamp_length_max(2. * SCALE);
        drive.ground_acceleration = 12. * SCALE;
        drive.air_acceleration = drive.ground_acceleration;
        Ok(drive)
    }

    pub(super) fn propel(&mut self, input: &Controls, jump: f64) -> io::Result<()> {
        let drive = self.motion(input);
        let (drive, jump) = if let Some(c) = self.pool() {
            (self.stroke(input, drive, c)?, 0.)
        } else {
            (drive, jump)
        };
        self.world.drive_walker(self.walker, drive, jump)?;
        Ok(())
    }

    // The dry replay can advance several periods at once. In water, sample
    // the moving swimmer each period so slow frames cannot sink the player.
    pub(super) fn catch_up(&mut self, input: &Controls, missed: u32) -> io::Result<()> {
        let drive = self.motion(input);
        for i in 0..missed {
            let Some(pool) = self.pool() else {
                self.world
                    .catch_up_walker(&self.scene, self.walker, drive, missed - i)?;
                break;
            };
            let before = self.world.body(self.walker).unwrap().velocity;
            let wet = self.stroke(input, drive, pool)?;
            if !self
                .world
                .catch_up_walker(&self.scene, self.walker, wet, 1)?
            {
                // No replay took place while the terrain streamed in.
                let after = self.world.body(self.walker).unwrap().velocity;
                self.world
                    .apply_impulse(self.walker, (before - after) * MASS)?;
                break;
            }
        }
        Ok(())
    }
}

// Positive Z is down. Let go to float with the eyes five voxels above
// the water. Limits apply to the stroke, not collisions or gravity.
fn vertical(depth: f64, velocity: f64, axis: f64) -> f64 {
    let target = if axis < 0. {
        2.4 * SCALE
    } else if axis > 0. {
        ((2. - depth) * 4.).max(-3. * SCALE)
    } else {
        ((6. - depth) * 4.).max(-1.25 * SCALE)
    };
    (-9.81 + ((target - velocity) * 0.75).clamp(-25., 25.)) * SCALE * DT
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neutral_buoyancy_damps_motion_and_brakes_before_surfacing() {
        let delta = |z, v, axis| vertical(z, v, axis) + 9.81 * SCALE * DT;
        assert!(delta(6., 0., 0.).abs() < 1e-10);
        assert!(delta(6., 1., 0.) < 0.);
        assert!(delta(6., -1., 0.) > 0.);
        assert!(delta(60., -20., 0.).abs() < 1e-10);
        assert!(delta(60., -48., 1.).abs() < 1e-10);
        assert!(delta(2., 0., 1.).abs() < 1e-10);
        assert!(delta(60., 38.4, -1.).abs() < 1e-10);
        assert!((delta(1., 0., 0.) - 4.).abs() < 1e-10);
        assert!((delta(4., 0., 1.) + 1.6).abs() < 1e-10);
        assert!((delta(1., -300., 0.) - 25. * SCALE * DT).abs() < 1e-10);
        assert!((delta(1., 300., 0.) + 25. * SCALE * DT).abs() < 1e-10);
    }
}
