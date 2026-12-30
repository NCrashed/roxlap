use super::{BodyId, DVec3, PhysicsWorld, io, raw, vec};

impl PhysicsWorld {
    /// Transfer the closing momentum of an inelastic splash at a world-space
    /// point. Use the incident normal velocity in world units/s and mass in kg.
    /// The effective mass includes rotation about the centre of mass.
    /// Returns false for a missed, suspended or separating target.
    ///
    /// # Errors
    /// Rejects non-finite inputs and non-positive mass.
    pub fn strike_with_parcel(
        &mut self,
        id: BodyId,
        point: DVec3,
        velocity: DVec3,
        mass: f64,
    ) -> io::Result<bool> {
        if !point.is_finite() || !velocity.is_finite() || !crate::positive(mass) {
            return Err(crate::invalid(
                "expected finite parcel motion and positive mass",
            ));
        }
        let Some(body) = self
            .sim
            .bodies
            .get_mut(id.0)
            .filter(|b| b.is_dynamic() && b.is_enabled())
        else {
            return Ok(false);
        };
        let direction = velocity.normalize_or_zero();
        let closing = direction.dot(velocity - vec(body.velocity_at_point(raw(point))));
        if closing <= 0. {
            return Ok(false);
        }
        let arm = (point - vec(body.center_of_mass())).cross(direction);
        let props = body.mass_properties();
        let linear = direction.dot(vec(props.effective_inv_mass) * direction);
        let angular = arm.dot(vec(props.effective_world_inv_inertia * raw(arm)));
        let magnitude = closing / (mass.recip() + linear + angular);
        if !crate::positive(magnitude) {
            return Ok(false);
        }
        body.apply_impulse_at_point(raw(direction * magnitude), raw(point), true);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Config};

    #[test]
    fn a_missed_or_stationary_impact_never_wakes_a_sleeper() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let at = DVec3::new(1., 5., 8.);
        let id = world.spawn(Body::cuboid(at, DVec3::ONE, 2.)).unwrap();
        world.sim.bodies[id.0].sleep();
        assert!(world.strike_with_parcel(id, at, DVec3::NAN, 1.).is_err());
        assert!(
            world
                .strike_with_parcel(id, DVec3::NAN, DVec3::X, 1.)
                .is_err()
        );
        assert!(!world.strike_with_parcel(id, at, DVec3::ZERO, 1.).unwrap());
        assert!(world.body(id).unwrap().sleeping);
        world.sim.bodies[id.0].set_enabled(false);
        assert!(!world.strike_with_parcel(id, at, DVec3::X, 1.).unwrap());
        world.sim.bodies[id.0].set_enabled(true);
        assert!(world.strike_with_parcel(id, at, DVec3::X * 6., 1.).unwrap());
        let state = world.body(id).unwrap();
        assert!(!state.sleeping);
        assert_eq!(state.velocity, DVec3::X * 2.);
    }

    #[test]
    fn only_a_closing_parcel_pushes_and_the_lever_arm_limits_the_impulse() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let body = Body::cuboid(DVec3::ZERO, DVec3::ONE, 2.);
        let centre = world.spawn(body).unwrap();
        let side = world.spawn(body).unwrap();
        let speed = DVec3::X * 6.;
        assert!(
            world
                .strike_with_parcel(centre, DVec3::ZERO, speed, 1.)
                .unwrap()
        );
        assert_eq!(world.body(centre).unwrap().velocity, DVec3::X * 2.);
        assert!(
            !world
                .strike_with_parcel(centre, DVec3::ZERO, DVec3::X, 1.)
                .unwrap()
        );
        assert!(
            !world
                .strike_with_parcel(centre, DVec3::ZERO, DVec3::ZERO, 1.)
                .unwrap()
        );
        assert!(world.strike_with_parcel(side, DVec3::Y, speed, 1.).unwrap());
        let v = world.body(side).unwrap().velocity.x;
        assert!(v > 0. && v < 2.);
        assert!(world.sim.bodies[side.0].angvel().z < 0.);
        assert!(
            world
                .strike_with_parcel(side, DVec3::Y, speed, -1.)
                .is_err()
        );
        world.remove(side);
        assert!(!world.strike_with_parcel(side, DVec3::Y, speed, 1.).unwrap());
    }
}
