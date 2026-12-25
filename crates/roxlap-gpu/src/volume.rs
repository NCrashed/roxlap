//! Single scattering in lit air. Shares the terrain pass's bindings and
//! shadow marcher, but compiles only on first use and runs after sprites.

use crate::{
    GpuRenderer, HeadlessSceneRenderer, SceneDdaUniform, SceneLights, march::MarchPipelines,
};

/// GPU light shafts from the shadow-casting sun, points and spots.
/// The renderer adds the scattered light to the scene. Distance fog can
/// independently dim distant surfaces. Requires at least one resident grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricLight {
    /// Scattering coefficient per world unit. At distance `d` a fully lit
    /// ray adds `1 - exp(-density * d)` times the source colour/intensity.
    /// Non-positive or non-finite values disable the effect.
    pub density: f32,
    /// Integration range in world units. Keep this close to the visible
    /// shafts for finer shadows. Non-positive or non-finite disables it.
    pub max_distance: f32,
    /// Depth slices over the whole range, capped at 48. Zero disables it.
    pub steps: u32,
}

impl Default for VolumetricLight {
    fn default() -> Self {
        Self {
            density: 0.002,
            max_distance: 256.0,
            steps: 24,
        }
    }
}

impl VolumetricLight {
    fn valid(self) -> bool {
        self.density.is_finite()
            && self.density > 0.0
            && self.max_distance.is_finite()
            && self.max_distance > 0.0
            && self.steps != 0
    }

    pub(super) fn for_frame(settings: Option<Self>, rig: &SceneLights, grids: u32) -> Self {
        if let Some(v) = settings
            && grids != 0
            && rig.needs_shadows()
            && v.valid()
        {
            return Self {
                steps: v.steps.min(48),
                ..v
            };
        }
        Self {
            density: 0.0,
            max_distance: 0.0,
            steps: 0,
        }
    }
}

impl GpuRenderer {
    /// Set scattering for subsequent frames. `None` (default) skips the pass.
    pub fn set_volumetric_light(&mut self, settings: Option<VolumetricLight>) {
        self.volumetric_light = settings;
    }
}

impl HeadlessSceneRenderer {
    /// Set scattering for subsequent renders, as on [`GpuRenderer`].
    pub fn set_volumetric_light(&mut self, settings: Option<VolumetricLight>) {
        self.volumetric_light = settings;
    }
}

pub(super) fn shader_source(capable: bool) -> String {
    let mut source = crate::shader_src::scene_shader_source(capable);
    source.push_str(include_str!("../shaders/volume.wgsl"));
    source
}

impl MarchPipelines {
    pub(super) fn scatter(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bg: &wgpu::BindGroup,
        uniform: &SceneDdaUniform,
        capable: bool,
    ) {
        if uniform.volume_steps == 0 {
            return;
        }
        let pipeline = self.volume.get_or_init(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("roxlap-gpu volume.wgsl"),
                source: wgpu::ShaderSource::Wgsl(shader_source(capable).into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("roxlap-gpu volume"),
                bind_group_layouts: &[Some(&self.bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("roxlap-gpu volume"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("scatter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("roxlap-gpu volume"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        let [w, h] = uniform.screen_size;
        pass.dispatch_workgroups(w.div_ceil(24), h.div_ceil(24), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_slices_only_for_lit_grids() {
        let v = VolumetricLight::default();
        let rig = SceneLights {
            enabled: true,
            sun_casts_shadow: true,
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]],
            ..SceneLights::default()
        };
        let frame = |value| VolumetricLight::for_frame(Some(value), &rig, 1);
        assert_eq!(frame(v), v);
        assert_eq!(frame(VolumetricLight { steps: 1, ..v }).steps, 1);
        assert_eq!(frame(VolumetricLight { steps: 100, ..v }).steps, 48);
        assert_eq!(frame(VolumetricLight { steps: 0, ..v }).steps, 0);
        for bad in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(frame(VolumetricLight { density: bad, ..v }).steps, 0);
            assert_eq!(
                frame(VolumetricLight {
                    max_distance: bad,
                    ..v
                })
                .steps,
                0
            );
        }
        assert_eq!(VolumetricLight::for_frame(Some(v), &rig, 0).steps, 0);
        assert_eq!(VolumetricLight::for_frame(None, &rig, 1).steps, 0);
        assert_eq!(
            VolumetricLight::for_frame(Some(v), &SceneLights::default(), 1).steps,
            0
        );
    }
}
