//! GPU timing of the simulation and draw passes with timestamp queries.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Arc;

/// Begin and end of the compute pass, then of the render pass.
const QUERIES: u32 = 4;
const SIZE: u64 = QUERIES as u64 * 8;

const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;

struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    sim_frames: usize,
}

#[derive(Copy, Clone, Default)]
pub struct GpuTimes {
    /// Simulation frames covered by `sim_ms`.
    pub sim_frames: usize,
    pub sim_ms: f32,
    pub draw_ms: f32,
}

pub struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    /// Results arrive a few frames late, so several readbacks are in flight.
    readbacks: Vec<Readback>,
    current: Option<usize>,
    period_ns: f32,
}

impl GpuTimer {
    /// `None` when the device was created without `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<GpuTimer> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: SIZE,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(GpuTimer {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timer"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES,
            }),
            resolve: buffer(
                "timer resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readbacks: (0..4)
                .map(|_| Readback {
                    buffer: buffer(
                        "timer readback",
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    ),
                    state: Arc::new(AtomicU8::new(FREE)),
                    sim_frames: 0,
                })
                .collect(),
            current: None,
            period_ns: queue.get_timestamp_period(),
        })
    }

    /// Call before recording. Without `sim_frames` there is no compute pass to
    /// measure. The frame goes unmeasured if every readback is still in flight.
    pub fn begin(&mut self, sim_frames: usize) {
        self.current = self
            .readbacks
            .iter()
            .position(|r| r.state.load(Relaxed) == FREE);
        if let Some(i) = self.current {
            self.readbacks[i].sim_frames = sim_frames;
        }
    }

    pub fn sim_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.current.map(|_| wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }

    pub fn draw_writes(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.current.map(|_| wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        })
    }

    /// Call after recording, before `submit`.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(i) = self.current {
            let first = if self.readbacks[i].sim_frames > 0 {
                0
            } else {
                2
            };
            // Resolve offsets must be 256-aligned, so a draw-only frame lands
            // at the start of the buffer.
            encoder.resolve_query_set(&self.queries, first..QUERIES, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readbacks[i].buffer, 0, SIZE);
        }
    }

    /// Call after `submit`.
    pub fn end(&mut self) {
        if let Some(i) = self.current.take() {
            let state = self.readbacks[i].state.clone();
            state.store(PENDING, Relaxed);
            self.readbacks[i]
                .buffer
                .map_async(wgpu::MapMode::Read, .., move |result| {
                    state.store(if result.is_ok() { READY } else { FREE }, Relaxed);
                });
        }
    }

    /// Measurements that arrived since the last call.
    pub fn poll(&self) -> Vec<GpuTimes> {
        let mut out = Vec::new();
        for r in &self.readbacks {
            if r.state.load(Relaxed) != READY {
                continue;
            }
            if let Ok(bytes) = r.buffer.get_mapped_range(..) {
                let t: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
                let ms = |i: usize| t[i + 1].saturating_sub(t[i]) as f32 * self.period_ns / 1e6;
                out.push(if r.sim_frames > 0 {
                    GpuTimes {
                        sim_frames: r.sim_frames,
                        sim_ms: ms(0),
                        draw_ms: ms(2),
                    }
                } else {
                    GpuTimes {
                        sim_frames: 0,
                        sim_ms: 0.0,
                        draw_ms: ms(0),
                    }
                });
            }
            r.buffer.unmap();
            r.state.store(FREE, Relaxed);
        }
        out
    }
}
