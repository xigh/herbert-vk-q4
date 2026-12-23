//! Optional diagnostic timestamps, independent of benchmark wall times.
use super::*;
use std::collections::BTreeMap;

const MAX_QUERIES: u32 = 2048;
pub(super) struct Timings<'a> {
    gpu: &'a Gpu,
    pool: Option<vk::QueryPool>,
    labels: Vec<&'static str>,
}

impl<'a> Timings<'a> {
    pub(super) fn begin(gpu: &'a Gpu, cb: vk::CommandBuffer, enabled: bool) -> Result<Self> {
        let mut t = Self {
            gpu,
            pool: None,
            labels: Vec::new(),
        };
        if enabled {
            if gpu.stamp_bits == 0 {
                return Err(HerbertError::Backend("GPU timestamps unavailable".into()));
            }
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(MAX_QUERIES);
            let pool = unsafe { gpu.device.create_query_pool(&info, None) }
                .map_err(|e| HerbertError::Backend(format!("Muse timestamps {e:?}")))?;
            unsafe {
                gpu.device.cmd_reset_query_pool(cb, pool, 0, MAX_QUERIES);
            }
            t.pool = Some(pool);
            t.mark(cb, "start");
        }
        Ok(t)
    }
    pub(super) fn mark(&mut self, cb: vk::CommandBuffer, name: &'static str) {
        if let Some(pool) = self.pool {
            let i = self.labels.len() as u32;
            assert!(i < MAX_QUERIES);
            unsafe {
                self.gpu.device.cmd_write_timestamp(
                    cb,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    i,
                );
            }
            self.labels.push(name);
        }
    }
    pub(super) fn log(&self, rows: u32, position: Option<u32>) -> Result<()> {
        if let Some(pool) = self.pool {
            let mut times = vec![0u64; self.labels.len()];
            unsafe {
                self.gpu.device.get_query_pool_results(
                    pool,
                    0,
                    &mut times,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| HerbertError::Backend(format!("Muse timestamp readback {e:?}")))?;
            let mut sums = BTreeMap::new();
            let mut intervals = Vec::new();
            for (&name, pair) in self.labels[1..].iter().zip(times.windows(2)) {
                let ms = self.gpu.stamp_seconds(pair[0], pair[1]) * 1000.;
                *sums.entry(name).or_insert(0.) += ms;
                if position.is_some() {
                    intervals.push((name, ms));
                }
            }
            if let Some(position) = position {
                eprintln!(
                    "MUSE_KERNELS {}",
                    serde_json::json!({"rows":rows,"position":position,"intervals_ms":intervals})
                );
            } else {
                eprintln!("MUSE_GPU {}", serde_json::json!({"rows":rows,"ms":sums}));
            }
        }
        Ok(())
    }
}
impl Drop for Timings<'_> {
    fn drop(&mut self) {
        if let Some(pool) = self.pool {
            unsafe {
                self.gpu.device.destroy_query_pool(pool, None);
            }
        }
    }
}
