use std::ffi::CString;
use std::path::Path;

use anyhow::{bail, Result};

#[repr(C)]
struct AneKernelOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlxStream {
    ctx: *mut std::ffi::c_void,
}

unsafe extern "C" {
    fn ane_rt_init() -> i32;
    fn ane_rt_load_or_compile(
        cache_dir: *const std::ffi::c_char,
        cache_key: *const std::ffi::c_char,
        mil_text: *const std::ffi::c_char,
        mil_len: usize,
        weight_data: *const u8,
        weight_len: usize,
        in_bytes: usize,
        out_bytes: usize,
        out_from_cache: *mut i32,
    ) -> *mut AneKernelOpaque;
    fn ane_rt_eval(
        k: *mut AneKernelOpaque,
        in_buf: *const u8,
        in_bytes: usize,
        out_buf: *mut u8,
        out_bytes: usize,
    ) -> bool;
    fn ane_rt_free(k: *mut AneKernelOpaque);

    // mlx-c 导出的 Metal 内存与流同步接口
    fn mlx_default_gpu_stream_new() -> MlxStream;
    fn mlx_default_cpu_stream_new() -> MlxStream;
    fn mlx_synchronize(stream: MlxStream) -> i32;
    fn mlx_stream_free(stream: MlxStream) -> i32;
    fn mlx_clear_cache() -> i32;
    fn mlx_detail_compile_clear_cache() -> i32;
    fn mlx_get_active_memory(res: *mut usize) -> i32;
    fn mlx_get_cache_memory(res: *mut usize) -> i32;
}

/// 初始化 AppleNeuralEngine 私有运行时框架。
pub fn init_ane_runtime() -> Result<()> {
    let rc = unsafe { ane_rt_init() };
    if rc != 0 {
        bail!("ane_rt_init failed with code {rc}");
    }
    Ok(())
}

/// 同步排空 MLX 默认 GPU/CPU 流并清理 Metal 缓存池，释放卸载模型后的全部缓冲内存。
pub fn mlx_clear_metal_cache() {
    unsafe {
        let gpu = mlx_default_gpu_stream_new();
        let _ = mlx_synchronize(gpu);
        let _ = mlx_stream_free(gpu);
        let cpu = mlx_default_cpu_stream_new();
        let _ = mlx_synchronize(cpu);
        let _ = mlx_stream_free(cpu);
        let _ = mlx_clear_cache();
    }
}

/// 彻底卸载时使用：重置 MLX 全局随机状态链、同步 GPU/CPU 流并清理编译算子与 Metal 缓存池，使活跃显存严格归零。
pub fn mlx_clear_all_caches() {
    let _ = mlx_rs::random::seed(0);
    unsafe {
        let gpu = mlx_default_gpu_stream_new();
        let _ = mlx_synchronize(gpu);
        let _ = mlx_stream_free(gpu);
        let cpu = mlx_default_cpu_stream_new();
        let _ = mlx_synchronize(cpu);
        let _ = mlx_stream_free(cpu);
        let _ = mlx_detail_compile_clear_cache();
        let _ = mlx_clear_cache();
    }
}

/// 查询当前 MLX 活跃显存与缓存池字节数。
pub fn mlx_memory_bytes() -> (usize, usize) {
    let mut active = 0usize;
    let mut cache = 0usize;
    unsafe {
        let _ = mlx_get_active_memory(&mut active);
        let _ = mlx_get_cache_memory(&mut cache);
    }
    (active, cache)
}

/// 单个已加载到 ANE 硬件上的编译内核句柄，Drop 时自动卸载并释放资源。
/// 内部使用互斥锁序列化对同一 IOSurface 与 `_ANEInMemoryModel` 的并发访问。
pub struct AneKernel {
    raw: std::sync::Mutex<*mut AneKernelOpaque>,
    in_bytes: usize,
    out_bytes: usize,
    from_cache: bool,
}

unsafe impl Send for AneKernel {}
unsafe impl Sync for AneKernel {}

impl AneKernel {
    pub fn load_or_compile(
        cache_dir: Option<&Path>,
        cache_key: &str,
        mil_text: &str,
        weight_blob: &[u8],
        in_bytes: usize,
        out_bytes: usize,
    ) -> Result<Self> {
        let c_dir = match cache_dir {
            Some(p) => Some(CString::new(p.to_string_lossy().as_bytes())?),
            None => None,
        };
        let c_key = CString::new(cache_key)?;
        let mut from_cache = 0i32;
        let ptr = unsafe {
            ane_rt_load_or_compile(
                c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                c_key.as_ptr(),
                mil_text.as_ptr() as *const std::ffi::c_char,
                mil_text.len(),
                if weight_blob.is_empty() {
                    std::ptr::null()
                } else {
                    weight_blob.as_ptr()
                },
                weight_blob.len(),
                in_bytes,
                out_bytes,
                &mut from_cache,
            )
        };
        if ptr.is_null() {
            bail!("ANE kernel load/compile failed for key={cache_key}");
        }
        Ok(Self {
            raw: std::sync::Mutex::new(ptr),
            in_bytes,
            out_bytes,
            from_cache: from_cache != 0,
        })
    }

    pub fn from_cache(&self) -> bool {
        self.from_cache
    }

    pub fn eval_u16(&self, input: &[u16], output: &mut [u16]) -> Result<()> {
        let in_b = std::mem::size_of_val(input);
        let out_b = std::mem::size_of_val(output);
        if in_b != self.in_bytes || out_b != self.out_bytes {
            bail!(
                "ANE eval buffer size mismatch: got in={in_b} out={out_b}, expected in={} out={}",
                self.in_bytes,
                self.out_bytes
            );
        }
        let guard = self.raw.lock().unwrap();
        let ok = unsafe {
            ane_rt_eval(
                *guard,
                input.as_ptr() as *const u8,
                in_b,
                output.as_mut_ptr() as *mut u8,
                out_b,
            )
        };
        if !ok {
            bail!("ANE evaluateWithQoS failed");
        }
        Ok(())
    }
}

impl Drop for AneKernel {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.raw.lock() {
            if !guard.is_null() {
                unsafe { ane_rt_free(*guard) };
                *guard = std::ptr::null_mut();
            }
        }
    }
}
