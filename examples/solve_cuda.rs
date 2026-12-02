//! CUDA version of the zero-sum solve, to compare with the wgpu port in `solve_gpu.rs`.
//! The kernel is written in Rust (`cuda-kernel/`) and compiled to PTX; this example loads it
//! through the CUDA driver API in `nvcuda.dll`, which is installed with the NVIDIA driver.
//!
//! Build the kernel with `cargo build --release` in `cuda-kernel/`, then run
//! `cargo run --release --example solve_cuda [min_goal_pieces] [levels|flat] [log_min_states]`.

use std::{
    ffi::{c_char, c_void, CString},
    time::Instant,
};

use struggle_core::games::struggle::solver::{Index, State};

#[path = "common/solve_order.rs"]
mod solve_order;
use solve_order::{difference_from_cpu, order_layer, tables, units, LayerOrder};

const KERNEL: &str = "cuda-kernel/target/nvptx64-nvidia-cuda/release/struggle_kernel.ptx";
const TOLERANCE: f32 = 1e-6;
const INITIAL_VALUE: f32 = 0.5;
const BLOCK_SIZE: u32 = 256;

type Handle = *mut c_void;
type DevicePtr = u64;

/// The parts of the CUDA driver API used here.
struct Cuda {
    _library: libloading::Library,
    module_get_function: unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> i32,
    mem_alloc: unsafe extern "system" fn(*mut DevicePtr, usize) -> i32,
    mem_free: unsafe extern "system" fn(DevicePtr) -> i32,
    memcpy_to_device: unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> i32,
    memcpy_to_host: unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> i32,
    memset_u32: unsafe extern "system" fn(DevicePtr, u32, usize) -> i32,
    launch_kernel:
        unsafe extern "system" fn(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void) -> i32,
    module: Handle,
}

fn check(code: i32, what: &str) {
    assert!(code == 0, "{what} failed with CUDA error {code}");
}

impl Cuda {
    /// Creates a context on the first GPU and loads the PTX module.
    unsafe fn new(ptx: &str) -> Cuda {
        let library = libloading::Library::new("nvcuda.dll").expect("the CUDA driver library is not installed");
        macro_rules! function {
            ($name:literal) => {
                *library.get($name).unwrap()
            };
        }
        let init: unsafe extern "system" fn(u32) -> i32 = function!(b"cuInit");
        let device_get: unsafe extern "system" fn(*mut i32, i32) -> i32 = function!(b"cuDeviceGet");
        let device_name: unsafe extern "system" fn(*mut c_char, i32, i32) -> i32 = function!(b"cuDeviceGetName");
        let context_create: unsafe extern "system" fn(*mut Handle, u32, i32) -> i32 = function!(b"cuCtxCreate_v2");
        let module_load: unsafe extern "system" fn(*mut Handle, *const c_void, u32, *mut i32, *mut *mut c_void) -> i32 =
            function!(b"cuModuleLoadDataEx");

        check(init(0), "cuInit");
        let mut device = 0;
        check(device_get(&mut device, 0), "cuDeviceGet");
        let mut name = [0u8; 128];
        check(device_name(name.as_mut_ptr() as *mut c_char, name.len() as i32, device), "cuDeviceGetName");
        println!("{} (CUDA driver API)", String::from_utf8_lossy(&name).trim_end_matches('\0'));
        let mut context = std::ptr::null_mut();
        check(context_create(&mut context, 0, device), "cuCtxCreate");

        // Options 5 and 6: buffer for the error log of the PTX compiler, and its size
        let image = CString::new(ptx).unwrap();
        let mut log = vec![0u8; 16384];
        let mut options = [5, 6];
        let mut option_values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut module = std::ptr::null_mut();
        let code = module_load(&mut module, image.as_ptr() as *const c_void, 2, options.as_mut_ptr(), option_values.as_mut_ptr());
        assert!(code == 0, "loading the PTX failed with CUDA error {code}:\n{}", String::from_utf8_lossy(&log).trim_end_matches('\0'));

        Cuda {
            module_get_function: function!(b"cuModuleGetFunction"),
            mem_alloc: function!(b"cuMemAlloc_v2"),
            mem_free: function!(b"cuMemFree_v2"),
            memcpy_to_device: function!(b"cuMemcpyHtoD_v2"),
            memcpy_to_host: function!(b"cuMemcpyDtoH_v2"),
            memset_u32: function!(b"cuMemsetD32_v2"),
            launch_kernel: function!(b"cuLaunchKernel"),
            module,
            _library: library,
        }
    }

    unsafe fn function(&self, name: &str) -> Handle {
        let name = CString::new(name).unwrap();
        let mut function = std::ptr::null_mut();
        check((self.module_get_function)(&mut function, self.module, name.as_ptr()), "cuModuleGetFunction");
        function
    }

    unsafe fn alloc(&self, bytes: usize) -> DevicePtr {
        let mut pointer = 0;
        check((self.mem_alloc)(&mut pointer, bytes), "cuMemAlloc");
        pointer
    }

    unsafe fn upload<T: Copy>(&self, data: &[T]) -> DevicePtr {
        let pointer = self.alloc(std::mem::size_of_val(data));
        check((self.memcpy_to_device)(pointer, data.as_ptr() as *const c_void, std::mem::size_of_val(data)), "cuMemcpyHtoD");
        pointer
    }

    /// Waits for the kernels launched so far.
    unsafe fn download<T: Copy>(&self, pointer: DevicePtr, data: &mut [T]) {
        check((self.memcpy_to_host)(data.as_mut_ptr() as *mut c_void, pointer, std::mem::size_of_val(data)), "cuMemcpyDtoH");
    }
}

struct Dispatch {
    level: usize,
    layer: usize,
    entries: DevicePtr,
    count: u32,
}

unsafe fn run(min_goal_pieces: u32, flat: bool, log_min_states: u64) {
    let index = Index::new(min_goal_pieces);
    let total = index.total as usize;

    let ptx = std::fs::read_to_string(KERNEL).expect("build the kernel first: cargo build --release in cuda-kernel/");
    let started = Instant::now();
    let cuda = Cuda::new(&ptx);
    let sweep = cuda.function("sweep");

    let mut values = cuda.alloc(total * 4);
    check((cuda.memset_u32)(values, INITIAL_VALUE.to_bits(), total), "cuMemsetD32");
    let mut table_buffer = cuda.upload(&tables(&index));
    let mut delta_buffer = cuda.upload(&[0u32]);
    println!("{:.2} GB of values, set up in {:.1}s", (total * 4) as f64 / 1e9, started.elapsed().as_secs_f64());

    let solve_started = Instant::now();
    let (mut all_states, mut all_evaluations, mut max_sweeps, mut unconverged) = (0u64, 0u64, 0u32, 0u32);
    let (mut order_time, mut upload_time, mut gpu_time) = (0.0, 0.0, 0.0);

    for (a, b) in units(&index) {
        let started = Instant::now();
        let layers: Vec<LayerOrder> = if a == b {
            vec![order_layer(&index, a, a)]
        } else {
            vec![order_layer(&index, a, b), order_layer(&index, b, a)]
        };
        let ordered = started.elapsed().as_secs_f64();

        let mut entry_buffers = vec![];
        let mut dispatches = vec![];
        for (layer, order) in layers.iter().enumerate() {
            let buffer = cuda.upload(&order.entries);
            entry_buffers.push(buffer);
            if flat {
                dispatches.push(Dispatch { level: 0, layer, entries: buffer, count: order.entries.len() as u32 });
            } else {
                for level in 0..256 {
                    let (first, last) = (order.levels[level], order.levels[level + 1]);
                    if last > first {
                        let entries = buffer + first as u64 * 8;
                        dispatches.push(Dispatch { level, layer, entries, count: (last - first) as u32 });
                    }
                }
            }
        }
        dispatches.sort_by_key(|d| (d.level, d.layer));
        let uploaded = started.elapsed().as_secs_f64() - ordered;

        let states: u64 = layers.iter().map(|l| l.entries.len() as u64).sum();
        let sweep_started = Instant::now();
        let mut sweeps = 0;
        let mut delta = f32::INFINITY;
        let mut deltas = vec![];
        while delta >= TOLERANCE && sweeps < 10_000 {
            check((cuda.memset_u32)(delta_buffer, 0, 1), "cuMemsetD32");
            for d in &mut dispatches {
                let (mut gm, mut go) = (layers[d.layer].gm as u32, layers[d.layer].go as u32);
                let mut arguments = [
                    &mut values as *mut _ as *mut c_void,
                    &mut table_buffer as *mut _ as *mut c_void,
                    &mut d.entries as *mut _ as *mut c_void,
                    &mut delta_buffer as *mut _ as *mut c_void,
                    &mut d.count as *mut _ as *mut c_void,
                    &mut gm as *mut _ as *mut c_void,
                    &mut go as *mut _ as *mut c_void,
                ];
                let blocks = d.count.div_ceil(BLOCK_SIZE);
                let code = (cuda.launch_kernel)(
                    sweep,
                    blocks,
                    1,
                    1,
                    BLOCK_SIZE,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    arguments.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                check(code, "cuLaunchKernel");
            }
            let mut bits = [0u32];
            cuda.download(delta_buffer, &mut bits);
            delta = f32::from_bits(bits[0]);
            sweeps += 1;
            deltas.push(delta);
        }
        let solved = sweep_started.elapsed().as_secs_f64();
        for buffer in entry_buffers {
            check((cuda.mem_free)(buffer), "cuMemFree");
        }

        all_states += states;
        all_evaluations += states * sweeps as u64;
        max_sweeps = max_sweeps.max(sweeps);
        unconverged += (delta >= TOLERANCE) as u32;
        order_time += ordered;
        upload_time += uploaded;
        gpu_time += solved;

        if states >= log_min_states {
            let rate = match deltas.len() {
                n if n >= 4 => format!("{:.3}", deltas[n - 2] / deltas[n - 3]),
                _ => "-".into(),
            };
            println!(
                "goals {a:04b}/{b:04b}: {states:>11} states, {sweeps:>3} sweeps, rate {rate}, last Δ {delta:.1e}, order {ordered:.1}s, upload {uploaded:.1}s, solve {solved:.1}s ({:.2} ns/state/sweep, {} launches/sweep)",
                solved * 1e9 / (states as f64 * sweeps as f64),
                dispatches.len(),
            );
        }
    }

    let elapsed = solve_started.elapsed().as_secs_f64();
    println!(
        "{all_states} states, {:.1} sweeps on average, at most {max_sweeps} sweeps, {unconverged} unconverged layer pairs, {elapsed:.1}s",
        all_evaluations as f64 / all_states as f64,
    );
    println!(
        "ordering on the CPU {order_time:.1}s, upload {upload_time:.1}s, GPU sweeps {gpu_time:.1}s ({:.2} ns per state evaluation, {:.0}M evaluations/s)",
        gpu_time * 1e9 / all_evaluations as f64,
        all_evaluations as f64 / gpu_time / 1e6,
    );

    let started = Instant::now();
    let mut result = vec![0f32; total];
    cuda.download(values, &mut result);
    println!("downloaded the values in {:.1}s", started.elapsed().as_secs_f64());
    println!("largest difference from the CPU solution: {:.2e}", difference_from_cpu(&index, &result));
    if min_goal_pieces == 0 {
        println!("first player's win probability: {:.7}", result[index.index(State::INITIAL)]);
    }
}

pub fn main() {
    let mut args = std::env::args().skip(1);
    let min_goal_pieces: u32 = args.next().map_or(0, |s| s.parse().unwrap());
    let flat = match args.next().as_deref() {
        None | Some("levels") => false,
        Some("flat") => true,
        Some(other) => panic!("unknown mode {other}"),
    };
    let log_min_states: u64 = args.next().map_or(5_000_000, |s| s.parse().unwrap());
    unsafe { run(min_goal_pieces, flat, log_min_states) };
}
