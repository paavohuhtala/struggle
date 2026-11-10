//! GPU port of the zero-sum solve in `solver.rs`, to compare its performance with the CPU.
//! The update, the state index and the sweep order are the same; the values live in GPU memory
//! and each progress level of a layer is one compute dispatch that updates the values in place.
//!
//! Run with `cargo run --release --example solve_gpu [min_goal_pieces] [levels|flat] [log_min_states]`.
//! `flat` updates each layer in a single dispatch instead of one per progress level.
//! The result is compared with `solved/values.bin` (or a CPU solve when `min_goal_pieces` > 0).

use std::{num::NonZeroU64, time::Instant};

use rayon::prelude::*;
use struggle_core::games::struggle::solver::{Index, Objective, Side, Solution, SolveOptions, State};
use wgpu::util::DeviceExt;

const FULL_GOAL: u8 = 0b1111;
const TOLERANCE: f32 = 1e-6;
const INITIAL_VALUE: f32 = 0.5;

const GROUP_SIZE: u32 = 256;
/// Workgroups per row of a dispatch; larger dispatches use several rows.
const ROW_GROUPS: u32 = 32768;

/// Offsets of the lookup tables within the `tables` buffer
const BLOCK_TABLE: usize = 29 * 5;
const LAYER_TABLE: usize = BLOCK_TABLE + 625;

fn shader(chunks: usize, chunk_shift: u32) -> String {
    let mut code = String::new();
    for c in 0..chunks {
        code += &format!("@group(0) @binding({}) var<storage, read_write> v{c}: array<f32>;\n", c + 2);
    }

    // The values are split into several buffers, because a binding is limited in size
    let chunk_mask = (1u32 << chunk_shift) - 1;
    code += &format!("fn load(i: u32) -> f32 {{\n    let c = i >> {chunk_shift}u;\n    let j = i & {chunk_mask}u;\n");
    for c in 0..chunks - 1 {
        code += &format!("    if (c == {c}u) {{ return v{c}[j]; }}\n");
    }
    code += &format!("    return v{}[j];\n}}\n", chunks - 1);
    code += &format!("fn store(i: u32, v: f32) {{\n    let c = i >> {chunk_shift}u;\n    let j = i & {chunk_mask}u;\n");
    for c in 0..chunks - 1 {
        code += &format!("    if (c == {c}u) {{ v{c}[j] = v; return; }}\n");
    }
    code += &format!("    v{}[j] = v;\n}}\n", chunks - 1);

    code += &format!(
        "const ROW: u32 = {}u;\nconst BLOCK_TABLE: u32 = {BLOCK_TABLE}u;\nconst LAYER_TABLE: u32 = {LAYER_TABLE}u;\n",
        ROW_GROUPS * GROUP_SIZE
    );
    code + SHADER_BODY
}

const SHADER_BODY: &str = r#"
const MASK: u32 = 0x0FFFFFFFu;

struct Params { first: u32, count: u32, gm: u32, go: u32 }

@group(0) @binding(0) var<storage, read> tables: array<u32>;
@group(0) @binding(1) var<storage, read_write> delta: atomic<u32>;
@group(1) @binding(0) var<storage, read> entries: array<u32>;
@group(1) @binding(1) var<uniform> params: Params;

fn rotate(t: u32) -> u32 {
    return ((t >> 14u) | (t << 14u)) & MASK;
}

// Rank of a set of tiles among the tiles not in `removed` (combinatorial number system)
fn rank(tiles: u32, removed: u32) -> u32 {
    var t = tiles;
    var r = 0u;
    var k = 1u;
    while (t != 0u) {
        let p = countTrailingZeros(t);
        let n = p - countOneBits(removed & ((1u << p) - 1u));
        r += tables[n * 5u + k];
        k += 1u;
        t &= t - 1u;
    }
    return r;
}

fn index_of(m: u32, gm: u32, o: u32, go: u32) -> u32 {
    let bm = countOneBits(m);
    let bo = countOneBits(o);
    let nm = 4u - countOneBits(gm);
    let no = 4u - countOneBits(go);
    return tables[LAYER_TABLE + gm * 16u + go]
        + tables[BLOCK_TABLE + ((nm * 5u + no) * 5u + bm) * 5u + bo]
        + rank(m, 0u) * tables[(28u - bm) * 5u + bo]
        + rank(o, m);
}

// Mover's win probability after a move to (m, gm, o); the mover rolls again after a 6
fn value_after(m: u32, gm: u32, o: u32, go: u32, again: bool) -> f32 {
    if (gm == 15u) {
        return 1.0;
    }
    if (again) {
        return load(index_of(m, gm, o, go));
    }
    return 1.0 - load(index_of(rotate(o), go, rotate(m), gm));
}

fn evaluate(m: u32, gm: u32, o: u32, go: u32) -> f32 {
    var sum = 0.0;
    let home = 4u - countOneBits(m) - countOneBits(gm);
    for (var roll = 1u; roll <= 6u; roll++) {
        var best = -1.0;
        let again = roll == 6u;
        if (again && home > 0u && (m & 1u) == 0u) {
            best = max(best, value_after(m | 1u, gm, o & ~1u, go, true));
        }
        var pieces = m;
        while (pieces != 0u) {
            let t = countTrailingZeros(pieces);
            pieces &= pieces - 1u;
            let dest = t + roll;
            if (dest < 28u) {
                let bit = 1u << dest;
                if ((m & bit) == 0u) {
                    best = max(best, value_after((m ^ (1u << t)) | bit, gm, o & ~bit, go, again));
                }
            } else {
                let slot = dest - 28u;
                if (slot < 4u && (gm & (1u << slot)) == 0u) {
                    best = max(best, value_after(m ^ (1u << t), gm | (1u << slot), o, go, again));
                }
            }
        }
        var goal = gm;
        while (goal != 0u) {
            let i = countTrailingZeros(goal);
            goal &= goal - 1u;
            let j = i + roll;
            if (j < 4u && (gm & (1u << j)) == 0u) {
                best = max(best, value_after(m, (gm ^ (1u << i)) | (1u << j), o, go, again));
            }
        }
        if (best >= 0.0) {
            sum += best;
        } else if (again) {
            // A 6 without a legal move rolls again from the same state
            return sum / 5.0;
        } else {
            sum += value_after(m, gm, o, go, false);
        }
    }
    return sum / 6.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * ROW + gid.x;
    if (i >= params.count) {
        return;
    }
    let lo = entries[2u * (params.first + i)];
    let hi = entries[2u * (params.first + i) + 1u];
    let m = lo & MASK;
    let o = ((lo >> 28u) | (hi << 4u)) & MASK;

    let index = index_of(m, params.gm, o, params.go);
    let v = evaluate(m, params.gm, o, params.go);
    let d = bitcast<u32>(abs(v - load(index)));
    store(index, v);
    // Bit patterns of non-negative floats are ordered like the floats
    if (d > atomicLoad(&delta)) {
        atomicMax(&delta, d);
    }
}
"#;

/// The binomial, block offset and layer offset tables of the state index, read through its public API.
fn tables(index: &Index) -> Vec<u32> {
    let mut t = vec![0u32; LAYER_TABLE + 256];
    for n in 0..29 {
        t[n * 5] = 1;
        for k in 1..5 {
            t[n * 5 + k] = if n == 0 { 0 } else { t[(n - 1) * 5 + k - 1] + t[(n - 1) * 5 + k] };
        }
    }
    // The first state of a block has both players' pieces on the lowest free tiles
    for nm in 0..5usize {
        for no in 0..5usize {
            for bm in 0..=nm {
                for bo in 0..=no {
                    let state = State {
                        mover: Side { tiles: (1 << bm) - 1, goal: (1 << (4 - nm)) - 1 },
                        other: Side { tiles: ((1 << bo) - 1) << bm, goal: (1 << (4 - no)) - 1 },
                    };
                    t[BLOCK_TABLE + ((nm * 5 + no) * 5 + bm) * 5 + bo] = index.local(state);
                }
            }
        }
    }
    for gm in 0..FULL_GOAL {
        for go in 0..FULL_GOAL {
            if index.contains_layer(gm, go) {
                let empty = State { mover: Side { tiles: 0, goal: gm }, other: Side { tiles: 0, goal: go } };
                t[LAYER_TABLE + gm as usize * 16 + go as usize] = index.index(empty) as u32;
            }
        }
    }
    t
}

/// The states of a layer in descending progress order, as in `Solution::solve_unit`.
struct LayerOrder {
    gm: u8,
    go: u8,
    /// Inverted progress in the top byte, then the other player's tiles and the mover's tiles
    entries: Vec<u64>,
    levels: Vec<usize>,
}

fn order_layer(index: &Index, gm: u8, go: u8) -> LayerOrder {
    let mut entries: Vec<u64> = (0..index.layer_size(gm, go))
        .into_par_iter()
        .map(|local| {
            let s = index.unrank(gm, go, local);
            ((255 - s.progress() as u64) << 56) | ((s.other.tiles as u64) << 28) | s.mover.tiles as u64
        })
        .collect();
    entries.par_sort_unstable();

    let mut levels = vec![0; 257];
    for &e in &entries {
        levels[(e >> 56) as usize + 1] += 1;
    }
    for i in 1..levels.len() {
        levels[i] += levels[i - 1];
    }
    LayerOrder { gm, go, entries, levels }
}

struct Dispatch {
    level: usize,
    layer: usize,
    entry_buffer: usize,
    first: u32,
    count: u32,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range().to_vec();
    buffer.unmap();
    data
}

async fn run(min_goal_pieces: u32, flat: bool, log_min_states: u64) {
    let index = Index::new(min_goal_pieces);
    let total = index.total as usize;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .expect("no GPU adapter");
    let info = adapter.get_info();
    let limits = adapter.limits();
    println!(
        "{} ({:?}), max buffer {:.2} GB, max storage binding {:.2} GB",
        info.name,
        info.backend,
        limits.max_buffer_size as f64 / 1e9,
        limits.max_storage_buffer_binding_size as f64 / 1e9
    );
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .unwrap();

    let buffer_cap = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64).min(1 << 30);
    let chunk_shift = (buffer_cap / 4).ilog2();
    let chunk_len = 1usize << chunk_shift;
    let chunks = total.div_ceil(chunk_len);

    let started = Instant::now();
    let value_buffers: Vec<wgpu::Buffer> = (0..chunks)
        .map(|c| {
            let len = chunk_len.min(total - c * chunk_len);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: len as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            bytemuck::cast_slice_mut::<u8, f32>(&mut buffer.slice(..).get_mapped_range_mut()).fill(INITIAL_VALUE);
            buffer.unmap();
            buffer
        })
        .collect();
    let table_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&tables(&index)),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let delta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let delta_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut global_entries = vec![storage_entry(0, true), storage_entry(1, false)];
    global_entries.extend((0..chunks).map(|c| storage_entry(c as u32 + 2, false)));
    let global_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &global_entries });
    let dispatch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            storage_entry(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(16),
                },
                count: None,
            },
        ],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(shader(chunks, chunk_shift).into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&global_layout, &dispatch_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut global_bindings = vec![
        wgpu::BindGroupEntry { binding: 0, resource: table_buffer.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: delta_buffer.as_entire_binding() },
    ];
    for (c, buffer) in value_buffers.iter().enumerate() {
        global_bindings.push(wgpu::BindGroupEntry { binding: c as u32 + 2, resource: buffer.as_entire_binding() });
    }
    let global_group =
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &global_layout, entries: &global_bindings });
    device.poll(wgpu::Maintain::Wait);
    println!("{chunks} value buffers of up to {:.2} GB, set up in {:.1}s", (chunk_len * 4) as f64 / 1e9, started.elapsed().as_secs_f64());

    // The same order of layer pairs as `Solution::solve`
    let mut units = vec![];
    for a in 0..FULL_GOAL {
        for b in a..FULL_GOAL {
            if index.contains_layer(a, b) {
                units.push((a, b));
            }
        }
    }
    units.sort_by_key(|&(a, b)| std::cmp::Reverse(a as u32 + b as u32));

    let align = limits.min_uniform_buffer_offset_alignment as usize;
    let solve_started = Instant::now();
    let (mut all_states, mut all_evaluations, mut max_sweeps, mut unconverged) = (0u64, 0u64, 0u32, 0u32);
    let (mut order_time, mut upload_time, mut gpu_time) = (0.0, 0.0, 0.0);

    for (a, b) in units {
        let started = Instant::now();
        let layers: Vec<LayerOrder> = if a == b {
            vec![order_layer(&index, a, a)]
        } else {
            vec![order_layer(&index, a, b), order_layer(&index, b, a)]
        };
        let ordered = started.elapsed().as_secs_f64();

        // Entries go to as many buffers as the size limit needs, split between progress levels
        let mut entry_buffers = vec![];
        let mut dispatches = vec![];
        for (layer, order) in layers.iter().enumerate() {
            let mut level = 0;
            while level < 256 {
                let start = order.levels[level];
                let mut end_level = level + 1;
                while end_level < 256 && ((order.levels[end_level + 1] - start) * 8) as u64 <= buffer_cap {
                    end_level += 1;
                }
                let end = order.levels[end_level];
                if end > start {
                    let entry_buffer = entry_buffers.len();
                    entry_buffers.push(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(&order.entries[start..end]),
                        usage: wgpu::BufferUsages::STORAGE,
                    }));
                    if flat {
                        dispatches.push(Dispatch { level: 0, layer, entry_buffer, first: 0, count: (end - start) as u32 });
                    } else {
                        for l in level..end_level {
                            let (first, last) = (order.levels[l], order.levels[l + 1]);
                            if last > first {
                                dispatches.push(Dispatch {
                                    level: l,
                                    layer,
                                    entry_buffer,
                                    first: (first - start) as u32,
                                    count: (last - first) as u32,
                                });
                            }
                        }
                    }
                }
                level = end_level;
            }
        }
        dispatches.sort_by_key(|d| (d.level, d.layer));

        let mut params = vec![0u8; dispatches.len() * align];
        for (i, d) in dispatches.iter().enumerate() {
            let order = &layers[d.layer];
            let values = [d.first, d.count, order.gm as u32, order.go as u32];
            params[i * align..i * align + 16].copy_from_slice(bytemuck::cast_slice(&values));
        }
        let param_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let groups: Vec<wgpu::BindGroup> = entry_buffers
            .iter()
            .map(|entries| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &dispatch_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: entries.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &param_buffer,
                                offset: 0,
                                size: NonZeroU64::new(16),
                            }),
                        },
                    ],
                })
            })
            .collect();
        queue.submit([]);
        device.poll(wgpu::Maintain::Wait);
        let uploaded = started.elapsed().as_secs_f64() - ordered;

        let states: u64 = layers.iter().map(|l| l.entries.len() as u64).sum();
        let sweep_started = Instant::now();
        let mut sweeps = 0;
        let mut delta = f32::INFINITY;
        let mut deltas = vec![];
        while delta >= TOLERANCE && sweeps < 10_000 {
            queue.write_buffer(&delta_buffer, 0, &[0; 4]);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &global_group, &[]);
                for (i, d) in dispatches.iter().enumerate() {
                    pass.set_bind_group(1, &groups[d.entry_buffer], &[(i * align) as u32]);
                    let workgroups = d.count.div_ceil(GROUP_SIZE);
                    if workgroups <= ROW_GROUPS {
                        pass.dispatch_workgroups(workgroups, 1, 1);
                    } else {
                        pass.dispatch_workgroups(ROW_GROUPS, workgroups.div_ceil(ROW_GROUPS), 1);
                    }
                }
            }
            encoder.copy_buffer_to_buffer(&delta_buffer, 0, &delta_staging, 0, 4);
            queue.submit([encoder.finish()]);
            delta = f32::from_le_bytes(read_buffer(&device, &delta_staging).try_into().unwrap());
            sweeps += 1;
            deltas.push(delta);
        }
        let solved = sweep_started.elapsed().as_secs_f64();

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
                "goals {a:04b}/{b:04b}: {states:>11} states, {sweeps:>3} sweeps, rate {rate}, last Δ {delta:.1e}, order {ordered:.1}s, upload {uploaded:.1}s, solve {solved:.1}s ({:.2} ns/state/sweep, {} dispatches/sweep)",
                solved * 1e9 / (states as f64 * sweeps as f64),
                dispatches.len(),
            );
        }
        for buffer in entry_buffers {
            buffer.destroy();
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
    let mut values: Vec<f32> = Vec::with_capacity(total);
    for buffer in &value_buffers {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::Maintain::Wait);
        values.extend_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
        staging.destroy();
    }
    println!("downloaded the values in {:.1}s", started.elapsed().as_secs_f64());

    let reference = if min_goal_pieces == 0 {
        Solution::load("solved/values.bin".as_ref()).unwrap()
    } else {
        let options = SolveOptions { log_min_states: u64::MAX, ..Default::default() };
        Solution::solve(min_goal_pieces, Objective::ZeroSum, &options).0
    };
    let mut difference = 0.0f32;
    for gm in 0..FULL_GOAL {
        for go in 0..FULL_GOAL {
            if index.contains_layer(gm, go) {
                let d = (0..index.layer_size(gm, go))
                    .into_par_iter()
                    .map(|local| {
                        let s = index.unrank(gm, go, local);
                        (values[index.index(s)] - reference.value(s)).abs()
                    })
                    .reduce(|| 0.0, f32::max);
                difference = difference.max(d);
            }
        }
    }
    println!("largest difference from the CPU solution: {difference:.2e}");
    if min_goal_pieces == 0 {
        println!("first player's win probability: {:.7}", values[index.index(State::INITIAL)]);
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
    pollster::block_on(run(min_goal_pieces, flat, log_min_states));
}
