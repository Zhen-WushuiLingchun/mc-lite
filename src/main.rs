// MC-lite — a minimal, fully ray-traced Minecraft (Vulkan via wgpu).
// Two files, no game engine: this one (world/physics/input) + shader.wgsl (the renderer).

use glam::{IVec3, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

const WX: usize = 256;
const WY: usize = 64;
const WZ: usize = 256;

const AIR: u8 = 0;
const GRASS: u8 = 1;
const DIRT: u8 = 2;
const STONE: u8 = 3;
const LOG: u8 = 4;
const LEAVES: u8 = 5;
const PLANKS: u8 = 6;
const TORCH: u8 = 7;
const HOTBAR: [u8; 6] = [GRASS, DIRT, STONE, PLANKS, LOG, TORCH];
const MAX_LIGHTS: usize = 32;

const PLAYER_HALF_W: f32 = 0.3;
const PLAYER_H: f32 = 1.8;
const GRAVITY: f32 = 30.0;
const JUMP_V: f32 = 8.7;
const REACH: f32 = 5.0;
const DAY_LENGTH: f32 = 240.0; // seconds per full day/night cycle

// ---------------- world ----------------

fn hash2(x: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(374761393)
        .wrapping_add((z as u32).wrapping_mul(668265263))
        .wrapping_add(seed.wrapping_mul(974711));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a2d39);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16777216.0
}

fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let (xi, zi) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - x.floor(), z - z.floor());
    let (sx, sz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let a = hash2(xi, zi, seed);
    let b = hash2(xi + 1, zi, seed);
    let c = hash2(xi, zi + 1, seed);
    let d = hash2(xi + 1, zi + 1, seed);
    a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz
}

fn terrain_height(x: i32, z: i32) -> i32 {
    let (fx, fz) = (x as f32, z as f32);
    let mut h = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0 / 64.0;
    for o in 0..4 {
        h += value_noise(fx * freq, fz * freq, 1000 + o) * amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    (16.0 + h / 1.875 * 22.0).clamp(2.0, 48.0) as i32
}

struct World {
    blocks: Vec<u8>,
}

impl World {
    fn idx(x: i32, y: i32, z: i32) -> usize {
        x as usize + WX * (z as usize + WZ * y as usize)
    }
    fn in_bounds(p: IVec3) -> bool {
        p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < WX as i32 && p.y < WY as i32 && p.z < WZ as i32
    }
    fn get(&self, p: IVec3) -> u8 {
        if Self::in_bounds(p) { self.blocks[Self::idx(p.x, p.y, p.z)] } else { AIR }
    }
    fn set(&mut self, p: IVec3, id: u8) {
        if Self::in_bounds(p) {
            self.blocks[Self::idx(p.x, p.y, p.z)] = id;
        }
    }
    fn solid(&self, p: IVec3) -> bool {
        let b = self.get(p);
        b != AIR && b != TORCH
    }

    fn generate() -> World {
        let mut w = World { blocks: vec![AIR; WX * WY * WZ] };
        for x in 0..WX as i32 {
            for z in 0..WZ as i32 {
                let h = terrain_height(x, z);
                for y in 0..=h {
                    let id = if y == h { GRASS } else if y >= h - 3 { DIRT } else { STONE };
                    w.blocks[Self::idx(x, y, z)] = id;
                }
            }
        }
        // trees
        for x in (3..WX as i32 - 3).step_by(2) {
            for z in (3..WZ as i32 - 3).step_by(2) {
                if hash2(x, z, 7777) > 0.985 {
                    let h = terrain_height(x, z);
                    if h < 4 || h > 44 {
                        continue;
                    }
                    let trunk = 4 + (hash2(x, z, 31) * 2.0) as i32;
                    for dy in 1..=trunk {
                        w.set(IVec3::new(x, h + dy, z), LOG);
                    }
                    for dx in -2..=2i32 {
                        for dz in -2..=2i32 {
                            for dy in trunk - 2..=trunk + 1 {
                                let r = dx * dx + dz * dz + (dy - trunk) * (dy - trunk) * 2;
                                let p = IVec3::new(x + dx, h + dy, z + dz);
                                if r <= 5 && w.get(p) == AIR {
                                    w.set(p, LEAVES);
                                }
                            }
                        }
                    }
                }
            }
        }
        w
    }
}

// DDA raycast for block targeting. Returns (hit cell, face normal of entry).
fn raycast(world: &World, ro: Vec3, rd: Vec3, max_t: f32) -> Option<(IVec3, IVec3)> {
    let mut cell = ro.floor().as_ivec3();
    let stp = rd.signum().as_ivec3();
    let inv = Vec3::new(
        1.0 / if rd.x.abs() < 1e-6 { 1e-6f32.copysign(rd.x) } else { rd.x },
        1.0 / if rd.y.abs() < 1e-6 { 1e-6f32.copysign(rd.y) } else { rd.y },
        1.0 / if rd.z.abs() < 1e-6 { 1e-6f32.copysign(rd.z) } else { rd.z },
    );
    let tdelta = inv.abs();
    let mut tm = (cell.as_vec3() + stp.max(IVec3::ZERO).as_vec3() - ro) * inv;
    let mut normal = IVec3::ZERO;
    let mut t = 0.0;
    while t <= max_t {
        if world.get(cell) != AIR {
            return Some((cell, normal));
        }
        if tm.x < tm.y && tm.x < tm.z {
            cell.x += stp.x; t = tm.x; tm.x += tdelta.x; normal = IVec3::new(-stp.x, 0, 0);
        } else if tm.y < tm.z {
            cell.y += stp.y; t = tm.y; tm.y += tdelta.y; normal = IVec3::new(0, -stp.y, 0);
        } else {
            cell.z += stp.z; t = tm.z; tm.z += tdelta.z; normal = IVec3::new(0, 0, -stp.z);
        }
    }
    None
}

// ---------------- player ----------------

struct Player {
    pos: Vec3, // feet center
    vel: Vec3,
    yaw: f32,
    pitch: f32,
    on_ground: bool,
}

impl Player {
    fn aabb_cells(pos: Vec3) -> impl Iterator<Item = IVec3> {
        let e = 1e-4;
        let (x0, x1) = ((pos.x - PLAYER_HALF_W + e).floor() as i32, (pos.x + PLAYER_HALF_W - e).floor() as i32);
        let (y0, y1) = ((pos.y + e).floor() as i32, (pos.y + PLAYER_H - e).floor() as i32);
        let (z0, z1) = ((pos.z - PLAYER_HALF_W + e).floor() as i32, (pos.z + PLAYER_HALF_W - e).floor() as i32);
        (y0..=y1).flat_map(move |y| (x0..=x1).flat_map(move |x| (z0..=z1).map(move |z| IVec3::new(x, y, z))))
    }

    fn has_support(world: &World, pos: Vec3) -> bool {
        let y = (pos.y - 0.06).floor() as i32;
        let e = 0.02;
        for &x in &[pos.x - PLAYER_HALF_W + e, pos.x + PLAYER_HALF_W - e] {
            for &z in &[pos.z - PLAYER_HALF_W + e, pos.z + PLAYER_HALF_W - e] {
                if world.solid(IVec3::new(x.floor() as i32, y, z.floor() as i32)) {
                    return true;
                }
            }
        }
        false
    }

    fn move_axis(&mut self, world: &World, axis: usize, delta: f32) {
        if delta == 0.0 {
            return;
        }
        let mut pos = self.pos;
        pos[axis] += delta;
        let e = 1e-3;
        for cell in Self::aabb_cells(pos).collect::<Vec<_>>() {
            if !world.solid(cell) {
                continue;
            }
            match axis {
                0 => {
                    if delta > 0.0 { pos.x = cell.x as f32 - PLAYER_HALF_W - e } else { pos.x = (cell.x + 1) as f32 + PLAYER_HALF_W + e }
                    self.vel.x = 0.0;
                }
                1 => {
                    if delta > 0.0 {
                        pos.y = cell.y as f32 - PLAYER_H - e;
                    } else {
                        pos.y = (cell.y + 1) as f32;
                        self.on_ground = true;
                    }
                    self.vel.y = 0.0;
                }
                _ => {
                    if delta > 0.0 { pos.z = cell.z as f32 - PLAYER_HALF_W - e } else { pos.z = (cell.z + 1) as f32 + PLAYER_HALF_W + e }
                    self.vel.z = 0.0;
                }
            }
        }
        self.pos = pos;
    }

    fn update(&mut self, world: &World, input: &Input, dt: f32) {
        let speed = if input.sneak { 1.31 } else if input.sprint { 5.6 } else { 4.32 };
        let fwd = Vec3::new(self.yaw.sin(), 0.0, -self.yaw.cos());
        let right = Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin());
        let mut wish = Vec3::ZERO;
        if input.fwd { wish += fwd }
        if input.back { wish -= fwd }
        if input.right { wish += right }
        if input.left { wish -= right }
        let wish = wish.normalize_or_zero() * speed;

        let accel = if self.on_ground { 22.0 } else { 5.0 };
        let k = (accel * dt).min(1.0);
        self.vel.x += (wish.x - self.vel.x) * k;
        self.vel.z += (wish.z - self.vel.z) * k;
        self.vel.y -= GRAVITY * dt;
        if input.jump && self.on_ground {
            self.vel.y = JUMP_V;
        }

        let was_grounded = self.on_ground;
        let guard = input.sneak && was_grounded && Self::has_support(world, self.pos);
        self.on_ground = false;

        for axis in [0usize, 2] {
            let before = self.pos;
            self.move_axis(world, axis, self.vel[axis] * dt);
            if guard && !Self::has_support(world, self.pos) {
                self.pos = before; // sneaking: never walk off an edge
                self.vel[axis] = 0.0;
            }
        }
        self.move_axis(world, 1, self.vel.y * dt);

        if self.pos.y < -10.0 {
            // fell out of the world: respawn on top
            self.pos.y = WY as f32;
            self.vel = Vec3::ZERO;
        }
    }
}

// ---------------- input ----------------

#[derive(Default)]
struct Input {
    fwd: bool,
    back: bool,
    left: bool,
    right: bool,
    jump: bool,
    sneak: bool,
    sprint: bool,
}

// ---------------- GPU uniforms ----------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sun: [f32; 4],
    hl: [i32; 4],
    misc: [f32; 4],
    misc2: [f32; 4],
    lights: [[f32; 4]; MAX_LIGHTS],
}

// ---------------- app state ----------------

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    vox_buf: wgpu::Buffer,

    world: World,
    player: Player,
    input: Input,
    torches: Vec<IVec3>,

    captured: bool,
    hold_torch: bool,
    selected: usize,
    bob: f32,
    sneak_anim: f32,
    eye_h: f32,
    start: Instant,
    last_frame: Instant,
}

impl State {
    async fn new(window: Arc<Window>) -> State {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).expect("create surface");
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("no Vulkan adapter found");
        let info = adapter.get_info();
        println!("GPU: {} | backend: {:?}", info.name, info.backend);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .expect("request device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let world = World::generate();
        let vox_u32: Vec<u32> = world.blocks.iter().map(|&b| b as u32).collect();

        use wgpu::util::DeviceExt;
        let vox_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("voxels"),
            contents: bytemuck::cast_slice(&vox_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raytracer"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: vox_buf.as_entire_binding() },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // spawn at the center, on the surface
        let (sx, sz) = (WX as i32 / 2, WZ as i32 / 2);
        let sy = terrain_height(sx, sz) + 1;
        let player = Player {
            pos: Vec3::new(sx as f32 + 0.5, sy as f32 + 0.1, sz as f32 + 0.5),
            vel: Vec3::ZERO,
            yaw: 0.6,
            pitch: -0.1,
            on_ground: false,
        };

        State {
            window,
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group,
            ubuf,
            vox_buf,
            world,
            player,
            input: Input::default(),
            torches: Vec::new(),
            captured: false,
            hold_torch: true,
            selected: 0,
            bob: 0.0,
            sneak_anim: 0.0,
            eye_h: 1.62,
            start: Instant::now(),
            last_frame: Instant::now(),
        }
    }

    fn capture(&mut self, grab: bool) {
        let mode = if grab { CursorGrabMode::Confined } else { CursorGrabMode::None };
        if self.window.set_cursor_grab(mode).is_ok() {
            self.window.set_cursor_visible(!grab);
            self.captured = grab;
        }
    }

    fn write_voxel(&mut self, p: IVec3, id: u8) {
        self.world.set(p, id);
        if World::in_bounds(p) {
            let off = World::idx(p.x, p.y, p.z) as u64 * 4;
            self.queue.write_buffer(&self.vox_buf, off, &(id as u32).to_le_bytes());
        }
    }

    fn eye(&self) -> Vec3 {
        self.player.pos + Vec3::new(0.0, self.eye_h, 0.0)
    }

    fn look_dir(&self) -> Vec3 {
        let (yaw, pitch) = (self.player.yaw, self.player.pitch);
        Vec3::new(pitch.cos() * yaw.sin(), pitch.sin(), -pitch.cos() * yaw.cos())
    }

    fn break_block(&mut self) {
        if let Some((cell, _)) = raycast(&self.world, self.eye(), self.look_dir(), REACH) {
            if self.world.get(cell) == TORCH {
                self.torches.retain(|&t| t != cell);
            }
            self.write_voxel(cell, AIR);
        }
    }

    fn place_block(&mut self) {
        let item = HOTBAR[self.selected];
        let Some((cell, normal)) = raycast(&self.world, self.eye(), self.look_dir(), REACH) else {
            return;
        };
        let target = cell + normal;
        if normal == IVec3::ZERO || self.world.get(target) != AIR || !World::in_bounds(target) {
            return;
        }
        if item == TORCH {
            // torches need solid ground beneath them
            if !self.world.solid(target - IVec3::Y) {
                return;
            }
            if self.torches.len() < 512 {
                self.torches.push(target);
                self.write_voxel(target, TORCH);
            }
        } else {
            // don't place a block inside the player
            let p = self.player.pos;
            let overlap = (target.x as f32) < p.x + PLAYER_HALF_W
                && (target.x + 1) as f32 > p.x - PLAYER_HALF_W
                && (target.y as f32) < p.y + PLAYER_H
                && (target.y + 1) as f32 > p.y
                && (target.z as f32) < p.z + PLAYER_HALF_W
                && (target.z + 1) as f32 > p.z - PLAYER_HALF_W;
            if !overlap {
                self.write_voxel(target, item);
            }
        }
    }

    fn update_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;
        let time = (now - self.start).as_secs_f32();

        if self.captured {
            self.player.update(&self.world, &self.input, dt);
        }
        if std::env::var("MC_DEBUG").is_ok() && (time * 2.0) as u32 != ((time - dt) * 2.0) as u32 {
            println!(
                "pos=({:.2},{:.2},{:.2}) ground={} h_at={}",
                self.player.pos.x, self.player.pos.y, self.player.pos.z,
                self.player.on_ground,
                terrain_height(self.player.pos.x as i32, self.player.pos.z as i32)
            );
        }

        // view bob & smooth sneak crouch
        let hspeed = Vec3::new(self.player.vel.x, 0.0, self.player.vel.z).length();
        if self.player.on_ground && hspeed > 0.3 {
            self.bob += hspeed * dt * 1.8;
        }
        let sneak_target = if self.input.sneak { 1.0 } else { 0.0 };
        self.sneak_anim += (sneak_target - self.sneak_anim) * (12.0 * dt).min(1.0);
        self.eye_h = 1.62 - 0.27 * self.sneak_anim;

        // camera basis
        let fwd = self.look_dir();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        let eye = self.eye();

        // sun direction (day/night cycle)
        let ang = time * std::f32::consts::TAU / DAY_LENGTH + 0.45;
        let sun = Vec3::new(ang.cos(), ang.sin(), 0.3).normalize();

        // targeted block highlight
        let hl = raycast(&self.world, eye, fwd, REACH);

        // nearest torches become point lights
        let ppos = self.player.pos;
        let mut torches: Vec<IVec3> = self.torches.clone();
        torches.sort_by(|a, b| {
            let da = (a.as_vec3() - ppos).length_squared();
            let db = (b.as_vec3() - ppos).length_squared();
            da.partial_cmp(&db).unwrap()
        });
        let mut lights = [[0.0f32; 4]; MAX_LIGHTS];
        let n_lights = torches.len().min(MAX_LIGHTS);
        for (i, t) in torches.iter().take(MAX_LIGHTS).enumerate() {
            lights[i] = [
                t.x as f32 + 0.5,
                t.y as f32 + 0.7,
                t.z as f32 + 0.5,
                hash2(t.x * 13 + t.y, t.z * 7, 5),
            ];
        }

        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let uniforms = Uniforms {
            cam_pos: [eye.x, eye.y, eye.z, time],
            cam_fwd: [fwd.x, fwd.y, fwd.z, w / h],
            cam_right: [right.x, right.y, right.z, (70f32.to_radians() * 0.5).tan()],
            cam_up: [up.x, up.y, up.z, self.bob],
            sun: [sun.x, sun.y, sun.z, 0.0],
            hl: match hl {
                Some((c, _)) => [c.x, c.y, c.z, 1],
                None => [0, 0, 0, 0],
            },
            misc: [w, h, n_lights as f32, if self.hold_torch { 1.0 } else { 0.0 }],
            misc2: [self.selected as f32, self.sneak_anim, 0.0, 0.0],
            lights,
        };
        self.queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&uniforms));

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(_) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &self.bind_group, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        frame.present();
    }

    fn key(&mut self, code: KeyCode, pressed: bool) {
        match code {
            KeyCode::KeyW => self.input.fwd = pressed,
            KeyCode::KeyS => self.input.back = pressed,
            KeyCode::KeyA => self.input.left = pressed,
            KeyCode::KeyD => self.input.right = pressed,
            KeyCode::Space => self.input.jump = pressed,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.sneak = pressed,
            KeyCode::ControlLeft => self.input.sprint = pressed,
            KeyCode::KeyF if pressed => self.hold_torch = !self.hold_torch,
            KeyCode::Escape if pressed => self.capture(false),
            KeyCode::Digit1 if pressed => self.selected = 0,
            KeyCode::Digit2 if pressed => self.selected = 1,
            KeyCode::Digit3 if pressed => self.selected = 2,
            KeyCode::Digit4 if pressed => self.selected = 3,
            KeyCode::Digit5 if pressed => self.selected = 4,
            KeyCode::Digit6 if pressed => self.selected = 5,
            _ => {}
        }
    }
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("MC-lite (Vulkan RT) | WASD移动 空格跳 Shift潜行 Ctrl疾跑 | 左键挖 右键放 | 1-6/滚轮选物品 F副手火把 | Esc释放鼠标")
                    .with_inner_size(LogicalSize::new(1280, 720)),
            )
            .expect("create window"),
        );
        let mut state = pollster::block_on(State::new(window));
        state.capture(true);
        state.window.request_redraw();
        self.state = Some(state);
        println!("Controls: WASD move | Space jump | Shift sneak | Ctrl sprint");
        println!("          LMB break | RMB place | 1-6 / wheel hotbar | F offhand torch | Esc cursor");
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                state.config.width = size.width.max(1);
                state.config.height = size.height.max(1);
                state.surface.configure(&state.device, &state.config);
            }
            WindowEvent::Focused(false) => state.capture(false),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    state.key(code, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseInput { state: btn_state, button, .. } => {
                if btn_state == ElementState::Pressed {
                    if !state.captured {
                        state.capture(true);
                    } else {
                        match button {
                            MouseButton::Left => state.break_block(),
                            MouseButton::Right => state.place_block(),
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                if dy < 0.0 {
                    state.selected = (state.selected + 1) % HOTBAR.len();
                } else if dy > 0.0 {
                    state.selected = (state.selected + HOTBAR.len() - 1) % HOTBAR.len();
                }
            }
            WindowEvent::RedrawRequested => {
                state.update_and_render();
                state.window.request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(state) = self.state.as_mut() else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if state.captured {
                state.player.yaw += dx as f32 * 0.0024;
                state.player.pitch = (state.player.pitch - dy as f32 * 0.0024).clamp(-1.55, 1.55);
            }
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run");
}
