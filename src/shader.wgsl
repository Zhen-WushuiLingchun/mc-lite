// MC-lite — fully ray-traced voxel renderer.
// Every pixel: primary ray (DDA), sun shadow ray, per-torch shadow rays, AO rays.

const WX: i32 = 256;
const WY: i32 = 64;
const WZ: i32 = 256;
const TORCH: u32 = 7u;
const TORCH_RANGE: f32 = 14.0;
const TORCH_COLOR: vec3<f32> = vec3<f32>(1.0, 0.62, 0.30);

struct U {
    cam_pos: vec4<f32>,   // xyz = eye, w = time
    cam_fwd: vec4<f32>,   // xyz, w = aspect
    cam_right: vec4<f32>, // xyz, w = tan(fov/2)
    cam_up: vec4<f32>,    // xyz, w = bob phase
    sun: vec4<f32>,       // xyz = sun dir
    hl: vec4<i32>,        // xyz = highlighted cell, w = valid
    misc: vec4<f32>,      // res.xy, n_lights, hold_torch
    misc2: vec4<f32>,     // selected slot, sneak amount, unused, unused
    lights: array<vec4<f32>, 32>, // xyz = torch pos, w = flicker seed
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> vox: array<u32>;

fn voxel(c: vec3<i32>) -> u32 {
    if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= WX || c.y >= WY || c.z >= WZ) { return 0u; }
    return vox[u32(c.x + WX * (c.z + WZ * c.y))];
}

// ---------- hashing / noise ----------

fn hashu(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}
fn hash1(p: vec3<i32>) -> f32 {
    let h = hashu(u32(p.x) * 374761393u ^ u32(p.y) * 668265263u ^ u32(p.z) * 2246822519u);
    return f32(h & 0xffffffu) / 16777216.0;
}

// ---------- procedural 16x16 block textures ----------

fn face_uv(local: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    if (abs(n.y) > 0.5) { return local.xz; }
    if (abs(n.x) > 0.5) { return local.zy; }
    return local.xy;
}

fn block_albedo(id: u32, local: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let uv = face_uv(local, n);
    let tx = vec2<i32>(vec2<f32>(floor(uv * 16.0)));
    let t = vec3<i32>(tx.x, tx.y, i32(id));
    let h = hash1(t);
    let h2 = hash1(t + vec3<i32>(57, 113, 7));

    switch id {
        case 1u: { // grass block
            let grass = vec3<f32>(0.32, 0.58, 0.22) * (0.8 + 0.4 * h);
            let dirt = vec3<f32>(0.45, 0.32, 0.22) * (0.75 + 0.5 * h);
            if (n.y > 0.5) { return grass; }
            if (n.y < -0.5) { return dirt; }
            if (local.y > 0.8125 - 0.0625 * step(0.5, h2)) { return grass; } // ragged grass rim
            return dirt;
        }
        case 2u: { return vec3<f32>(0.45, 0.32, 0.22) * (0.75 + 0.5 * h); } // dirt
        case 3u: { // stone
            var c = vec3<f32>(0.55, 0.55, 0.57) * (0.82 + 0.25 * h);
            if (h2 > 0.82) { c *= 0.8; }
            return c;
        }
        case 4u: { // log
            if (abs(n.y) > 0.5) {
                let r = length(uv - 0.5);
                let ring = 0.75 + 0.25 * sin(r * 40.0);
                return vec3<f32>(0.60, 0.47, 0.27) * ring;
            }
            let bark = hash1(vec3<i32>(tx.x, tx.y / 4, 99));
            return vec3<f32>(0.36, 0.27, 0.15) * (0.7 + 0.5 * bark);
        }
        case 5u: { // leaves
            var c = vec3<f32>(0.18, 0.42, 0.13) * (0.6 + 0.6 * h);
            if (h2 < 0.18) { c *= 0.45; }
            return c;
        }
        case 6u: { // planks
            var c = vec3<f32>(0.66, 0.51, 0.30) * (0.85 + 0.2 * h);
            if (fract(uv.y * 4.0) < 0.07) { c *= 0.6; }
            let plank = i32(floor(uv.y * 4.0));
            if (fract(uv.x + hash1(vec3<i32>(plank, 0, 31))) < 0.04) { c *= 0.6; }
            return c;
        }
        default: { return vec3<f32>(0.9, 0.1, 0.9); }
    }
}

// ---------- ray / world intersection (DDA voxel traversal) ----------

struct Hit {
    ok: u32, // 0 miss, 1 block, 2 torch
    id: u32,
    t: f32,
    cell: vec3<i32>,
    n: vec3<f32>,
}

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    let s = sign(d);
    let a = max(abs(d), vec3<f32>(1e-5));
    return select(vec3<f32>(1.0), s, s != vec3<f32>(0.0)) / a;
}

fn torch_box(cell: vec3<i32>) -> array<vec3<f32>, 2> {
    let b = vec3<f32>(cell);
    return array<vec3<f32>, 2>(b + vec3<f32>(0.4375, 0.0, 0.4375), b + vec3<f32>(0.5625, 0.625, 0.5625));
}

fn trace(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> Hit {
    var h: Hit;
    h.ok = 0u;
    let inv = safe_inv(rd);
    var cell = vec3<i32>(floor(ro));
    let stp = vec3<i32>(sign(rd));
    let tdelta = abs(inv);
    var tm = (vec3<f32>(cell) + max(vec3<f32>(stp), vec3<f32>(0.0)) - ro) * inv;
    var t = 0.0;
    var n = vec3<f32>(0.0);

    for (var i = 0; i < 400; i++) {
        let id = voxel(cell);
        if (id == TORCH) {
            let bb = torch_box(cell);
            let t0 = (bb[0] - ro) * inv;
            let t1 = (bb[1] - ro) * inv;
            let tmin3 = min(t0, t1);
            let tmax3 = max(t0, t1);
            let tn = max(max(tmin3.x, tmin3.y), tmin3.z);
            let tf = min(min(tmax3.x, tmax3.y), tmax3.z);
            if (tn <= tf && tf > 0.0 && tn < tmax) {
                h.ok = 2u; h.id = id; h.t = max(tn, 0.0); h.cell = cell;
                if (tn == tmin3.x) { h.n = vec3<f32>(-sign(rd.x), 0.0, 0.0); }
                else if (tn == tmin3.y) { h.n = vec3<f32>(0.0, -sign(rd.y), 0.0); }
                else { h.n = vec3<f32>(0.0, 0.0, -sign(rd.z)); }
                return h;
            }
            // ray misses the slim torch box: keep traversing
        } else if (id != 0u) {
            h.ok = 1u; h.id = id; h.t = t; h.cell = cell; h.n = n;
            return h;
        }
        if (tm.x < tm.y && tm.x < tm.z) {
            cell.x += stp.x; t = tm.x; tm.x += tdelta.x; n = vec3<f32>(-f32(stp.x), 0.0, 0.0);
        } else if (tm.y < tm.z) {
            cell.y += stp.y; t = tm.y; tm.y += tdelta.y; n = vec3<f32>(0.0, -f32(stp.y), 0.0);
        } else {
            cell.z += stp.z; t = tm.z; tm.z += tdelta.z; n = vec3<f32>(0.0, 0.0, -f32(stp.z));
        }
        if (t > tmax) { break; }
        if ((cell.y >= WY && stp.y >= 0) || (cell.y < 0 && stp.y <= 0)) { break; }
        if ((cell.x < 0 && stp.x <= 0) || (cell.x >= WX && stp.x >= 0)) { break; }
        if ((cell.z < 0 && stp.z <= 0) || (cell.z >= WZ && stp.z >= 0)) { break; }
    }
    return h;
}

// Shadow ray: 1.0 = lit, 0.0 = occluded. Torches never block light.
fn visibility(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> f32 {
    let inv = safe_inv(rd);
    var cell = vec3<i32>(floor(ro));
    let stp = vec3<i32>(sign(rd));
    let tdelta = abs(inv);
    var tm = (vec3<f32>(cell) + max(vec3<f32>(stp), vec3<f32>(0.0)) - ro) * inv;
    var t = 0.0;
    for (var i = 0; i < 200; i++) {
        let id = voxel(cell);
        if (id != 0u && id != TORCH) { return 0.0; }
        if (tm.x < tm.y && tm.x < tm.z) { cell.x += stp.x; t = tm.x; tm.x += tdelta.x; }
        else if (tm.y < tm.z) { cell.y += stp.y; t = tm.y; tm.y += tdelta.y; }
        else { cell.z += stp.z; t = tm.z; tm.z += tdelta.z; }
        if (t > tmax) { return 1.0; }
        if (cell.y >= WY && stp.y >= 0) { return 1.0; }
        if ((cell.y < 0 && stp.y <= 0)
            || (cell.x < 0 && stp.x <= 0) || (cell.x >= WX && stp.x >= 0)
            || (cell.z < 0 && stp.z <= 0) || (cell.z >= WZ && stp.z >= 0)) { return 1.0; }
    }
    return 1.0;
}

// Ray-traced ambient occlusion: 3 hemisphere rays.
fn ambient_occlusion(p: vec3<f32>, n: vec3<f32>, seed: vec3<i32>) -> f32 {
    var occ = 0.0;
    for (var i = 0; i < 3; i++) {
        let s = seed + vec3<i32>(i * 17, i * 31, i * 13);
        let r = vec3<f32>(hash1(s), hash1(s + vec3<i32>(1, 2, 3)), hash1(s + vec3<i32>(4, 5, 6))) * 2.0 - 1.0;
        let dir = normalize(n * 1.1 + normalize(r + vec3<f32>(0.0, 0.0, 1e-4)));
        occ += 1.0 - visibility(p, dir, 3.0);
    }
    return 1.0 - 0.55 * (occ / 3.0);
}

// ---------- sky ----------

fn day_factor() -> f32 {
    return clamp(u.sun.y * 2.5 + 0.15, 0.0, 1.0);
}

fn sky(rd: vec3<f32>) -> vec3<f32> {
    let sd = u.sun.xyz;
    let day = day_factor();
    let zen = mix(vec3<f32>(0.012, 0.018, 0.045), vec3<f32>(0.27, 0.52, 0.92), day);
    let hor = mix(vec3<f32>(0.03, 0.03, 0.07), vec3<f32>(0.72, 0.82, 0.95), day);
    var c = mix(hor, zen, clamp(rd.y * 1.6 + 0.15, 0.0, 1.0));
    let s = max(dot(rd, sd), 0.0);
    c += vec3<f32>(1.0, 0.9, 0.7) * pow(s, 1500.0) * 12.0 * step(0.0, sd.y + 0.05);
    c += vec3<f32>(1.0, 0.45, 0.18) * pow(s, 6.0) * 0.35 * (1.0 - day) * step(0.0, sd.y + 0.3);
    // moon disc
    let m = max(dot(rd, -sd), 0.0);
    c += vec3<f32>(0.75, 0.82, 1.0) * pow(m, 2000.0) * 3.0 * step(0.0, -sd.y + 0.05);
    if (day < 0.4) {
        let sp = vec3<i32>(floor(rd * 300.0));
        let hs = hash1(sp);
        if (hs > 0.9975) { c += vec3<f32>(0.9) * (0.4 - day) * 2.5; }
    }
    return c;
}

// ---------- torch light contribution at a surface point ----------

fn torch_light(alb: vec3<f32>, p: vec3<f32>, n: vec3<f32>, lpos: vec3<f32>, range: f32,
               intensity: f32, seed: f32, shadow: bool) -> vec3<f32> {
    let dv = lpos - p;
    let d = length(dv);
    if (d >= range) { return vec3<f32>(0.0); }
    let ldir = dv / d;
    let ndl = max(dot(n, ldir), 0.0);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    var vis = 1.0;
    if (shadow) { vis = visibility(p, ldir, d - 0.25); }
    if (vis <= 0.0) { return vec3<f32>(0.0); }
    let time = u.cam_pos.w;
    let fl = 0.85 + 0.15 * sin(time * 10.0 + seed * 39.0) * sin(time * 6.3 + seed * 17.0);
    let att = 1.0 - d / range;
    // cap so close-range torch light doesn't blow out in daylight
    return alb * TORCH_COLOR * min(ndl * vis * att * att * intensity * fl, 1.15);
}

// ---------- shading ----------

fn shade(hit: Hit, ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    let p = ro + rd * hit.t;
    let local = clamp(p - vec3<f32>(hit.cell), vec3<f32>(0.0), vec3<f32>(1.0));
    let n = hit.n;
    let time = u.cam_pos.w;

    var alb: vec3<f32>;
    var emis = vec3<f32>(0.0);
    if (hit.id == TORCH) {
        if (local.y > 0.47) { // glowing head
            let fl = 0.8 + 0.25 * sin(time * 11.0 + f32(hit.cell.x + hit.cell.z) * 3.1);
            return vec3<f32>(1.0, 0.65, 0.25) * (2.2 * fl) + vec3<f32>(1.0, 0.3, 0.0) * 0.3;
        }
        alb = vec3<f32>(0.42, 0.31, 0.17);
        emis = TORCH_COLOR * 0.15 * local.y; // stick warmed by its own flame
    } else {
        alb = block_albedo(hit.id, local, n);
    }

    let sd = u.sun.xyz;
    let day = day_factor();
    let po = p + n * 0.0015;
    var col = vec3<f32>(0.0);

    // sky ambient with ray-traced AO
    let ao = ambient_occlusion(po, n, hit.cell * 7 + vec3<i32>(local * 15.0));
    let amb = (0.34 * day + 0.035) * (0.66 + 0.34 * n.y);
    col += alb * amb * ao;

    // sun: ray-traced hard shadow
    let ndl = max(dot(n, sd), 0.0);
    if (ndl > 0.0 && day > 0.001) {
        let vis = visibility(po, sd, 130.0);
        col += alb * vec3<f32>(1.0, 0.95, 0.82) * (ndl * vis * 1.25 * day);
    }

    // moon: opposite the sun, cool dim light with ray-traced shadows at night
    let moon = clamp(-u.sun.y * 2.5, 0.0, 1.0);
    let ndlm = max(dot(n, -sd), 0.0);
    if (ndlm > 0.0 && moon > 0.001) {
        let vis = visibility(po, -sd, 130.0);
        col += alb * vec3<f32>(0.50, 0.62, 0.95) * (ndlm * vis * 0.22 * moon);
    }

    // placed torches: ray-traced point-light shadows
    let nl = u32(u.misc.z);
    for (var i = 0u; i < nl; i++) {
        col += torch_light(alb, po, n, u.lights[i].xyz, TORCH_RANGE, 3.2, u.lights[i].w, true);
    }

    // held torch: light source at the eye — every primary-visible point is
    // unoccluded from the eye by construction, so no shadow ray is needed.
    if (u.misc.w > 0.5) {
        col += torch_light(alb, po, n, u.cam_pos.xyz, 12.0, 2.4, 0.5, false);
    }

    col += emis;

    // block highlight outline
    if (u.hl.w == 1 && all(hit.cell == u.hl.xyz) && hit.ok == 1u) {
        let uv = face_uv(local, n);
        let e = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        if (e < 0.035) { col = mix(col, vec3<f32>(1.0), 0.55); }
    }

    // distance fog towards sky color
    let fog = 1.0 - exp(-hit.t * 0.007);
    return mix(col, sky(rd), fog * fog);
}

// ---------- held torch (ray-traced in view space) ----------

struct HeldHit { ok: u32, t: f32, col: vec3<f32>, }

fn held_torch(rd: vec3<f32>) -> HeldHit {
    var r: HeldHit;
    r.ok = 0u;
    if (u.misc.w < 0.5) { return r; }
    let time = u.cam_pos.w;
    let bob = u.cam_up.w;
    let rv = vec3<f32>(dot(rd, u.cam_right.xyz), dot(rd, u.cam_up.xyz), dot(rd, u.cam_fwd.xyz));
    let c = vec3<f32>(-0.34 + 0.013 * sin(bob * 0.5), -0.28 + 0.022 * sin(bob) - 0.07 * u.misc2.y, 0.58);
    let half = vec3<f32>(0.030, 0.115, 0.030);
    let inv = safe_inv(rv);
    let t0 = (c - half) * inv;
    let t1 = (c + half) * inv;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let tn = max(max(tmin3.x, tmin3.y), tmin3.z);
    let tf = min(min(tmax3.x, tmax3.y), tmax3.z);
    let fl = 0.8 + 0.2 * sin(time * 11.0) * sin(time * 7.7 + 2.0);
    if (tn <= tf && tn > 0.0) {
        r.ok = 1u;
        r.t = tn;
        let hp = rv * tn;
        let hy = (hp.y - (c.y - half.y)) / (2.0 * half.y);
        if (hy > 0.76) {
            r.col = vec3<f32>(1.0, 0.58, 0.18) * (1.9 * fl);
        } else {
            let stripe = 0.85 + 0.3 * hash1(vec3<i32>(i32(hy * 14.0), 3, 8));
            r.col = vec3<f32>(0.42, 0.31, 0.17) * stripe * (0.35 + 0.85 * hy);
        }
    }
    // soft flame glow above the tip
    let fp = c + vec3<f32>(0.0, half.y + 0.025, 0.0);
    let tproj = dot(fp, rv);
    if (tproj > 0.0) {
        let dperp = length(fp - rv * tproj);
        let glow = exp(-dperp * dperp * 5500.0) * fl;
        r.col += vec3<f32>(1.0, 0.55, 0.2) * glow * 1.6;
        if (glow > 0.25 && r.ok == 0u) { r.ok = 2u; r.t = tproj; } // additive-only glow
    }
    return r;
}

// ---------- HUD ----------

fn hud(col_in: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    var hotbar = array<u32, 6>(1u, 2u, 3u, 6u, 4u, 7u);
    var col = col_in;
    let res = u.misc.xy;
    let cx = res * 0.5;

    // crosshair
    let d = abs(px - cx);
    if ((d.x < 1.5 && d.y < 11.0) || (d.y < 1.5 && d.x < 11.0)) {
        col = clamp(vec3<f32>(1.0) - col * 2.0, vec3<f32>(0.25), vec3<f32>(1.0));
    }

    // hotbar: 6 slots
    let s = 52.0;
    let gap = 5.0;
    let total = 6.0 * s + 5.0 * gap;
    let origin = vec2<f32>(cx.x - total * 0.5, res.y - s - 14.0);
    for (var i = 0; i < 6; i++) {
        let o = origin + vec2<f32>(f32(i) * (s + gap), 0.0);
        let q = px - o;
        if (q.x >= 0.0 && q.y >= 0.0 && q.x < s && q.y < s) {
            let selected = i32(u.misc2.x) == i;
            let b = min(min(q.x, s - q.x), min(q.y, s - q.y));
            if (b < select(2.5, 4.0, selected)) {
                col = select(vec3<f32>(0.25, 0.25, 0.28), vec3<f32>(0.95), selected);
            } else {
                col = mix(col, vec3<f32>(0.07, 0.07, 0.09), 0.72);
                let iuv = (q - s * 0.18) / (s * 0.64);
                if (iuv.x >= 0.0 && iuv.x < 1.0 && iuv.y >= 0.0 && iuv.y < 1.0) {
                    let id = hotbar[i];
                    if (id == TORCH) {
                        if (abs(iuv.x - 0.5) < 0.09 && iuv.y > 0.15 && iuv.y < 0.95) {
                            col = vec3<f32>(0.42, 0.31, 0.17);
                            if (iuv.y < 0.38) { col = vec3<f32>(1.0, 0.65, 0.25) * 1.5; }
                        }
                    } else {
                        let lc = vec3<f32>(iuv.x, 1.0 - iuv.y, 0.0);
                        col = block_albedo(id, lc, vec3<f32>(0.0, 0.0, 1.0)) * (0.55 + 0.45 * (1.0 - iuv.y));
                    }
                }
            }
        }
    }
    return col;
}

// ---------- entry points ----------

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(pos[vi], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) fragpos: vec4<f32>) -> @location(0) vec4<f32> {
    let res = u.misc.xy;
    let uv = (fragpos.xy / res) * 2.0 - 1.0;
    let aspect = u.cam_fwd.w;
    let tf = u.cam_right.w;
    let rd = normalize(u.cam_fwd.xyz
        + u.cam_right.xyz * (uv.x * tf * aspect)
        - u.cam_up.xyz * (uv.y * tf));
    let ro = u.cam_pos.xyz;

    let hit = trace(ro, rd, 320.0);
    var col: vec3<f32>;
    if (hit.ok != 0u) {
        col = shade(hit, ro, rd);
    } else {
        col = sky(rd);
    }

    // held torch occludes the world (it is closer than everything)
    let held = held_torch(rd);
    if (held.ok == 1u) {
        col = held.col;
    } else if (held.ok == 2u) {
        col += held.col;
    } else if (u.misc.w > 0.5) {
        col += held.col; // residual glow
    }

    // tonemap (output surface is sRGB)
    col = 1.0 - exp(-col * 1.7);

    col = hud(col, fragpos.xy);
    return vec4<f32>(col, 1.0);
}
