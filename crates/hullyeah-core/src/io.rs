use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::sync::Arc;
use crate::bake::compute_seam_tangents;
use crate::math::{Mat4, Vec2, Vec3};
use crate::mesh::{AssetState, Mesh};
use crate::png::{decode_png, encode_png_rgb};

/// Parse Wavefront `.obj` (supports `v`, `vt`, `f v`, `f v/vt`, `f v/vt/vn`, `f v//vn`, n-gon fan triangulation, negative indices).
pub fn parse_obj(src: &str, name: impl Into<String>) -> Result<Mesh, String> {
    let mut mesh = Mesh::new(name);
    let mut vts: Vec<Vec2> = Vec::new();
    let mut tri_uvs: Vec<[Vec2; 3]> = Vec::new();
    let mut all_have_uv = true;

    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut parts = t.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vertex x")?;
                let y: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vertex y")?;
                let z: f64 = parts.next().and_then(|s| s.parse().ok()).ok_or("invalid OBJ vertex z")?;
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    mesh.verts.push(Vec3::new(x, y, z));
                } else {
                    mesh.verts.push(Vec3::ZERO);
                }
            }
            Some("vt") => {
                let u: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                vts.push(Vec2::new(
                    if u.is_finite() { u } else { 0.0 },
                    if v.is_finite() { v } else { 0.0 },
                ));
            }
            Some("f") => {
                let mut idxs: Vec<(usize, Option<Vec2>)> = Vec::new();
                for tok in parts {
                    let mut segs = tok.split('/');
                    let v_str = segs.next().unwrap_or("");
                    let vt_str = segs.next().unwrap_or("");
                    if let Ok(vi) = v_str.parse::<isize>() {
                        let resolved = if vi < 0 {
                            mesh.verts.len() as isize + vi
                        } else {
                            vi - 1
                        };
                        if resolved >= 0 && (resolved as usize) < mesh.verts.len() {
                            let uv_opt = if !vt_str.is_empty() {
                                vt_str.parse::<isize>().ok().and_then(|ti| {
                                    let r = if ti < 0 { vts.len() as isize + ti } else { ti - 1 };
                                    if r >= 0 { vts.get(r as usize).copied() } else { None }
                                })
                            } else {
                                None
                            };
                            idxs.push((resolved as usize, uv_opt));
                        }
                    }
                }
                if idxs.len() >= 3 {
                    for k in 1..(idxs.len() - 1) {
                        let a = idxs[0];
                        let b = idxs[k];
                        let c = idxs[k + 1];
                        mesh.tris.push([a.0, b.0, c.0]);
                        match (a.1, b.1, c.1) {
                            (Some(u0), Some(u1), Some(u2)) => tri_uvs.push([u0, u1, u2]),
                            _ => {
                                all_have_uv = false;
                                tri_uvs.push([Vec2::ZERO; 3]);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if mesh.tris.is_empty() {
        return Err("OBJ contained no triangles".into());
    }
    if all_have_uv && tri_uvs.len() == mesh.tris.len() {
        mesh.uvs = tri_uvs;
    }
    Ok(mesh)
}

/// Parse binary OR ASCII `.stl` into a `Mesh`.
pub fn parse_stl(bytes: &[u8], name: impl Into<String>) -> Result<Mesh, String> {
    let name = name.into();
    // Detect binary STL: 80-byte header + u32 tri count + 50 bytes/tri matches length
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if 84 + count * 50 == bytes.len() && count > 0 {
            let mut mesh = Mesh::new(name);
            mesh.verts.reserve(count * 3);
            mesh.tris.reserve(count);
            for i in 0..count {
                let base = 84 + i * 50 + 12; // skip 12-byte facet normal
                let v_base = mesh.verts.len();
                for k in 0..3 {
                    let o = base + k * 12;
                    let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f64;
                    let y = f32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]) as f64;
                    let z = f32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]) as f64;
                    mesh.verts.push(Vec3::new(x, y, z));
                }
                mesh.tris.push([v_base, v_base + 1, v_base + 2]);
            }
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL
    let txt = std::str::from_utf8(bytes).map_err(|_| "invalid STL binary/UTF-8")?;
    let mut mesh = Mesh::new(name);
    let mut tri_verts = Vec::with_capacity(3);
    for line in txt.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if nums.len() >= 3 {
                let idx = mesh.verts.len();
                mesh.verts.push(Vec3::new(nums[0], nums[1], nums[2]));
                tri_verts.push(idx);
                if tri_verts.len() == 3 {
                    mesh.tris.push([tri_verts[0], tri_verts[1], tri_verts[2]]);
                    tri_verts.clear();
                }
            }
        }
    }
    if mesh.tris.is_empty() {
        return Err("STL contained no triangles".into());
    }
    Ok(mesh)
}

/// Pure-Rust zero-dependency binary glTF 2.0 (`.glb`) mesh reader!
/// Traverses scene-graph `nodes` (composing `matrix` / `translation`/`rotation`/`scale`, handling
/// mirrored negative-determinant winding flips), supports TRIANGLES/STRIP/FAN modes, preserves
/// `TEXCOORD_0`, `COLOR_0`, and decodes embedded PNG `baseColorTexture` for albedo re-baking!
/// Converts glTF Y-up `(x, y, z)` to HullYeah Z-up `(x, -z, y)`.
pub fn parse_glb(bytes: &[u8], name: impl Into<String>) -> Result<Mesh, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a valid binary .glb (missing glTF header)".into());
    }
    let mut off = 12usize;
    let mut json_slice: Option<&str> = None;
    let mut bin_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let chunk_len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let chunk_type = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        if off.checked_add(chunk_len).map_or(true, |end| end > bytes.len()) {
            break;
        }
        if chunk_type == 0x4E4F534A {
            json_slice = std::str::from_utf8(&bytes[off..off + chunk_len]).ok();
        } else if chunk_type == 0x004E4942 {
            bin_slice = Some(&bytes[off..off + chunk_len]);
        }
        off += chunk_len;
    }

    let json_str = json_slice.ok_or("GLB missing JSON chunk")?;
    let bin = bin_slice.ok_or("GLB missing BIN chunk")?;
    let root = parse_json(json_str)?;

    let buffer_views = root.get("bufferViews").and_then(|v| v.as_arr()).ok_or("GLB missing bufferViews")?;
    let accessors = root.get("accessors").and_then(|v| v.as_arr()).ok_or("GLB missing accessors")?;
    let meshes = root.get("meshes").and_then(|v| v.as_arr()).ok_or("GLB missing meshes")?;

    let read_accessor_vec3 = |acc_idx: usize| -> Result<Vec<Vec3>, String> {
        let acc = accessors.get(acc_idx).ok_or("accessor out of bounds")?;
        let bv_idx = acc.get("bufferView").and_then(|v| v.as_usize()).ok_or("accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let stride = bv.get("byteStride").and_then(|v| v.as_usize()).unwrap_or(12).max(12);
        let start = bv_off.checked_add(acc_off).ok_or("accessor offset overflow")?;
        if start >= bin.len() {
            return Err("accessor start past end of BIN chunk".into());
        }
        let max_count = (bin.len() - start) / stride;
        let actual = count.min(max_count);
        let mut out = Vec::with_capacity(actual);
        for i in 0..actual {
            let o = start + i * stride;
            if o + 12 > bin.len() { break; }
            let x = f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as f64;
            let y = f32::from_le_bytes([bin[o + 4], bin[o + 5], bin[o + 6], bin[o + 7]]) as f64;
            let z = f32::from_le_bytes([bin[o + 8], bin[o + 9], bin[o + 10], bin[o + 11]]) as f64;
            out.push(Vec3::new(
                if x.is_finite() { x } else { 0.0 },
                if y.is_finite() { y } else { 0.0 },
                if z.is_finite() { z } else { 0.0 },
            ));
        }
        Ok(out)
    };

    let read_accessor_vec2 = |acc_idx: usize| -> Result<Vec<Vec2>, String> {
        let acc = accessors.get(acc_idx).ok_or("uv accessor out of bounds")?;
        let bv_idx = acc.get("bufferView").and_then(|v| v.as_usize()).ok_or("uv accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc.get("componentType").and_then(|v| v.as_usize()).unwrap_or(5126);
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let elem_sz = match comp { 5126 => 8, 5123 => 4, 5121 => 2, _ => return Ok(Vec::new()) };
        let stride = bv.get("byteStride").and_then(|v| v.as_usize()).unwrap_or(elem_sz).max(elem_sz);
        let start = bv_off.checked_add(acc_off).ok_or("uv offset overflow")?;
        if start >= bin.len() { return Ok(Vec::new()); }
        let actual = count.min((bin.len() - start) / stride);
        let mut out = Vec::with_capacity(actual);
        for i in 0..actual {
            let o = start + i * stride;
            if o + elem_sz > bin.len() { break; }
            let (u, v) = match comp {
                5126 => (
                    f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as f64,
                    f32::from_le_bytes([bin[o + 4], bin[o + 5], bin[o + 6], bin[o + 7]]) as f64,
                ),
                5123 => (
                    u16::from_le_bytes([bin[o], bin[o + 1]]) as f64 / 65535.0,
                    u16::from_le_bytes([bin[o + 2], bin[o + 3]]) as f64 / 65535.0,
                ),
                5121 => (bin[o] as f64 / 255.0, bin[o + 1] as f64 / 255.0),
                _ => (0.0, 0.0),
            };
            // Convert glTF top-down v to internal OBJ bottom-up v
            out.push(Vec2::new(
                if u.is_finite() { u } else { 0.0 },
                if v.is_finite() { 1.0 - v } else { 0.0 },
            ));
        }
        Ok(out)
    };

    let read_accessor_colors = |acc_idx: usize| -> Result<Vec<[f32; 4]>, String> {
        let acc = accessors.get(acc_idx).ok_or("color accessor out of bounds")?;
        let bv_idx = acc.get("bufferView").and_then(|v| v.as_usize()).ok_or("color accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc.get("componentType").and_then(|v| v.as_usize()).unwrap_or(5126);
        let ty = acc.get("type").and_then(|v| v.as_str()).unwrap_or("VEC3");
        let comps = if ty == "VEC4" { 4usize } else { 3usize };
        let bpc = match comp { 5126 => 4usize, 5123 => 2, 5121 => 1, _ => return Ok(Vec::new()) };
        let elem_sz = comps * bpc;
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let stride = bv.get("byteStride").and_then(|v| v.as_usize()).unwrap_or(elem_sz).max(elem_sz);
        let start = bv_off.checked_add(acc_off).ok_or("color offset overflow")?;
        if start >= bin.len() { return Ok(Vec::new()); }
        let actual = count.min((bin.len() - start) / stride);
        let mut out = Vec::with_capacity(actual);
        for i in 0..actual {
            let o = start + i * stride;
            if o + elem_sz > bin.len() { break; }
            let mut c = [1.0f32; 4];
            for k in 0..comps {
                let ko = o + k * bpc;
                c[k] = match comp {
                    5126 => f32::from_le_bytes([bin[ko], bin[ko + 1], bin[ko + 2], bin[ko + 3]]),
                    5123 => u16::from_le_bytes([bin[ko], bin[ko + 1]]) as f32 / 65535.0,
                    5121 => bin[ko] as f32 / 255.0,
                    _ => 1.0,
                };
            }
            out.push(c);
        }
        Ok(out)
    };

    let read_accessor_indices = |acc_idx: usize| -> Result<Vec<usize>, String> {
        let acc = accessors.get(acc_idx).ok_or("index accessor out of bounds")?;
        let bv_idx = acc.get("bufferView").and_then(|v| v.as_usize()).ok_or("index accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc.get("componentType").and_then(|v| v.as_usize()).unwrap_or(5123);
        let acc_off = acc.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let start = bv_off.checked_add(acc_off).ok_or("index offset overflow")?;
        if start >= bin.len() {
            return Err("index accessor past end of BIN chunk".into());
        }
        let elem = match comp { 5121 => 1, 5123 => 2, 5125 => 4, other => return Err(format!("unsupported glTF index componentType {other}")) };
        let actual = count.min((bin.len() - start) / elem);
        let mut out = Vec::with_capacity(actual);
        match comp {
            5121 => {
                for i in 0..actual {
                    out.push(bin[start + i] as usize);
                }
            }
            5123 => {
                for i in 0..actual {
                    let o = start + i * 2;
                    out.push(u16::from_le_bytes([bin[o], bin[o + 1]]) as usize);
                }
            }
            5125 => {
                for i in 0..actual {
                    let o = start + i * 4;
                    out.push(u32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as usize);
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    };

    // Build list of `(mesh_idx, world_transform)` by traversing the scene graph (or fallback to all meshes)
    let mut mesh_instances: Vec<(usize, Mat4)> = Vec::new();
    if let Some(nodes) = root.get("nodes").and_then(|v| v.as_arr()) {
        let node_local = |node: &JVal| -> Mat4 {
            if let Some(mat_arr) = node.get("matrix").and_then(|v| v.as_arr()) {
                if mat_arr.len() == 16 {
                    let mut m = [0.0; 16];
                    for k in 0..16 {
                        m[k] = mat_arr[k].as_f64().unwrap_or(if k % 5 == 0 { 1.0 } else { 0.0 });
                    }
                    return Mat4 { m };
                }
            }
            let t = node.get("translation").and_then(|v| v.as_arr()).map(|a| {
                [
                    a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
                    a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
                    a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
                ]
            }).unwrap_or([0.0, 0.0, 0.0]);
            let r = node.get("rotation").and_then(|v| v.as_arr()).map(|a| {
                [
                    a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
                    a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
                    a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
                    a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0),
                ]
            }).unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s = node.get("scale").and_then(|v| v.as_arr()).map(|a| {
                [
                    a.first().and_then(|x| x.as_f64()).unwrap_or(1.0),
                    a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0),
                    a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0),
                ]
            }).unwrap_or([1.0, 1.0, 1.0]);
            Mat4::from_trs(t, r, s)
        };

        // Find root nodes from default scene (or nodes that are not children of any other node)
        let mut root_indices: Vec<usize> = Vec::new();
        let scene_idx = root.get("scene").and_then(|v| v.as_usize()).unwrap_or(0);
        if let Some(scenes) = root.get("scenes").and_then(|v| v.as_arr()) {
            if let Some(sc) = scenes.get(scene_idx).or_else(|| scenes.first()) {
                if let Some(snodes) = sc.get("nodes").and_then(|v| v.as_arr()) {
                    for sn in snodes {
                        if let Some(ni) = sn.as_usize() {
                            root_indices.push(ni);
                        }
                    }
                }
            }
        }
        if root_indices.is_empty() {
            let mut is_child = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_arr()) {
                    for c in ch {
                        if let Some(ci) = c.as_usize() {
                            if ci < is_child.len() { is_child[ci] = true; }
                        }
                    }
                }
            }
            for (ni, &ch) in is_child.iter().enumerate() {
                if !ch { root_indices.push(ni); }
            }
        }

        // Iterative DFS traversal with cycle guard
        let mut stack: Vec<(usize, Mat4, usize)> = root_indices
            .into_iter()
            .rev()
            .map(|ni| (ni, Mat4::IDENTITY, 0))
            .collect();
        while let Some((ni, parent_m, depth)) = stack.pop() {
            if depth > 64 { continue; }
            let Some(node) = nodes.get(ni) else { continue };
            let world = parent_m.mul(&node_local(node));
            if let Some(mi) = node.get("mesh").and_then(|v| v.as_usize()) {
                mesh_instances.push((mi, world));
            }
            if let Some(children) = node.get("children").and_then(|v| v.as_arr()) {
                for c in children.iter().rev() {
                    if let Some(ci) = c.as_usize() {
                        stack.push((ci, world, depth + 1));
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for mi in 0..meshes.len() {
            mesh_instances.push((mi, Mat4::IDENTITY));
        }
    }

    let mut mesh = Mesh::new(name);
    let mut all_have_uv = true;
    let mut all_have_color = true;
    let mut first_mat_idx: Option<usize> = None;

    for (mi, world) in mesh_instances {
        let Some(m) = meshes.get(mi) else { continue };
        let Some(prims) = m.get("primitives").and_then(|v| v.as_arr()) else { continue };
        let mirrored = world.det3() < 0.0;

        for prim in prims {
            let mode = prim.get("mode").and_then(|v| v.as_usize()).unwrap_or(4);
            if mode != 4 && mode != 5 && mode != 6 {
                continue; // skip POINTS / LINES
            }
            let Some(attrs) = prim.get("attributes") else { continue };
            let Some(pos_idx) = attrs.get("POSITION").and_then(|v| v.as_usize()) else {
                continue;
            };
            if first_mat_idx.is_none() {
                first_mat_idx = prim.get("material").and_then(|v| v.as_usize());
            }

            let raw_verts = read_accessor_vec3(pos_idx)?;
            let v_count = raw_verts.len();
            if v_count == 0 { continue; }

            let prim_uvs = attrs
                .get("TEXCOORD_0")
                .and_then(|v| v.as_usize())
                .and_then(|i| read_accessor_vec2(i).ok())
                .filter(|u| u.len() == v_count);
            if prim_uvs.is_none() {
                all_have_uv = false;
            }

            let prim_cols = attrs
                .get("COLOR_0")
                .and_then(|v| v.as_usize())
                .and_then(|i| read_accessor_colors(i).ok())
                .filter(|c| c.len() == v_count);
            if prim_cols.is_none() {
                all_have_color = false;
            }

            let base = mesh.verts.len();
            for p_local in &raw_verts {
                let p_w = world.transform_point(*p_local);
                // glTF Y-up -> HullYeah Z-up: (x, -z, y)
                mesh.verts.push(Vec3::new(p_w.x, -p_w.z, p_w.y));
            }
            if let Some(ref cols) = prim_cols {
                mesh.colors.extend_from_slice(cols);
            } else if !mesh.colors.is_empty() {
                mesh.colors.extend(std::iter::repeat([1.0f32; 4]).take(v_count));
            }

            let raw_idxs: Vec<usize> = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_usize()) {
                read_accessor_indices(idx_acc)?
            } else {
                (0..v_count).collect()
            };

            let mut emit_tri = |a: usize, b: usize, c: usize| {
                if a >= v_count || b >= v_count || c >= v_count {
                    return;
                }
                let (i0, i1, i2) = if mirrored { (a, c, b) } else { (a, b, c) };
                mesh.tris.push([base + i0, base + i1, base + i2]);
                if let Some(ref uvs) = prim_uvs {
                    mesh.uvs.push([uvs[i0], uvs[i1], uvs[i2]]);
                } else {
                    mesh.uvs.push([Vec2::ZERO; 3]);
                }
            };

            match mode {
                4 => {
                    for chunk in raw_idxs.chunks_exact(3) {
                        emit_tri(chunk[0], chunk[1], chunk[2]);
                    }
                }
                5 => {
                    // TRIANGLE_STRIP
                    for k in 0..raw_idxs.len().saturating_sub(2) {
                        if k % 2 == 0 {
                            emit_tri(raw_idxs[k], raw_idxs[k + 1], raw_idxs[k + 2]);
                        } else {
                            emit_tri(raw_idxs[k], raw_idxs[k + 2], raw_idxs[k + 1]);
                        }
                    }
                }
                6 => {
                    // TRIANGLE_FAN
                    if raw_idxs.len() >= 3 {
                        let root_v = raw_idxs[0];
                        for k in 1..(raw_idxs.len() - 1) {
                            emit_tri(root_v, raw_idxs[k], raw_idxs[k + 1]);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !all_have_uv {
        mesh.uvs.clear();
    }
    if !all_have_color || mesh.colors.len() != mesh.verts.len() {
        mesh.colors.clear();
    }

    // Load embedded PNG baseColorTexture from first material if present
    if let Some(mat_idx) = first_mat_idx {
        if let Some(tex_idx) = root
            .get("materials")
            .and_then(|v| v.as_arr())
            .and_then(|ms| ms.get(mat_idx))
            .and_then(|m| m.get("pbrMetallicRoughness"))
            .and_then(|p| p.get("baseColorTexture"))
            .and_then(|t| t.get("index"))
            .and_then(|v| v.as_usize())
        {
            if let Some(img_idx) = root
                .get("textures")
                .and_then(|v| v.as_arr())
                .and_then(|ts| ts.get(tex_idx))
                .and_then(|t| t.get("source"))
                .and_then(|v| v.as_usize())
            {
                if let Some(img) = root
                    .get("images")
                    .and_then(|v| v.as_arr())
                    .and_then(|is| is.get(img_idx))
                {
                    if let Some(bv_idx) = img.get("bufferView").and_then(|v| v.as_usize()) {
                        if let Some(bv) = buffer_views.get(bv_idx) {
                            let b_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
                            let b_len = bv.get("byteLength").and_then(|v| v.as_usize()).unwrap_or(0);
                            if b_off.checked_add(b_len).map_or(false, |end| end <= bin.len()) {
                                if let Ok(tex) = decode_png(&bin[b_off..b_off + b_len]) {
                                    mesh.albedo_tex = Some(Arc::new(tex));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if mesh.tris.is_empty() {
        return Err("GLB contained no mesh triangles".into());
    }
    Ok(mesh)
}

/// Export Wavefront `.obj` (with UVs when packed).
pub fn export_obj(asset: &AssetState) -> String {
    let m = &asset.mesh;
    let mut s = String::with_capacity(m.verts.len() * 32 + m.tris.len() * 32);
    let _ = writeln!(s, "# Exported by hullyeah (pure-Rust headless mesh conditioner)");
    let _ = writeln!(s, "o {}", m.name);
    for v in &m.verts {
        let _ = writeln!(s, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }
    if m.has_uvs() {
        for uv3 in &m.uvs {
            for uv in uv3 {
                let _ = writeln!(s, "vt {:.6} {:.6}", uv.x, uv.y);
            }
        }
        for (ti, &t) in m.tris.iter().enumerate() {
            let u0 = ti * 3 + 1;
            let _ = writeln!(s, "f {}/{} {}/{} {}/{}", t[0] + 1, u0, t[1] + 1, u0 + 1, t[2] + 1, u0 + 2);
        }
    } else {
        for &t in &m.tris {
            let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
        }
    }
    s
}

/// Export binary `.stl` for `mesh`.
pub fn export_stl_binary(mesh: &Mesh) -> Vec<u8> {
    let mut out = Vec::with_capacity(84 + mesh.tris.len() * 50);
    let mut header = [0u8; 80];
    let tag = b"hullyeah pure-Rust binary STL";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(mesh.tris.len() as u32).to_le_bytes());
    for &t in &mesh.tris {
        let n = mesh.tri_normal(t);
        for c in [n.x, n.y, n.z] { out.extend_from_slice(&(c as f32).to_le_bytes()); }
        for &vi in &t {
            let v = mesh.verts[vi];
            for c in [v.x, v.y, v.z] { out.extend_from_slice(&(c as f32).to_le_bytes()); }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

/// Export pure-Rust binary glTF 2.0 `.glb` (Y-up, normals, UVs, PBR, optional `UCX_*` collision hull nodes).
pub fn export_glb(asset: &AssetState, include_hulls: bool) -> Vec<u8> {
    let to_yup = |p: Vec3| -> [f32; 3] { [p.x as f32, p.z as f32, (-p.y) as f32] };

    struct MeshPack {
        name: String,
        positions: Vec<f32>,
        normals: Vec<f32>,
        tangents: Vec<f32>,
        uvs: Vec<f32>,
        indices: Vec<u32>,
        min_p: [f32; 3],
        max_p: [f32; 3],
        mat_idx: usize,
    }

    let pack_indexed = |name: String, verts: &[Vec3], tris: &[[usize; 3]], tri_uvs: Option<&[[Vec2; 3]]>, mat_idx: usize| -> MeshPack {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut tangents = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::with_capacity(tris.len() * 3);
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];

        // Compute smooth area-weighted vertex normals
        let mut v_norms = vec![Vec3::ZERO; verts.len()];
        for &t in tris {
            let n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
            v_norms[t[0]] = v_norms[t[0]] + n;
            v_norms[t[1]] = v_norms[t[1]] + n;
            v_norms[t[2]] = v_norms[t[2]] + n;
        }
        for n in &mut v_norms {
            *n = n.norm();
        }

        if let Some(t_uvs) = tri_uvs {
            // Use the exact same area-weighted seam tangent basis as `bake_pbr_maps_with_mode`!
            let corner_t = compute_seam_tangents(verts, tris, t_uvs, &v_norms);
            let mut key_map: std::collections::HashMap<(usize, i32, i32), u32> = std::collections::HashMap::with_capacity(verts.len() * 2);

            for (ti, &t) in tris.iter().enumerate() {
                let u3 = t_uvs.get(ti).copied().unwrap_or([Vec2::ZERO; 3]);
                for k in 0..3 {
                    let vi = t[k];
                    let uv = u3[k];
                    let (tv, w) = corner_t[ti][k];
                    let key = (vi, (uv.x * 1e4).round() as i32, (uv.y * 1e4).round() as i32);
                    let idx = *key_map.entry(key).or_insert_with(|| {
                        let id = (positions.len() / 3) as u32;
                        let p = to_yup(verts[vi]);
                        let n = to_yup(v_norms[vi]);
                        let ty = to_yup(tv);
                        for ax in 0..3 {
                            min_p[ax] = min_p[ax].min(p[ax]);
                            max_p[ax] = max_p[ax].max(p[ax]);
                        }
                        positions.extend_from_slice(&p);
                        normals.extend_from_slice(&n);
                        tangents.extend_from_slice(&[ty[0], ty[1], ty[2], w as f32]);
                        uvs.push(uv.x as f32);
                        uvs.push((1.0 - uv.y) as f32);
                        id
                    });
                    indices.push(idx);
                }
            }
        } else {
            // Pure indexed shared vertices (watertight & strictly convex in trimesh / PhysX / Godot!)
            for (vi, &v) in verts.iter().enumerate() {
                let p = to_yup(v);
                let n = to_yup(v_norms[vi]);
                for ax in 0..3 {
                    min_p[ax] = min_p[ax].min(p[ax]);
                    max_p[ax] = max_p[ax].max(p[ax]);
                }
                positions.extend_from_slice(&p);
                normals.extend_from_slice(&n);
                uvs.push(0.0);
                uvs.push(0.0);
            }
            for &t in tris {
                indices.push(t[0] as u32);
                indices.push(t[1] as u32);
                indices.push(t[2] as u32);
            }
        }

        if positions.is_empty() {
            min_p = [0.0; 3];
            max_p = [0.0; 3];
        }
        MeshPack { name, positions, normals, tangents, uvs, indices, min_p, max_p, mat_idx }
    };

    let mut packs = Vec::new();
    let uv_opt = if asset.mesh.has_uvs() { Some(asset.mesh.uvs.as_slice()) } else { None };
    packs.push(pack_indexed(asset.mesh.name.clone(), &asset.mesh.verts, &asset.mesh.tris, uv_opt, 0));

    // Export generated QEM LOD chain (`<name>_LOD1`, `<name>_LOD2`, ...)
    for (lod_name, lod_m) in asset.lods.iter() {
        let lod_uv = if lod_m.has_uvs() { Some(lod_m.uvs.as_slice()) } else { None };
        packs.push(pack_indexed(
            format!("{}_{lod_name}", asset.mesh.name),
            &lod_m.verts,
            &lod_m.tris,
            lod_uv,
            0,
        ));
    }

    if include_hulls {
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                packs.push(pack_indexed(h.name.clone(), &h.verts, &h.tris, None, 1));
            }
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();
    let mut meshes_json: Vec<String> = Vec::new();
    let mut nodes_json: Vec<String> = Vec::new();
    let mut scene_nodes: Vec<String> = Vec::new();

    for (mi, pk) in packs.iter().enumerate() {
        let bv_pos = bvs.len();
        let off = bin.len();
        for v in &pk.positions { bin.extend_from_slice(&v.to_le_bytes()); }
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#, bin.len() - off));

        let bv_norm = bvs.len();
        let off = bin.len();
        for v in &pk.normals { bin.extend_from_slice(&v.to_le_bytes()); }
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#, bin.len() - off));

        let bv_uv = bvs.len();
        let off = bin.len();
        for v in &pk.uvs { bin.extend_from_slice(&v.to_le_bytes()); }
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#, bin.len() - off));

        let acc_tan_opt = if !pk.tangents.is_empty() {
            let bv_tan = bvs.len();
            let off = bin.len();
            for v in &pk.tangents { bin.extend_from_slice(&v.to_le_bytes()); }
            bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#, bin.len() - off));
            let acc_tan = accs.len();
            let vcnt = pk.positions.len() / 3;
            accs.push(format!(r#"{{"bufferView":{bv_tan},"componentType":5126,"count":{vcnt},"type":"VEC4"}}"#));
            Some(acc_tan)
        } else {
            None
        };

        let bv_idx = bvs.len();
        let off = bin.len();
        for i in &pk.indices { bin.extend_from_slice(&i.to_le_bytes()); }
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34963}}"#, bin.len() - off));

        let vcnt = pk.positions.len() / 3;
        let icnt = pk.indices.len();
        let acc_pos = accs.len();
        accs.push(format!(
            r#"{{"bufferView":{bv_pos},"componentType":5126,"count":{vcnt},"type":"VEC3","min":[{:.4},{:.4},{:.4}],"max":[{:.4},{:.4},{:.4}]}}"#,
            pk.min_p[0], pk.min_p[1], pk.min_p[2], pk.max_p[0], pk.max_p[1], pk.max_p[2]
        ));
        let acc_norm = accs.len();
        accs.push(format!(r#"{{"bufferView":{bv_norm},"componentType":5126,"count":{vcnt},"type":"VEC3"}}"#));
        let acc_uv = accs.len();
        accs.push(format!(r#"{{"bufferView":{bv_uv},"componentType":5126,"count":{vcnt},"type":"VEC2"}}"#));
        let acc_idx = accs.len();
        accs.push(format!(r#"{{"bufferView":{bv_idx},"componentType":5125,"count":{icnt},"type":"SCALAR"}}"#));

        let attrs = if let Some(acc_tan) = acc_tan_opt {
            format!(r#""POSITION":{acc_pos},"NORMAL":{acc_norm},"TANGENT":{acc_tan},"TEXCOORD_0":{acc_uv}"#)
        } else {
            format!(r#""POSITION":{acc_pos},"NORMAL":{acc_norm},"TEXCOORD_0":{acc_uv}"#)
        };
        let escaped_name = json_escape_str(&pk.name);
        meshes_json.push(format!(
            r#"{{"name":{escaped_name},"primitives":[{{"attributes":{{{attrs}}},"indices":{acc_idx},"material":{}}}]}}"#,
            pk.mat_idx
        ));
        nodes_json.push(format!(r#"{{"mesh":{mi},"name":{escaped_name}}}"#));
        scene_nodes.push(mi.to_string());
    }

    // Optional embedded baked PBR Normal, Ambient Occlusion & Albedo PNG textures
    let mut textures_chunk = String::new();
    let mat0_json = if let (Some(ref br), true) = (&asset.bake_report, asset.mesh.has_uvs()) {
        while bin.len() % 4 != 0 { bin.push(0); }
        let bv_nrm = bvs.len();
        let off_n = bin.len();
        bin.extend_from_slice(&br.normal_png);
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off_n},"byteLength":{}}}"#, br.normal_png.len()));

        while bin.len() % 4 != 0 { bin.push(0); }
        let bv_ao = bvs.len();
        let off_a = bin.len();
        bin.extend_from_slice(&br.ao_png);
        bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off_a},"byteLength":{}}}"#, br.ao_png.len()));

        let mut images = vec![
            format!(r#"{{"bufferView":{bv_nrm},"mimeType":"image/png"}}"#),
            format!(r#"{{"bufferView":{bv_ao},"mimeType":"image/png"}}"#),
        ];
        let mut textures = vec![
            r#"{"sampler":0,"source":0}"#.to_string(),
            r#"{"sampler":0,"source":1}"#.to_string(),
        ];

        let pbr_base = if let Some(ref alb_png) = br.albedo_png {
            while bin.len() % 4 != 0 { bin.push(0); }
            let bv_alb = bvs.len();
            let off_c = bin.len();
            bin.extend_from_slice(alb_png);
            bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off_c},"byteLength":{}}}"#, alb_png.len()));
            images.push(format!(r#"{{"bufferView":{bv_alb},"mimeType":"image/png"}}"#));
            textures.push(r#"{"sampler":0,"source":2}"#.to_string());
            r#""baseColorTexture":{"index":2},"metallicFactor":0.1,"roughnessFactor":0.6"#
        } else {
            r#""baseColorFactor":[0.74,0.78,0.84,1],"metallicFactor":0.1,"roughnessFactor":0.6"#
        };

        textures_chunk = format!(
            r#""samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}}],"images":[{}],"textures":[{}],"#,
            images.join(","),
            textures.join(",")
        );
        format!(
            r#"{{"name":"asset_pbr","pbrMetallicRoughness":{{{pbr_base}}},"normalTexture":{{"index":0}},"occlusionTexture":{{"index":1,"strength":1.0}}}}"#
        )
    } else {
        r#"{"name":"asset_pbr","pbrMetallicRoughness":{"baseColorFactor":[0.74,0.78,0.84,1],"metallicFactor":0.1,"roughnessFactor":0.6}}"#.to_string()
    };

    while bin.len() % 4 != 0 { bin.push(0); }

    let json = format!(
        concat!(
            r#"{{"asset":{{"version":"2.0","generator":"hullyeah"}},"scene":0,"scenes":[{{"nodes":[{}]}}],"#,
            r#""nodes":[{}],"#,
            r#"{}"#,
            r#""materials":["#,
            r#"{},"#,
            r#"{{"name":"collision_hull","alphaMode":"BLEND","pbrMetallicRoughness":{{"baseColorFactor":[0.20,0.82,0.55,0.30],"metallicFactor":0.0,"roughnessFactor":0.9}}}}"#,
            r#"],"#,
            r#""meshes":[{}],"#,
            r#""buffers":[{{"byteLength":{}}}],"#,
            r#""bufferViews":[{}],"#,
            r#""accessors":[{}]}}"#
        ),
        scene_nodes.join(","),
        nodes_json.join(","),
        textures_chunk,
        mat0_json,
        meshes_json.join(","),
        bin.len(),
        bvs.join(","),
        accs.join(","),
    );

    let mut json_bytes = json.into_bytes();
    while json_bytes.len() % 4 != 0 { json_bytes.push(b' '); }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

/// Export pure-Rust OpenUSD `.usda` with visual `UsdGeomMesh` + `primvars:st` UVs
/// and `UsdPhysics.CollisionAPI` (`convexHull`) prims for Unreal Engine 5 & Godot 4.
pub fn export_usda(asset: &AssetState, meters_per_unit: f64) -> String {
    let scale = 1.0 / meters_per_unit.max(1e-4);
    let m = &asset.mesh;
    let mut s = String::with_capacity(m.verts.len() * 48 + m.tris.len() * 32 + 2048);
    let _ = writeln!(
        s,
        "#usda 1.0\n(\n    defaultPrim = \"Asset\"\n    metersPerUnit = {meters_per_unit}\n    upAxis = \"Z\"\n)\n"
    );
    s.push_str("def Xform \"Asset\"\n{\n");
    s.push_str("    def Mesh \"Visual\"\n    {\n");
    let counts = vec!["3"; m.tris.len()].join(", ");
    let _ = writeln!(s, "        int[] faceVertexCounts = [{counts}]");
    let idxs: Vec<String> = m.tris.iter().flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()]).collect();
    let _ = writeln!(s, "        int[] faceVertexIndices = [{}]", idxs.join(", "));
    let pts: Vec<String> = m.verts.iter().map(|v| format!("({:.4}, {:.4}, {:.4})", v.x * scale, v.y * scale, v.z * scale)).collect();
    let _ = writeln!(s, "        point3f[] points = [{}]", pts.join(", "));
    if m.has_uvs() {
        let uvs: Vec<String> = m.uvs.iter().flat_map(|u3| u3.iter()).map(|u| format!("({:.4}, {:.4})", u.x, u.y)).collect();
        let _ = writeln!(s, "        texCoord2f[] primvars:st = [{}] (\n            interpolation = \"faceVarying\"\n        )", uvs.join(", "));
    }
    s.push_str("    }\n");

    if !asset.lods.is_empty() {
        s.push_str("\n    def Xform \"LODs\"\n    {\n");
        for (lod_name, lm) in asset.lods.iter() {
            let _ = writeln!(s, "        def Mesh \"{lod_name}\"\n        {{");
            let lcnt = vec!["3"; lm.tris.len()].join(", ");
            let lidx: Vec<String> = lm.tris.iter().flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()]).collect();
            let lpts: Vec<String> = lm.verts.iter().map(|v| format!("({:.4}, {:.4}, {:.4})", v.x * scale, v.y * scale, v.z * scale)).collect();
            let _ = writeln!(s, "            int[] faceVertexCounts = [{lcnt}]");
            let _ = writeln!(s, "            int[] faceVertexIndices = [{}]", lidx.join(", "));
            let _ = writeln!(s, "            point3f[] points = [{}]", lpts.join(", "));
            s.push_str("        }\n");
        }
        s.push_str("    }\n");
    }

    if let Some(ref hr) = asset.hull_report {
        if !hr.hulls.is_empty() {
            s.push_str("\n    def Xform \"Collision\"\n    {\n");
            for h in &hr.hulls {
                let _ = writeln!(
                    s,
                    "        def Mesh \"{}\" (\n            prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n        )\n        {{",
                    h.name
                );
                s.push_str("            uniform token physics:approximation = \"convexHull\"\n");
                s.push_str("            token purpose = \"guide\"\n");
                let hcnt = vec!["3"; h.tris.len()].join(", ");
                let hidx: Vec<String> = h.tris.iter().flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()]).collect();
                let hpts: Vec<String> = h.verts.iter().map(|v| format!("({:.4}, {:.4}, {:.4})", v.x * scale, v.y * scale, v.z * scale)).collect();
                let _ = writeln!(s, "            int[] faceVertexCounts = [{hcnt}]");
                let _ = writeln!(s, "            int[] faceVertexIndices = [{}]", hidx.join(", "));
                let _ = writeln!(s, "            point3f[] points = [{}]", hpts.join(", "));
                s.push_str("        }\n");
            }
            s.push_str("    }\n");
        }
    }
    s.push_str("}\n");
    s
}

/// Export pure-Rust Godot 4 `.tscn` (`StaticBody3D` + `ConvexPolygonShape3D` collision hulls, Y-up meters).
pub fn export_godot_tscn(asset: &AssetState) -> String {
    let to_yup = |p: Vec3| -> (f64, f64, f64) { (p.x, p.z, -p.y) };
    let mut sub_res = String::new();
    let mut nodes = String::new();
    let mut sub_id = 0usize;

    nodes.push_str("[node name=\"Asset\" type=\"StaticBody3D\"]\n\n");
    if let Some(ref hr) = asset.hull_report {
        for h in &hr.hulls {
            sub_id += 1;
            let coords: Vec<String> = h
                .verts
                .iter()
                .map(|&v| {
                    let (x, y, z) = to_yup(v);
                    format!("{x:.4}, {y:.4}, {z:.4}")
                })
                .collect();
            let _ = writeln!(
                sub_res,
                "[sub_resource type=\"ConvexPolygonShape3D\" id=\"Hull_{sub_id}\"]\npoints = PackedVector3Array({})\n",
                coords.join(", ")
            );
            let _ = writeln!(
                nodes,
                "[node name=\"{}\" type=\"CollisionShape3D\" parent=\".\"]\nshape = SubResource(\"Hull_{sub_id}\")\n",
                h.name
            );
        }
    }
    format!("[gd_scene load_steps={} format=3]\n\n{sub_res}{nodes}", sub_id + 1)
}

/// Export crisp 2×2 4-View Studio PNG (zero GPU, zero deps):
/// Top-Left: Conditioned Visual Mesh Iso | Top-Right: Color-Coded Convex Collision Hulls Iso
/// Bottom-Left: Front Elevation Profile   | Bottom-Right: Packed UV Atlas `[0, 1]^2`
pub fn export_studio_png(asset: &AssetState, width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let t = y as f32 / height.max(1) as f32;
        let bg = [(16.0 + 8.0 * (1.0 - t)) as u8, (20.0 + 10.0 * (1.0 - t)) as u8, (28.0 + 12.0 * (1.0 - t)) as u8];
        for x in 0..width {
            let o = (y * width + x) * 3;
            rgb[o] = bg[0]; rgb[o + 1] = bg[1]; rgb[o + 2] = bg[2];
        }
    }

    let bb = asset.mesh.aabb();
    if !bb.is_valid() {
        return encode_png_rgb(&rgb, width as u32, height as u32);
    }

    let hw = width / 2;
    let hh = height / 2;
    let mut zbuf = vec![f64::INFINITY; width * height];
    let center = bb.center();
    let light_dir = Vec3::new(-0.45, -0.35, 0.82).norm();

    let render_mesh_view = |rgb: &mut [u8],
                            zbuf: &mut [f64],
                            vx0: usize,
                            vy0: usize,
                            vw: usize,
                            vh: usize,
                            forward: Vec3,
                            up_hint: Vec3,
                            draw_hulls: bool| {
        let right = forward.cross(up_hint).norm();
        let up = right.cross(forward).norm();
        let mut min_u = f64::INFINITY; let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY; let mut max_v = f64::NEG_INFINITY;
        for &x in &[bb.min.x, bb.max.x] {
            for &y in &[bb.min.y, bb.max.y] {
                for &z in &[bb.min.z, bb.max.z] {
                    let d = Vec3::new(x, y, z) - center;
                    let u = d.dot(right); let v = d.dot(up);
                    min_u = min_u.min(u); max_u = max_u.max(u);
                    min_v = min_v.min(v); max_v = max_v.max(v);
                }
            }
        }
        let scale = ((vw as f64 * 0.80) / (max_u - min_u).max(1e-4))
            .min((vh as f64 * 0.80) / (max_v - min_v).max(1e-4));
        let mid_u = 0.5 * (min_u + max_u);
        let mid_v = 0.5 * (min_v + max_v);
        let project = |p: Vec3| -> (f64, f64, f64) {
            let d = p - center;
            (
                vx0 as f64 + vw as f64 * 0.5 + (d.dot(right) - mid_u) * scale,
                vy0 as f64 + vh as f64 * 0.5 - (d.dot(up) - mid_v) * scale,
                d.dot(forward),
            )
        };

        const PALETTE: [[f32; 3]; 8] = [
            [0.32, 0.78, 0.56],
            [0.36, 0.64, 0.94],
            [0.92, 0.62, 0.28],
            [0.74, 0.50, 0.90],
            [0.90, 0.42, 0.52],
            [0.32, 0.82, 0.86],
            [0.82, 0.80, 0.34],
            [0.64, 0.74, 0.82],
        ];

        let mut draw_tris = |verts: &[Vec3], tris: &[[usize; 3]], base_col: [f32; 3]| {
            for &t in tris {
                let a = verts[t[0]]; let b = verts[t[1]]; let c = verts[t[2]];
                let n = (b - a).cross(c - a).norm();
                if n.dot(forward) > 0.08 {
                    continue;
                }
                let ndl = n.dot(light_dir).max(0.0);
                let hemi = 0.34 + 0.22 * (n.z * 0.5 + 0.5);
                let shade = (hemi + 0.66 * ndl).min(1.18) as f32;
                let col = [
                    (base_col[0] * shade * 255.0).clamp(0.0, 255.0) as u8,
                    (base_col[1] * shade * 255.0).clamp(0.0, 255.0) as u8,
                    (base_col[2] * shade * 255.0).clamp(0.0, 255.0) as u8,
                ];
                raster_tri(rgb, zbuf, width, vx0, vy0, vx0 + vw, vy0 + vh, project(a), project(b), project(c), col);
            }
        };

        if draw_hulls {
            if let Some(ref hr) = asset.hull_report {
                for (hi, h) in hr.hulls.iter().enumerate() {
                    draw_tris(&h.verts, &h.tris, PALETTE[hi % PALETTE.len()]);
                }
                return;
            }
        }
        draw_tris(&asset.mesh.verts, &asset.mesh.tris, [0.72, 0.78, 0.86]);
    };

    let iso_fwd = Vec3::new(0.62, 0.54, -0.57).norm();
    let up_z = Vec3::new(0.0, 0.0, 1.0);
    // Panel 1 (Top-Left): Conditioned Mesh Iso
    render_mesh_view(&mut rgb, &mut zbuf, 0, 0, hw, hh, iso_fwd, up_z, false);
    // Panel 2 (Top-Right): Color-Coded Convex Collision Hulls Iso
    render_mesh_view(&mut rgb, &mut zbuf, hw, 0, width - hw, hh, iso_fwd, up_z, true);
    // Panel 3 (Bottom-Left): Front Elevation
    render_mesh_view(&mut rgb, &mut zbuf, 0, hh, hw, height - hh, Vec3::new(0.0, 1.0, 0.0), up_z, false);

    // Panel 4 (Bottom-Right): UV Atlas `[0, 1]^2` Visualization (or Side Elevation if no UVs)
    if asset.mesh.has_uvs() {
        let pad = 18usize;
        let uw = (width - hw).saturating_sub(pad * 2).max(16);
        let uh = (height - hh).saturating_sub(pad * 2).max(16);
        let sq = uw.min(uh);
        let ux0 = hw + (width - hw - sq) / 2;
        let uy0 = hh + (height - hh - sq) / 2;
        // UV tile dark grid background
        for py in uy0..(uy0 + sq) {
            for px in ux0..(ux0 + sq) {
                let o = (py * width + px) * 3;
                let border = px == ux0 || px == ux0 + sq - 1 || py == uy0 || py == uy0 + sq - 1;
                if border {
                    rgb[o] = 66; rgb[o + 1] = 84; rgb[o + 2] = 108;
                } else {
                    rgb[o] = 12; rgb[o + 1] = 16; rgb[o + 2] = 24;
                }
            }
        }
        for (ti, uv3) in asset.mesh.uvs.iter().enumerate() {
            let p = |u: Vec2| -> (f64, f64, f64) {
                (ux0 as f64 + u.x * sq as f64, uy0 as f64 + (1.0 - u.y) * sq as f64, 0.0)
            };
            let shade = 140 + ((ti * 37) % 85) as u8;
            let col = [64, shade, 215];
            raster_tri(&mut rgb, &mut zbuf, width, ux0, uy0, ux0 + sq, uy0 + sq, p(uv3[0]), p(uv3[1]), p(uv3[2]), col);
        }
    } else {
        render_mesh_view(&mut rgb, &mut zbuf, hw, hh, width - hw, height - hh, Vec3::new(-1.0, 0.0, 0.0), up_z, false);
    }

    // Crisp panel dividers
    for x in 0..width {
        let o = (hh * width + x) * 3;
        rgb[o] = 48; rgb[o + 1] = 60; rgb[o + 2] = 78;
    }
    for y in 0..height {
        let o = (y * width + hw) * 3;
        rgb[o] = 48; rgb[o + 1] = 60; rgb[o + 2] = 78;
    }

    encode_png_rgb(&rgb, width as u32, height as u32)
}

/// Export a clean dark-studio SVG telemetry + UV Atlas inspection sheet.
pub fn export_svg_sheet(asset: &AssetState) -> String {
    let st = asset.mesh.stats();
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(r##"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620">"##);
    s.push_str(r##"<rect width="1000" height="620" fill="#0d1117"/>"##);
    s.push_str(r##"<rect x="20" y="64" width="520" height="532" rx="8" fill="#131922" stroke="#283445"/>"##);
    s.push_str(r##"<rect x="560" y="64" width="420" height="532" rx="8" fill="#131922" stroke="#283445"/>"##);

    let wt_col = if st.watertight { "#3fb950" } else { "#f85149" };
    let wt_txt = if st.watertight { "WT=OK (MANIFOLD)" } else { "OPEN / NON-MANIFOLD" };
    let _ = write!(
        s,
        r##"<text x="24" y="40" fill="#e6edf3" font-family="monospace" font-size="20" font-weight="bold">HULLYEAH ASSET CONDITIONING SHEET</text>
<rect x="440" y="18" width="188" height="28" rx="6" fill="{wt_col}" opacity="0.2" stroke="{wt_col}"/>
<text x="534" y="37" text-anchor="middle" fill="{wt_col}" font-family="monospace" font-size="13" font-weight="bold">{wt_txt}</text>
<text x="40" y="92" fill="#8b949e" font-family="monospace" font-size="13" font-weight="bold">PACKED UV ATLAS [0, 1]²</text>"##
    );

    // Draw UV triangles inside [48..512] x [112..576] (464x464)
    s.push_str(r##"<rect x="48" y="112" width="464" height="464" fill="#0b0f16" stroke="#30363d"/>"##);
    if asset.mesh.has_uvs() {
        for uv3 in &asset.mesh.uvs {
            let x0 = 48.0 + uv3[0].x * 464.0; let y0 = 576.0 - uv3[0].y * 464.0;
            let x1 = 48.0 + uv3[1].x * 464.0; let y1 = 576.0 - uv3[1].y * 464.0;
            let x2 = 48.0 + uv3[2].x * 464.0; let y2 = 576.0 - uv3[2].y * 464.0;
            let _ = write!(
                s,
                r##"<polygon points="{x0:.1},{y0:.1} {x1:.1},{y1:.1} {x2:.1},{y2:.1}" fill="#388bfd" fill-opacity="0.32" stroke="#58a6ff" stroke-width="0.6"/>"##
            );
        }
    }

    // Telemetry panel
    s.push_str(r##"<text x="580" y="96" fill="#8b949e" font-family="monospace" font-size="13" font-weight="bold">TELEMETRY &amp; COLLISION HULLS</text>"##);
    let sz = st.bbox.size();
    let mut lines = vec![
        format!("Asset: {}", asset.mesh.name),
        format!("Mesh: V={} F={} E={}", st.verts, st.tris, st.edges),
        format!("Topology: WT={} B={} NM={} C={}", if st.watertight { "ok" } else { "no" }, st.boundary_edges, st.non_manifold_edges, st.components),
        format!("Volume: {:.4} m³ | Area: {:.3} m²", st.signed_volume, st.surface_area),
        format!("Size: [{:.2} × {:.2} × {:.2} m] Grounded={}", sz.x, sz.y, sz.z, st.grounded),
    ];
    if let Some(ref uv) = asset.uv_report {
        lines.push(format!("UV Atlas: charts={} coverage={:.1}% overlap={}", uv.charts, uv.coverage * 100.0, uv.overlapping_charts));
    }
    if !asset.lods.is_empty() {
        let lod_s = asset.lods.iter().map(|(n, m)| format!("{n}:{}t", m.tris.len())).collect::<Vec<_>>().join(" ");
        lines.push(format!("LODs: {lod_s}"));
    }
    if let Some(ref hr) = asset.hull_report {
        lines.push(format!("Hulls: {} (max_v={}, concavity={:.1}%)", hr.hulls.len(), hr.max_verts_per_hull, hr.concavity_ratio * 100.0));
        lines.push(format!("Hull Vol: {:.4} m³ vs Mesh {:.4} m³", hr.total_hull_volume, hr.mesh_volume));
        for h in hr.hulls.iter().take(10) {
            lines.push(format!("  • {} V={} F={} vol={:.4}", h.name, h.verts.len(), h.tris.len(), h.volume));
        }
    }

    let mut y = 130;
    for l in lines {
        let _ = write!(s, r##"<text x="580" y="{y}" fill="#c9d1d9" font-family="monospace" font-size="12">{l}</text>"##);
        y += 24;
    }
    s.push_str("</svg>\n");
    s
}

fn raster_tri(
    rgb: &mut [u8],
    zbuf: &mut [f64],
    stride: usize,
    cx0: usize,
    cy0: usize,
    cx1: usize,
    cy1: usize,
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    c: (f64, f64, f64),
    col: [u8; 3],
) {
    let min_x = a.0.min(b.0).min(c.0).floor().max(cx0 as f64) as usize;
    let max_x = a.0.max(b.0).max(c.0).ceil().min(cx1.saturating_sub(1) as f64) as usize;
    let min_y = a.1.min(b.1).min(c.1).floor().max(cy0 as f64) as usize;
    let max_y = a.1.max(b.1).max(c.1).ceil().min(cy1.saturating_sub(1) as f64) as usize;
    if min_x > max_x || min_y > max_y { return; }
    let edge = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| -> f64 {
        (r.0 - p.0) * (q.1 - p.1) - (r.1 - p.1) * (q.0 - p.0)
    };
    let area = edge((a.0, a.1), (b.0, b.1), (c.0, c.1));
    if area.abs() < 1e-6 { return; }
    let inv = 1.0 / area;
    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let w0 = edge((b.0, b.1), (c.0, c.1), p) * inv;
            let w1 = edge((c.0, c.1), (a.0, a.1), p) * inv;
            let w2 = edge((a.0, a.1), (b.0, b.1), p) * inv;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                let idx = py * stride + px;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                    rgb[idx * 3] = col[0];
                    rgb[idx * 3 + 1] = col[1];
                    rgb[idx * 3 + 2] = col[2];
                }
            }
        }
    }
}

pub(crate) fn encode_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png_rgb(rgb, width, height)
}

pub fn export_normal_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .map(|b| b.normal_png.clone())
        .ok_or_else(|| "no baked normal map (run `| bake_maps()` first)".into())
}

pub fn export_ao_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .map(|b| b.ao_png.clone())
        .ok_or_else(|| "no baked AO map (run `| bake_maps()` first)".into())
}

pub fn export_albedo_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .and_then(|b| b.albedo_png.clone())
        .ok_or_else(|| "no baked albedo map (requires source texture or vertex colors + `| bake_maps()`)".into())
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// --- Minimal zero-dependency JSON parser for GLB chunk reading ---
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

impl JVal {
    fn get(&self, k: &str) -> Option<&JVal> {
        match self { JVal::Obj(m) => m.get(k), _ => None }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self { JVal::Arr(v) => Some(v), _ => None }
    }
    fn as_str(&self) -> Option<&str> {
        match self { JVal::Str(s) => Some(s), _ => None }
    }
    fn as_f64(&self) -> Option<f64> {
        match self { JVal::Num(n) if n.is_finite() => Some(*n), _ => None }
    }
    fn as_usize(&self) -> Option<usize> {
        match self { JVal::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize), _ => None }
    }
}

fn parse_json(s: &str) -> Result<JVal, String> {
    let b = s.as_bytes();
    let mut i = 0;
    parse_jval(b, &mut i, 0)
}

fn skip_jws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
}

fn parse_jval(b: &[u8], i: &mut usize, depth: usize) -> Result<JVal, String> {
    if depth > 64 {
        return Err("GLB JSON nesting limit exceeded".into());
    }
    skip_jws(b, i);
    if *i >= b.len() { return Err("unexpected EOF in GLB JSON".into()); }
    match b[*i] {
        b'{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            loop {
                skip_jws(b, i);
                if *i >= b.len() { return Err("unterminated object in GLB JSON".into()); }
                if b[*i] == b'}' { *i += 1; return Ok(JVal::Obj(m)); }
                let k = parse_jstr(b, i)?;
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b':' { *i += 1; } else { return Err("expected ':' in GLB JSON".into()); }
                let v = parse_jval(b, i, depth + 1)?;
                m.insert(k, v);
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        b'[' => {
            *i += 1;
            let mut arr = Vec::new();
            loop {
                skip_jws(b, i);
                if *i >= b.len() { return Err("unterminated array in GLB JSON".into()); }
                if b[*i] == b']' { *i += 1; return Ok(JVal::Arr(arr)); }
                arr.push(parse_jval(b, i, depth + 1)?);
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        b'"' => Ok(JVal::Str(parse_jstr(b, i)?)),
        b't' if b[*i..].starts_with(b"true") => { *i += 4; Ok(JVal::Bool(true)) }
        b'f' if b[*i..].starts_with(b"false") => { *i += 5; Ok(JVal::Bool(false)) }
        b'n' if b[*i..].starts_with(b"null") => { *i += 4; Ok(JVal::Null) }
        _ => {
            let start = *i;
            while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') { *i += 1; }
            if *i == start { return Err("unexpected token in GLB JSON".into()); }
            let n: f64 = std::str::from_utf8(&b[start..*i]).unwrap_or("0").parse().map_err(|_| "bad number in GLB JSON")?;
            Ok(JVal::Num(n))
        }
    }
}

fn parse_jstr(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' { return Err("expected string in GLB JSON".into()); }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' { return Ok(out); }
        if c == b'\\' && *i < b.len() {
            let esc = b[*i]; *i += 1;
            match esc {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'u' if *i + 4 <= b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[*i..*i + 4]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    *i += 4;
                }
                _ => out.push(esc as char),
            }
        } else {
            out.push(c as char);
        }
    }
    Err("unterminated string in GLB JSON".into())
}
