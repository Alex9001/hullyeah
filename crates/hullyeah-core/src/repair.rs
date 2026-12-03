use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use crate::math::{SymMat4, Vec3};
use crate::mesh::Mesh;

/// Spatial-hash vertex welding + duplicate & degenerate triangle removal + compaction.
pub fn weld(mesh: &mut Mesh, eps: f64) {
    let eps = eps.max(1e-8);
    let inv = 1.0 / eps;
    let mut cell_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(mesh.verts.len());
    let mut remap = vec![0usize; mesh.verts.len()];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(mesh.verts.len());

    for (i, &v) in mesh.verts.iter().enumerate() {
        let key = (
            (v.x * inv).round() as i64,
            (v.y * inv).round() as i64,
            (v.z * inv).round() as i64,
        );
        if let Some(&idx) = cell_map.get(&key) {
            remap[i] = idx;
        } else {
            let idx = new_verts.len();
            cell_map.insert(key, idx);
            new_verts.push(v);
            remap[i] = idx;
        }
    }

    let mut seen_tris: HashSet<[usize; 3]> = HashSet::with_capacity(mesh.tris.len());
    let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(mesh.tris.len());
    let mut new_uvs = Vec::new();
    let keep_uvs = mesh.has_uvs();

    for (ti, &t) in mesh.tris.iter().enumerate() {
        let a = remap[t[0]];
        let b = remap[t[1]];
        let c = remap[t[2]];
        if a == b || b == c || c == a {
            continue;
        }
        let area = 0.5 * (new_verts[b] - new_verts[a]).cross(new_verts[c] - new_verts[a]).len();
        if area < 1e-10 {
            continue;
        }
        let mut canonical = [a, b, c];
        canonical.sort_unstable();
        if !seen_tris.insert(canonical) {
            continue;
        }
        new_tris.push([a, b, c]);
        if keep_uvs {
            new_uvs.push(mesh.uvs[ti]);
        }
    }

    mesh.verts = new_verts;
    mesh.tris = new_tris;
    mesh.uvs = new_uvs;
    compact_unused_verts(mesh);
}

pub fn compact_unused_verts(mesh: &mut Mesh) {
    let mut remap = vec![usize::MAX; mesh.verts.len()];
    let mut new_verts = Vec::with_capacity(mesh.verts.len());
    for t in &mut mesh.tris {
        for idx in t.iter_mut() {
            if remap[*idx] == usize::MAX {
                remap[*idx] = new_verts.len();
                new_verts.push(mesh.verts[*idx]);
            }
            *idx = remap[*idx];
        }
    }
    mesh.verts = new_verts;
}

/// Partition triangles into edge-connected components and keep only the largest `max_keep`
/// components (or all components with at least `min_ratio * total_tris` triangles).
pub fn prune_components(mesh: &mut Mesh, max_keep: Option<usize>, min_ratio: f64) {
    let n = mesh.tris.len();
    if n == 0 {
        return;
    }
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = if u < v { (u, v) } else { (v, u) };
            edge_tris.entry(k).or_default().push(ti);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for ts in edge_tris.values() {
        if ts.len() >= 2 {
            for &a in ts {
                for &b in ts {
                    if a != b {
                        adj[a].push(b);
                    }
                }
            }
        }
    }

    let mut comp_id = vec![usize::MAX; n];
    let mut comp_sizes: Vec<(usize, usize)> = Vec::new();
    let mut q = VecDeque::new();
    for i in 0..n {
        if comp_id[i] != usize::MAX {
            continue;
        }
        let cid = comp_sizes.len();
        let mut sz = 0usize;
        comp_id[i] = cid;
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            sz += 1;
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    q.push_back(v);
                }
            }
        }
        comp_sizes.push((cid, sz));
    }

    comp_sizes.sort_by(|a, b| b.1.cmp(&a.1));
    let min_tris = ((n as f64) * min_ratio).ceil() as usize;
    let mut keep_cids: HashSet<usize> = HashSet::new();
    for (rank, &(cid, sz)) in comp_sizes.iter().enumerate() {
        if let Some(mk) = max_keep {
            if rank < mk {
                keep_cids.insert(cid);
            }
        } else if sz >= min_tris || rank == 0 {
            keep_cids.insert(cid);
        }
    }

    let keep_uvs = mesh.has_uvs();
    let mut new_tris = Vec::with_capacity(n);
    let mut new_uvs = Vec::new();
    for (ti, t) in mesh.tris.iter().copied().enumerate() {
        if keep_cids.contains(&comp_id[ti]) {
            new_tris.push(t);
            if keep_uvs {
                new_uvs.push(mesh.uvs[ti]);
            }
        }
    }
    mesh.tris = new_tris;
    mesh.uvs = new_uvs;
    compact_unused_verts(mesh);
}

/// Propagate consistent triangle winding via dual-graph BFS per connected component,
/// then orient every closed component outward so signed volume is positive.
pub fn fix_normals(mesh: &mut Mesh) {
    let n = mesh.tris.len();
    if n == 0 {
        return;
    }
    // Map undirected edge -> list of (tri_idx, directed_u, directed_v)
    let mut edge_map: HashMap<(usize, usize), Vec<(usize, usize, usize)>> = HashMap::with_capacity(n * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_map.entry(key).or_default().push((ti, u, v));
        }
    }

    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
    for list in edge_map.values() {
        if list.len() == 2 {
            let (t0, u0, v0) = list[0];
            let (t1, u1, v1) = list[1];
            // Consistent winding across a shared edge means opposite edge directions (u0==v1 && v0==u1).
            let same_dir = u0 == u1 && v0 == v1;
            adj[t0].push((t1, same_dir));
            adj[t1].push((t0, same_dir));
        }
    }

    let mut visited = vec![false; n];
    let mut flipped = vec![false; n];
    let mut q = VecDeque::new();

    for seed in 0..n {
        if visited[seed] {
            continue;
        }
        let mut comp = Vec::new();
        visited[seed] = true;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &(v, conflict) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    flipped[v] = flipped[u] ^ conflict;
                    q.push_back(v);
                }
            }
        }

        // Apply relative flips inside this component
        for &ti in &comp {
            if flipped[ti] {
                mesh.tris[ti].swap(1, 2);
                if mesh.uvs.len() == n {
                    mesh.uvs[ti].swap(1, 2);
                }
            }
        }

        // Compute component signed volume; if negative, flip whole component outward!
        let mut vol6 = 0.0;
        for &ti in &comp {
            let t = mesh.tris[ti];
            let a = mesh.verts[t[0]];
            let b = mesh.verts[t[1]];
            let c = mesh.verts[t[2]];
            vol6 += a.dot(b.cross(c));
        }
        if vol6 < 0.0 {
            for &ti in &comp {
                mesh.tris[ti].swap(1, 2);
                if mesh.uvs.len() == n {
                    mesh.uvs[ti].swap(1, 2);
                }
            }
        }
    }
}

/// Extract closed directed boundary loops and triangulate every hole up to `max_edges`
/// with consistent outward winding so open scans become strictly watertight (`WT=ok B=0`).
pub fn fill_holes(mesh: &mut Mesh, max_edges: usize) -> usize {
    let mut directed: HashMap<(usize, usize), usize> = HashMap::with_capacity(mesh.tris.len() * 3);
    for &t in &mesh.tris {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *directed.entry((u, v)).or_insert(0) += 1;
        }
    }

    // Every boundary half-edge (u -> v) without twin (v -> u) requires a fill edge (v -> u).
    let mut next_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&(u, v), &cnt) in &directed {
        if cnt == 1 && !directed.contains_key(&(v, u)) {
            next_map.entry(v).or_default().push(u);
        }
    }

    let mut used_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut holes_filled = 0usize;

    let starts: Vec<usize> = next_map.keys().copied().collect();
    for start in starts {
        let Some(cands) = next_map.get(&start) else { continue };
        for &first_next in cands {
            if used_edges.contains(&(start, first_next)) {
                continue;
            }
            let mut loop_verts = vec![start];
            let mut cur = first_next;
            used_edges.insert((start, first_next));

            let mut closed = false;
            for _ in 0..max_edges {
                if cur == start {
                    closed = true;
                    break;
                }
                loop_verts.push(cur);
                let Some(nexts) = next_map.get(&cur) else { break };
                let Some(&nxt) = nexts.iter().find(|&&nv| !used_edges.contains(&(cur, nv))) else {
                    break;
                };
                used_edges.insert((cur, nxt));
                cur = nxt;
            }

            if !closed || loop_verts.len() < 3 || loop_verts.len() > max_edges {
                continue;
            }

            if loop_verts.len() == 3 {
                mesh.tris.push([loop_verts[0], loop_verts[1], loop_verts[2]]);
                if !mesh.uvs.is_empty() {
                    mesh.uvs.push([crate::math::Vec2::ZERO; 3]);
                }
            } else {
                // Centroid fan triangulation (always produces strictly manifold cap with 0 chords)
                let mut sum = Vec3::ZERO;
                for &vi in &loop_verts {
                    sum = sum + mesh.verts[vi];
                }
                let center = sum / (loop_verts.len() as f64);
                let c_idx = mesh.verts.len();
                mesh.verts.push(center);
                let m = loop_verts.len();
                for k in 0..m {
                    let v0 = loop_verts[k];
                    let v1 = loop_verts[(k + 1) % m];
                    mesh.tris.push([v0, v1, c_idx]);
                    if !mesh.uvs.is_empty() {
                        mesh.uvs.push([crate::math::Vec2::ZERO; 3]);
                    }
                }
            }
            holes_filled += 1;
        }
    }

    if holes_filled > 0 {
        fix_normals(mesh);
    }
    holes_filled
}

/// Normalize scale (optional `target_height` in meters), center XY at origin, and snap bottom to `z = 0`.
pub fn normalize(mesh: &mut Mesh, target_height: Option<f64>, center_xy: bool, ground_z: bool) {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return;
    }
    let sz = bb.size();
    let scale = match target_height {
        Some(h) if h > 1e-6 && sz.z > 1e-6 => h / sz.z,
        Some(h) if h > 1e-6 => {
            let m = sz.x.max(sz.y).max(1e-6);
            h / m
        }
        _ => 1.0,
    };

    let c = bb.center();
    for v in &mut mesh.verts {
        let mut p = *v;
        if center_xy {
            p.x -= c.x;
            p.y -= c.y;
        }
        if ground_z {
            p.z -= bb.min.z;
        }
        *v = p * scale;
    }
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    pos: Vec3,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for CollapseCandidate {}
impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Garland-Heckbert Quadric Error Metric (QEM) edge-collapse decimation.
/// Reduces `mesh` toward `target_tris` while preserving silhouette, boundary edges,
/// manifoldness, and preventing triangle fold-overs.
pub fn decimate_qem(mesh: &mut Mesh, target_tris: usize) {
    let target_tris = target_tris.max(4);
    if mesh.tris.len() <= target_tris {
        return;
    }

    let nv = mesh.verts.len();
    let nt = mesh.tris.len();

    let mut verts = mesh.verts.clone();
    let mut tris = mesh.tris.clone();
    let mut tri_alive = vec![true; nt];
    let mut vert_alive = vec![true; nv];
    let mut vert_ver = vec![0u32; nv];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut quadrics = vec![SymMat4::zero(); nv];

    // Count undirected edges to detect boundary edges
    let mut edge_cnt: HashMap<(usize, usize), usize> = HashMap::with_capacity(nt * 2);
    for (ti, &t) in tris.iter().enumerate() {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        let n = (b - a).cross(c - a).norm();
        if n.len_sq() > 1e-12 {
            let d = -n.dot(a);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d);
            for &vi in &t {
                quadrics[vi] = quadrics[vi].add(&q);
            }
        }
        for &vi in &t {
            vert_tris[vi].push(ti);
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(k).or_insert(0) += 1;
        }
    }

    // Add strong perpendicular preservation planes along boundary edges
    let mut is_boundary_vert = vec![false; nv];
    for (&(u, v), &cnt) in &edge_cnt {
        if cnt == 1 {
            is_boundary_vert[u] = true;
            is_boundary_vert[v] = true;
            let e = (verts[v] - verts[u]).norm();
            // Pick arbitrary perpendicular plane weighted 25x
            let up = if e.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
            let n = e.cross(up).norm();
            let d = -n.dot(verts[u]);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d).scale(25.0);
            quadrics[u] = quadrics[u].add(&q);
            quadrics[v] = quadrics[v].add(&q);
        }
    }

    let make_candidate = |u: usize,
                          v: usize,
                          verts: &[Vec3],
                          quadrics: &[SymMat4],
                          vert_ver: &[u32],
                          is_b: &[bool]|
     -> CollapseCandidate {
        let q = quadrics[u].add(&quadrics[v]);
        let mid = (verts[u] + verts[v]) * 0.5;
        let (pos, mut cost) = if let Some(opt) = q.solve_optimal() {
            // Clamp wild optimal points that jump far outside edge segment
            let edge_len = (verts[v] - verts[u]).len().max(1e-6);
            if (opt - mid).len() <= edge_len * 1.5 {
                (opt, q.eval(opt).max(0.0))
            } else {
                let c0 = q.eval(verts[u]).max(0.0);
                let c1 = q.eval(verts[v]).max(0.0);
                let cm = q.eval(mid).max(0.0);
                if cm <= c0 && cm <= c1 { (mid, cm) } else if c0 <= c1 { (verts[u], c0) } else { (verts[v], c1) }
            }
        } else {
            let c0 = q.eval(verts[u]).max(0.0);
            let c1 = q.eval(verts[v]).max(0.0);
            let cm = q.eval(mid).max(0.0);
            if cm <= c0 && cm <= c1 { (mid, cm) } else if c0 <= c1 { (verts[u], c0) } else { (verts[v], c1) }
        };
        if is_b[u] != is_b[v] {
            cost += 1e3; // strongly discourage collapsing interior onto boundary
        }
        CollapseCandidate {
            cost,
            u,
            v,
            ver_u: vert_ver[u],
            ver_v: vert_ver[v],
            pos,
        }
    };

    let mut heap = BinaryHeap::with_capacity(edge_cnt.len() * 2);
    for &(u, v) in edge_cnt.keys() {
        heap.push(make_candidate(u, v, &verts, &quadrics, &vert_ver, &is_boundary_vert));
    }

    let mut alive_tris = nt;
    while alive_tris > target_tris {
        let Some(cand) = heap.pop() else { break };
        let u = cand.u;
        let v = cand.v;
        if !vert_alive[u] || !vert_alive[v] || u == v {
            continue;
        }
        if cand.ver_u != vert_ver[u] || cand.ver_v != vert_ver[v] {
            continue;
        }

        // Link condition check: for manifold preservation, vertices shared by u and v's 1-rings
        // must ONLY be the opposite vertices of triangles containing edge (u, v).
        let mut u_nbrs: HashSet<usize> = HashSet::new();
        let mut v_nbrs: HashSet<usize> = HashSet::new();
        let mut shared_tris: Vec<usize> = Vec::new();
        for &ti in &vert_tris[u] {
            if !tri_alive[ti] { continue; }
            let t = tris[ti];
            let has_v = t[0] == v || t[1] == v || t[2] == v;
            if has_v {
                shared_tris.push(ti);
            }
            for &x in &t {
                if x != u { u_nbrs.insert(x); }
            }
        }
        if shared_tris.is_empty() || shared_tris.len() > 2 {
            continue;
        }
        for &ti in &vert_tris[v] {
            if !tri_alive[ti] { continue; }
            for &x in &tris[ti] {
                if x != v { v_nbrs.insert(x); }
            }
        }
        let common_nbrs = u_nbrs.intersection(&v_nbrs).count();
        if common_nbrs != shared_tris.len() {
            continue;
        }

        // Check normal flip / fold-over on all surviving adjacent triangles
        let mut flip = false;
        for &ti in vert_tris[u].iter().chain(vert_tris[v].iter()) {
            if !tri_alive[ti] || shared_tris.contains(&ti) {
                continue;
            }
            let t = tris[ti];
            let old_n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]).norm();
            let p0 = if t[0] == u || t[0] == v { cand.pos } else { verts[t[0]] };
            let p1 = if t[1] == u || t[1] == v { cand.pos } else { verts[t[1]] };
            let p2 = if t[2] == u || t[2] == v { cand.pos } else { verts[t[2]] };
            let new_cross = (p1 - p0).cross(p2 - p0);
            let new_len = new_cross.len();
            if new_len < 1e-10 || (new_cross / new_len).dot(old_n) < 0.2 {
                flip = true;
                break;
            }
        }
        if flip {
            continue;
        }

        // Commit collapse: merge v into u at cand.pos
        verts[u] = cand.pos;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        is_boundary_vert[u] = is_boundary_vert[u] || is_boundary_vert[v];
        vert_alive[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        for &ti in &shared_tris {
            if tri_alive[ti] {
                tri_alive[ti] = false;
                alive_tris -= 1;
            }
        }

        let v_list = std::mem::take(&mut vert_tris[v]);
        for ti in v_list {
            if !tri_alive[ti] {
                continue;
            }
            for idx in tris[ti].iter_mut() {
                if *idx == v {
                    *idx = u;
                }
            }
            if tris[ti][0] == tris[ti][1] || tris[ti][1] == tris[ti][2] || tris[ti][2] == tris[ti][0] {
                tri_alive[ti] = false;
                alive_tris -= 1;
            } else {
                vert_tris[u].push(ti);
            }
        }
        vert_tris[u].retain(|&ti| tri_alive[ti]);

        // Re-push incident edges of u
        let mut pushed: HashSet<usize> = HashSet::new();
        for &ti in &vert_tris[u] {
            for &w in &tris[ti] {
                if w != u && vert_alive[w] && pushed.insert(w) {
                    let (a, b) = if u < w { (u, w) } else { (w, u) };
                    heap.push(make_candidate(a, b, &verts, &quadrics, &vert_ver, &is_boundary_vert));
                }
            }
        }
    }

    let mut out_tris = Vec::with_capacity(alive_tris);
    for (ti, t) in tris.into_iter().enumerate() {
        if tri_alive[ti] {
            out_tris.push(t);
        }
    }
    mesh.verts = verts;
    mesh.tris = out_tris;
    mesh.uvs.clear(); // UVs should be re-packed after decimation
    compact_unused_verts(mesh);
}
