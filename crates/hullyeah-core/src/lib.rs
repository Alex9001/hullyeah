pub mod math;
pub mod mesh;
pub mod bvh;
pub mod qem_policy;
pub mod repair;
pub mod remesh;
pub mod uv_policy;
pub mod uv;
pub mod ao_policy;
pub mod bake;
pub mod hull_policy;
pub mod hull;
pub mod png;
pub mod io;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use crate::bake::bake_pbr_maps;
    use crate::hull::decompose_convex_hulls;
    use crate::io::{
        export_albedo_png, export_glb, export_godot_tscn, export_obj, export_stl_binary,
        export_studio_png, export_svg_sheet, export_usda, parse_glb, parse_obj, parse_stl,
    };
    use crate::math::Vec3;
    use crate::mesh::{generate_scan_fixture, AssetState, Mesh, Texture2D};
    use crate::png::{decode_png, encode_png_rgb};
    use crate::remesh::remesh_isotropic;
    use crate::repair::{
        decimate_qem, fill_holes, fix_normals, normalize, prune_components, reorient_up,
        repair_non_manifold, rotate_euler, weld,
    };
    use crate::uv::unwrap_and_pack_uvs;

    #[test]
    fn messy_genai_statue_repairs_to_watertight_and_decimates_cleanly() {
        // Generate messy raw scan: 1200+ tris, 4 holes, 5 floating debris shards, 20% flipped tris, 100x cm scale!
        let mut m = generate_scan_fixture("statue", 6, 0.008, 4, 5, 0.20, 100.0).unwrap();
        let raw = m.stats();
        assert!(!raw.watertight, "raw scan must start non-watertight");
        assert!(raw.components > 1, "raw scan must have floaters");

        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        let filled = fill_holes(&mut m, 64);
        assert!(filled >= 4, "expected >=4 holes filled, got {filled}");
        normalize(&mut m, Some(1.8), true, true);

        let repaired = m.stats();
        assert!(repaired.watertight, "repaired statue must be watertight: B={} NM={} WC={}", repaired.boundary_edges, repaired.non_manifold_edges, repaired.winding_conflicts);
        assert_eq!(repaired.components, 1);
        assert!(repaired.grounded);
        assert!((repaired.bbox.size().z - 1.8).abs() < 1e-3);

        // Garland-Heckbert QEM decimate down to 250 tris while keeping watertightness!
        decimate_qem(&mut m, 250);
        let dec = m.stats();
        assert!(dec.tris <= 260, "decimated tris should hit budget, got {}", dec.tris);
        assert!(dec.watertight, "QEM decimation must preserve watertightness: B={} NM={} WC={}", dec.boundary_edges, dec.non_manifold_edges, dec.winding_conflicts);

        // UV unwrap & pack
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(uv.charts >= 1);
        assert!(uv.coverage > 0.20, "UV coverage too low: {}", uv.coverage);
        assert_eq!(uv.overlapping_charts, 0);

        // Convex hull decomposition
        let hr = decompose_convex_hulls(&m, 6, 0.08, 32);
        assert!(!hr.hulls.is_empty() && hr.hulls.len() <= 6);
        assert!(hr.max_verts_per_hull <= 32);

        let mut lod1 = m.clone();
        decimate_qem(&mut lod1, 120);
        let asset = AssetState {
            mesh: m,
            high_mesh: None,
            lods: Arc::new(vec![("LOD1".into(), lod1)]),
            hull_report: Some(Arc::new(hr)),
            uv_report: Some(uv),
            bake_report: None,
        };
        let glb = export_glb(&asset, true);
        assert_eq!(&glb[0..4], b"glTF");
        assert!(String::from_utf8_lossy(&glb).contains("_LOD1"), "GLB must export LOD1 node");
        let reparsed = parse_glb(&glb, "roundtrip").unwrap();
        assert!(reparsed.tris.len() >= asset.mesh.tris.len());

        let obj = export_obj(&asset);
        let obj_m = parse_obj(&obj, "obj_rt").unwrap();
        assert_eq!(obj_m.tris.len(), asset.mesh.tris.len());
        assert!(obj_m.has_uvs(), "OBJ parser must preserve vt UVs");

        let stl = export_stl_binary(&asset.mesh);
        let stl_m = parse_stl(&stl, "stl_rt").unwrap();
        assert_eq!(stl_m.tris.len(), asset.mesh.tris.len());

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("PhysicsMeshCollisionAPI"));
        assert!(usda.contains("def Mesh \"LOD1\""), "USDA must export LOD1");
        let tscn = export_godot_tscn(&asset);
        assert!(tscn.contains("ConvexPolygonShape3D"));
        let png = export_studio_png(&asset, 320, 240);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.len() < 80_000, "compressed studio PNG should be compact, got {}B", png.len());
        let svg = export_svg_sheet(&asset);
        assert!(svg.starts_with("<svg"));
    }

    #[test]
    fn concave_arch_convex_decomposition_dramatically_reduces_concavity() {
        let mut m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, None, true, true);

        let single = decompose_convex_hulls(&m, 1, 0.01, 32);
        let multi = decompose_convex_hulls(&m, 6, 0.05, 32);

        assert!(single.concavity_ratio > 0.35, "single hull on U-arch must have large concavity: {}", single.concavity_ratio);
        assert!(multi.hulls.len() >= 3, "U-arch should split into >=3 hulls, got {}", multi.hulls.len());
        assert!(
            multi.concavity_ratio < single.concavity_ratio * 0.35,
            "multi-hull decomposition must slash concavity: single={:.3} vs multi={:.3}",
            single.concavity_ratio, multi.concavity_ratio
        );
    }

    #[test]
    fn remesh_and_high_to_low_bake_embeds_pbr_textures_in_glb() {
        let mut m = generate_scan_fixture("statue", 6, 0.008, 2, 2, 0.15, 10.0).unwrap();
        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        fill_holes(&mut m, 64);
        normalize(&mut m, Some(1.8), true, true);
        let high = m.clone();

        // Isotropic remesh preserves watertightness
        remesh_isotropic(&mut m, 500, 2);
        let rm = m.stats();
        assert!(rm.watertight, "remesh must remain watertight: B={} NM={} WC={}", rm.boundary_edges, rm.non_manifold_edges, rm.winding_conflicts);

        // Decimate + ARAP + OBB MaxRects UV pack
        decimate_qem(&mut m, 300);
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(uv.coverage >= 0.45, "OBB+MaxRects UV coverage expected >= 45%, got {:.1}%", uv.coverage * 100.0);
        assert_eq!(uv.overlapping_charts, 0);

        // Bake tangent-space normal + Fast-SDF-AO from high -> low
        let br = bake_pbr_maps(&m, &high, 128, 8).unwrap();
        assert!(br.baked_texels > 4000, "expected substantial baked texels, got {}", br.baked_texels);
        assert!(br.mean_ao > 0.15 && br.mean_ao <= 1.0, "unexpected mean_ao={}", br.mean_ao);
        assert_eq!(&br.normal_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&br.ao_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let asset = AssetState {
            mesh: m,
            high_mesh: Some(Arc::new(high)),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(Arc::new(br)),
        };
        let glb = export_glb(&asset, false);
        assert_eq!(&glb[0..4], b"glTF");
        let glb_str = String::from_utf8_lossy(&glb);
        assert!(glb_str.contains("\"normalTexture\""), "GLB must embed normalTexture");
        assert!(glb_str.contains("\"occlusionTexture\""), "GLB must embed occlusionTexture");
        assert!(glb_str.contains("\"TANGENT\""), "GLB must emit VEC4 TANGENT attribute");
    }

    #[test]
    fn weld_bridges_spatial_hash_cell_boundaries() {
        // Two triangles whose shared seam vertices straddle x = 1.0 (cell boundary at eps = 1e-2)
        let mut m = Mesh::new("seam");
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.9995, 0.0, 0.0),
            Vec3::new(0.9995, 1.0, 0.0),
            Vec3::new(1.0005, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0005, 1.0, 0.0),
        ];
        m.tris = vec![[0, 1, 2], [3, 4, 5]];
        weld(&mut m, 1e-2);
        assert_eq!(m.verts.len(), 4, "vertices 0.001 apart across cell boundary must weld");
    }

    #[test]
    fn repair_non_manifold_strips_fins_and_duplicates() {
        let mut m = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-5);
        assert!(m.stats().watertight);
        // Inject a duplicate reversed face and a dangling non-manifold fin on an existing edge
        let t0 = m.tris[0];
        m.tris.push([t0[0], t0[2], t0[1]]);
        let fin_v = m.verts.len();
        m.verts.push(Vec3::new(5.0, 5.0, 5.0));
        m.tris.push([t0[0], t0[1], fin_v]);
        assert!(m.stats().non_manifold_edges > 0);

        let fixed = repair_non_manifold(&mut m);
        assert!(fixed >= 2);
        fix_normals(&mut m);
        let st = m.stats();
        assert_eq!(st.non_manifold_edges, 0);
        assert!(st.watertight, "repaired mesh must be watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
    }

    #[test]
    fn rotated_arch_pca_decomposition_beats_axis_only_bounds() {
        let mut m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        // Rotate arch 45° around Z and 25° around X so doorway is completely off-axis!
        rotate_euler(&mut m, 25.0, 0.0, 45.0);
        normalize(&mut m, Some(2.0), true, true);

        let single = decompose_convex_hulls(&m, 1, 0.01, 32);
        let multi = decompose_convex_hulls(&m, 6, 0.06, 32);
        assert!(multi.hulls.len() >= 3);
        assert!(
            multi.concavity_ratio < single.concavity_ratio * 0.45,
            "PCA splits on rotated arch must slash concavity: single={:.3} vs multi={:.3}",
            single.concavity_ratio, multi.concavity_ratio
        );
    }

    #[test]
    fn png_deflate_roundtrip_and_compression() {
        let w = 128u32;
        let h = 128u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 3) as usize;
                rgb[o] = ((x * 2) & 255) as u8;
                rgb[o + 1] = ((y * 2) & 255) as u8;
                rgb[o + 2] = if (x / 16 + y / 16) % 2 == 0 { 220 } else { 40 };
            }
        }
        let encoded = encode_png_rgb(&rgb, w, h);
        let raw_sz = (w * h * 3) as usize;
        assert!(encoded.len() < raw_sz / 3, "expected strong DEFLATE compression: {} vs raw {}", encoded.len(), raw_sz);
        let decoded = decode_png(&encoded).expect("decode_png must succeed");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        for i in 0..(w * h) as usize {
            assert_eq!(decoded.rgba[i * 4], rgb[i * 3]);
            assert_eq!(decoded.rgba[i * 4 + 1], rgb[i * 3 + 1]);
            assert_eq!(decoded.rgba[i * 4 + 2], rgb[i * 3 + 2]);
            assert_eq!(decoded.rgba[i * 4 + 3], 255);
        }
    }

    #[test]
    fn glb_albedo_transfer_rebake_and_node_transform_roundtrip() {
        // Create textured high-poly statue with embedded checkerboard albedo texture
        let mut high = generate_scan_fixture("statue", 5, 0.005, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut high, 1e-4);
        fix_normals(&mut high);
        normalize(&mut high, Some(1.8), true, true);
        unwrap_and_pack_uvs(&mut high, 45.0, 0.01);

        let tw = 32u32;
        let th = 32u32;
        let mut tex_rgba = vec![0u8; (tw * th * 4) as usize];
        for y in 0..th {
            for x in 0..tw {
                let o = ((y * tw + x) * 4) as usize;
                let red = (x / 4 + y / 4) % 2 == 0;
                tex_rgba[o] = if red { 220 } else { 30 };
                tex_rgba[o + 1] = 80;
                tex_rgba[o + 2] = if red { 40 } else { 210 };
                tex_rgba[o + 3] = 255;
            }
        }
        high.albedo_tex = Some(Arc::new(Texture2D { width: tw, height: th, rgba: tex_rgba }));

        // Decimate, repack UVs, and bake Normal + AO + Albedo transfer
        let mut low = high.clone();
        decimate_qem(&mut low, 180);
        let uv = unwrap_and_pack_uvs(&mut low, 45.0, 0.01);
        let br = bake_pbr_maps(&low, &high, 64, 8).unwrap();
        assert!(br.albedo_png.is_some(), "bake_pbr_maps must transfer albedo texture");

        let asset = AssetState {
            mesh: low,
            high_mesh: Some(Arc::new(high)),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(Arc::new(br)),
        };
        let alb_png = export_albedo_png(&asset).unwrap();
        assert_eq!(&alb_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let glb = export_glb(&asset, false);
        assert!(String::from_utf8_lossy(&glb).contains("\"baseColorTexture\""), "GLB must embed baked baseColorTexture");

        // Reloading exported GLB must preserve UVs and decode the embedded baseColorTexture PNG!
        let reloaded = parse_glb(&glb, "reloaded").unwrap();
        assert!(reloaded.has_uvs(), "reloaded GLB must keep TEXCOORD_0");
        assert!(reloaded.albedo_tex.is_some(), "reloaded GLB must decode embedded baseColorTexture PNG");
        let rt = reloaded.albedo_tex.as_ref().unwrap();
        assert_eq!((rt.width, rt.height), (64, 64));

        // Verify reorient_up works cleanly
        let mut y_up = reloaded.clone();
        let before_z = y_up.aabb().size().z;
        reorient_up(&mut y_up, "y").unwrap();
        assert!((y_up.aabb().size().y - before_z).abs() < 1e-3);
    }

    #[test]
    fn glb_scene_node_transforms_are_applied() {
        // Build a minimal GLB with a translated & 2x-scaled child node
        let mut bin: Vec<u8> = Vec::new();
        // Single triangle in Y-up: (0,0,0), (1,0,0), (0,1,0)
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"translation":[0,5,0],"children":[1]},{"mesh":0,"scale":[2,2,2]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}]}"#;
        let mut jb = json.as_bytes().to_vec();
        while jb.len() % 4 != 0 { jb.push(b' '); }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let m = parse_glb(&glb, "xform").unwrap();
        let bb = m.aabb();
        // glTF Y in [5, 7] maps to HullYeah Z in [5, 7], X in [0, 2]
        assert!((bb.min.z - 5.0).abs() < 1e-4, "expected min.z=5.0, got {}", bb.min.z);
        assert!((bb.max.z - 7.0).abs() < 1e-4, "expected max.z=7.0, got {}", bb.max.z);
        assert!((bb.max.x - 2.0).abs() < 1e-4, "expected max.x=2.0, got {}", bb.max.x);
    }

    #[test]
    fn concave_hole_ear_clipping_closes_without_adding_center_spike() {
        let mut m = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-5);
        fix_normals(&mut m);
        // Punch an L-shaped multi-triangle concave hole on the top (+Z) face (z > 0.99)
        let mut drop_set = std::collections::HashSet::new();
        for (ti, &t) in m.tris.iter().enumerate() {
            let c = (m.verts[t[0]] + m.verts[t[1]] + m.verts[t[2]]) / 3.0;
            if c.z > 0.99 && ((c.x > -0.25 && c.x < 0.25 && c.y > -0.25 && c.y < 0.0) || (c.x > -0.25 && c.x < 0.0 && c.y >= 0.0 && c.y < 0.25)) {
                drop_set.insert(ti);
            }
        }
        assert!(drop_set.len() >= 4, "expected concave L-shaped hole of >=4 tris");
        m.tris = m.tris.into_iter().enumerate().filter(|(i, _)| !drop_set.contains(i)).map(|(_, t)| t).collect();
        let verts_before = m.verts.len();
        assert!(!m.stats().watertight);

        let filled = fill_holes(&mut m, 64);
        assert_eq!(filled, 1);
        let st = m.stats();
        assert!(st.watertight, "ear-clipped concave hole must be watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
        assert_eq!(m.verts.len(), verts_before, "ear-clipping should close concave hole without adding a centroid vertex");
    }

    #[test]
    fn malformed_inputs_never_panic() {
        for bad in [&[][..], b"glTF", b"glTF\x02\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xffJSON{}", b"not a file"] {
            assert!(parse_glb(bad, "bad").is_err());
            assert!(parse_stl(bad, "bad").is_err());
            assert!(decode_png(bad).is_err());
        }
        assert!(parse_obj("v nan inf 0\nf 999 1000 1001\n", "bad").is_err());
        // Valid-looking PNG header with corrupt zlib payload
        let mut corrupt_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        corrupt_png.extend_from_slice(&[0, 0, 0, 13]);
        corrupt_png.extend_from_slice(b"IHDR");
        corrupt_png.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 4, 8, 2, 0, 0, 0, 0, 0, 0, 0]);
        corrupt_png.extend_from_slice(&[0, 0, 0, 4]);
        corrupt_png.extend_from_slice(b"IDAT");
        corrupt_png.extend_from_slice(&[0x78, 0x01, 0xFF, 0xFF, 0, 0, 0, 0]);
        assert!(decode_png(&corrupt_png).is_err());
    }
}
