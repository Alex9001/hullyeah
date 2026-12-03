pub mod math;
pub mod mesh;
pub mod bvh;
pub mod repair;
pub mod remesh;
pub mod uv;
pub mod bake;
pub mod hull;
pub mod io;

#[cfg(test)]
mod tests {
    use crate::bake::bake_pbr_maps;
    use crate::hull::decompose_convex_hulls;
    use crate::io::{
        export_glb, export_godot_tscn, export_obj, export_stl_binary, export_studio_png,
        export_svg_sheet, export_usda, parse_glb, parse_obj, parse_stl,
    };
    use crate::mesh::{generate_scan_fixture, AssetState};
    use crate::remesh::remesh_isotropic;
    use crate::repair::{decimate_qem, fill_holes, fix_normals, normalize, prune_components, weld};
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

        let asset = AssetState {
            mesh: m,
            high_mesh: None,
            lods: Vec::new(),
            hull_report: Some(hr),
            uv_report: Some(uv),
            bake_report: None,
        };
        let glb = export_glb(&asset, true);
        assert_eq!(&glb[0..4], b"glTF");
        let reparsed = parse_glb(&glb, "roundtrip").unwrap();
        assert!(reparsed.tris.len() >= asset.mesh.tris.len());

        let obj = export_obj(&asset);
        let obj_m = parse_obj(&obj, "obj_rt").unwrap();
        assert_eq!(obj_m.tris.len(), asset.mesh.tris.len());

        let stl = export_stl_binary(&asset.mesh);
        let stl_m = parse_stl(&stl, "stl_rt").unwrap();
        assert_eq!(stl_m.tris.len(), asset.mesh.tris.len());

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("PhysicsMeshCollisionAPI"));
        let tscn = export_godot_tscn(&asset);
        assert!(tscn.contains("ConvexPolygonShape3D"));
        let png = export_studio_png(&asset, 320, 240);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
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

        // Decimate + OBB MaxRects UV pack
        decimate_qem(&mut m, 300);
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(uv.coverage >= 0.45, "OBB+MaxRects UV coverage expected >= 45%, got {:.1}%", uv.coverage * 100.0);
        assert_eq!(uv.overlapping_charts, 0);

        // Bake tangent-space normal + hemisphere AO from high -> low
        let br = bake_pbr_maps(&m, &high, 128, 8).unwrap();
        assert!(br.baked_texels > 4000, "expected substantial baked texels, got {}", br.baked_texels);
        assert!(br.mean_ao > 0.15 && br.mean_ao <= 1.0, "unexpected mean_ao={}", br.mean_ao);
        assert_eq!(&br.normal_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&br.ao_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let asset = AssetState {
            mesh: m,
            high_mesh: Some(high),
            lods: Vec::new(),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(br),
        };
        let glb = export_glb(&asset, false);
        assert_eq!(&glb[0..4], b"glTF");
        let glb_str = String::from_utf8_lossy(&glb);
        assert!(glb_str.contains("\"normalTexture\""), "GLB must embed normalTexture");
        assert!(glb_str.contains("\"occlusionTexture\""), "GLB must embed occlusionTexture");
        assert!(glb_str.contains("\"TANGENT\""), "GLB must emit VEC4 TANGENT attribute");
    }
}
