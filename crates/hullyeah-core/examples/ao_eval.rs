//! End-to-end 256x256 `bake_maps` AO accuracy & latency benchmark against 64-spp BVH Raytrace ground truth.
//!
//! Usage: `ao_eval <resolution> <mesh1> [mesh2 ...]` -> JSON summary on stdout.

use std::env;
use std::fs;
use std::time::Instant;

use hullyeah_core::bake::{bake_pbr_maps_with_mode, AoMode};
use hullyeah_core::io::{parse_glb, parse_obj, parse_stl};
use hullyeah_core::png::decode_png;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components, repair_non_manifold, weld,
};
use hullyeah_core::uv::unwrap_and_pack_uvs;

fn eval_one(path: &str, res: u32) -> Option<(f64, f64, f64, f64, f64, f64, f64, f64)> {
    let bytes = fs::read(path).ok()?;
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let mut high = match ext.as_str() {
        "glb" => parse_glb(&bytes, "m").ok()?,
        "stl" => parse_stl(&bytes, "m").ok()?,
        "obj" => parse_obj(std::str::from_utf8(&bytes).ok()?, "m").ok()?,
        _ => return None,
    };
    weld(&mut high, 1e-4);
    repair_non_manifold(&mut high);
    prune_components(&mut high, Some(1), 0.0);
    fix_normals(&mut high);
    fill_holes(&mut high, 96);
    fix_normals(&mut high);
    normalize(&mut high, Some(1.5), true, true);
    if high.tris.len() < 24 {
        return None;
    }

    let mut low = high.clone();
    if low.tris.len() > 350 {
        let target = (low.tris.len() / 2).clamp(180, 500);
        decimate_qem(&mut low, target);
    }
    unwrap_and_pack_uvs(&mut low, 45.0, 0.01);

    let t0 = Instant::now();
    let br_fast = bake_pbr_maps_with_mode(&low, &high, res, 16, AoMode::FastSdf).ok()?;
    let fast_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let br_gt = bake_pbr_maps_with_mode(&low, &high, res, 64, AoMode::Raytrace).ok()?;
    let gt_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let img_fast = decode_png(&br_fast.ao_png).ok()?;
    let img_gt = decode_png(&br_gt.ao_png).ok()?;
    let img_norm = decode_png(&br_gt.normal_png).ok()?;

    let n_pix = (img_gt.width * img_gt.height) as usize;
    let mut mae_sum = 0.0;
    let mut mse_sum = 0.0;
    let mut crease_mae_sum = 0.0;
    let mut crease_cnt = 0usize;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_yy = 0.0;
    let mut sum_xy = 0.0;
    let mut cnt = 0usize;

    for i in 0..n_pix {
        // Skip empty unbaked background pixels (flat neutral normal 128,128,255 AND white 255 AO in both)
        let nr = img_norm.rgba[i * 4];
        let ng = img_norm.rgba[i * 4 + 1];
        let nb = img_norm.rgba[i * 4 + 2];
        let f_v = img_fast.rgba[i * 4] as f64 / 255.0;
        let g_v = img_gt.rgba[i * 4] as f64 / 255.0;
        if nr == 128 && ng == 128 && nb == 255 && f_v > 0.995 && g_v > 0.995 {
            continue;
        }
        let diff = f_v - g_v;
        mae_sum += diff.abs();
        mse_sum += diff * diff;
        if g_v < 0.60 {
            crease_mae_sum += diff.abs();
            crease_cnt += 1;
        }
        sum_x += f_v;
        sum_y += g_v;
        sum_xx += f_v * f_v;
        sum_yy += g_v * g_v;
        sum_xy += f_v * g_v;
        cnt += 1;
    }
    if cnt < 100 {
        return None;
    }
    let nf = cnt as f64;
    let mae = mae_sum / nf;
    let rmse = (mse_sum / nf).sqrt();
    let psnr = if rmse > 1e-7 { -20.0 * rmse.log10() } else { 60.0 };
    let cov = sum_xy - (sum_x * sum_y) / nf;
    let vx = (sum_xx - (sum_x * sum_x) / nf).max(1e-12);
    let vy = (sum_yy - (sum_y * sum_y) / nf).max(1e-12);
    let r = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
    let crease_mae = if crease_cnt > 0 { crease_mae_sum / crease_cnt as f64 } else { mae };
    let bias = (sum_x - sum_y) / nf;
    Some((mae, rmse, psnr, r, crease_mae, bias, fast_ms, gt_ms))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: ao_eval <resolution> <mesh1> [mesh2 ...]");
        std::process::exit(2);
    }
    let res: u32 = args[0].parse().expect("resolution");
    let mut vals = Vec::new();
    for path in &args[1..] {
        if let Some(v) = eval_one(path, res) {
            vals.push(v);
        }
    }
    let n = vals.len().max(1) as f64;
    let m0 = vals.iter().map(|v| v.0).sum::<f64>() / n;
    let m1 = vals.iter().map(|v| v.1).sum::<f64>() / n;
    let m2 = vals.iter().map(|v| v.2).sum::<f64>() / n;
    let m3 = vals.iter().map(|v| v.3).sum::<f64>() / n;
    let m4 = vals.iter().map(|v| v.4).sum::<f64>() / n;
    let m5 = vals.iter().map(|v| v.5).sum::<f64>() / n;
    let m6 = vals.iter().map(|v| v.6).sum::<f64>() / n;
    let m7 = vals.iter().map(|v| v.7).sum::<f64>() / n;
    println!(
        "{{\"evaluated\":{},\"resolution\":{},\"mae\":{:.4},\"rmse\":{:.4},\"psnr_db\":{:.2},\"pearson_r\":{:.4},\"crease_mae\":{:.4},\"bias\":{:.4},\"fast_sdf_ms\":{:.2},\"raytrace_64_ms\":{:.2},\"speedup_vs_rt64\":{:.2}}}",
        vals.len(),
        res,
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        m7 / m6.max(0.01),
    );
}
