use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use hullyeah_core::io::{
    export_albedo_png, export_ao_png, export_glb, export_godot_tscn, export_normal_png,
    export_obj, export_stl_binary, export_studio_png, export_svg_sheet, export_usda,
};
use hullyeah_lang::{gbnf_grammar, spec_text, Session};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "spec" => {
            if args.iter().any(|a| a == "--gbnf") {
                print!("{}", gbnf_grammar());
            } else {
                print!("{}", spec_text());
            }
        }
        "inspect" => {
            let Some(path) = args.get(1) else {
                eprintln!("usage: hullyeah inspect <mesh.glb|obj|stl>");
                process::exit(2);
            };
            let bytes = fs::read(path).unwrap_or_else(|e| {
                eprintln!("failed to read '{path}': {e}");
                process::exit(1);
            });
            let ext = path.rsplit('.').next().unwrap_or("");
            let name = path.rsplit('/').next().unwrap_or("mesh").split('.').next().unwrap_or("mesh");
            let mut s = Session::new();
            match s.load_bytes(name, ext, &bytes) {
                Ok(txt) => print!("{txt}"),
                Err(e) => {
                    eprintln!("inspect failed: {e}");
                    process::exit(1);
                }
            }
        }
        "eval" => {
            let mut strict = true;
            let mut out_glb: Option<String> = None;
            let mut out_obj: Option<String> = None;
            let mut out_stl: Option<String> = None;
            let mut out_usda: Option<String> = None;
            let mut out_tscn: Option<String> = None;
            let mut out_png: Option<String> = None;
            let mut out_svg: Option<String> = None;
            let mut out_normal: Option<String> = None;
            let mut out_ao: Option<String> = None;
            let mut out_albedo: Option<String> = None;
            let mut ue_cm = false;
            let mut include_hulls = true;
            let mut script_path: Option<String> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--strict" => strict = true,
                    "--no-strict" => strict = false,
                    "--ue" => ue_cm = true,
                    "--no-hulls" => include_hulls = false,
                    "--out" | "--glb" => { i += 1; out_glb = args.get(i).cloned(); }
                    "--obj" => { i += 1; out_obj = args.get(i).cloned(); }
                    "--stl" => { i += 1; out_stl = args.get(i).cloned(); }
                    "--usda" => { i += 1; out_usda = args.get(i).cloned(); }
                    "--tscn" => { i += 1; out_tscn = args.get(i).cloned(); }
                    "--render" | "--png" => { i += 1; out_png = args.get(i).cloned(); }
                    "--draw" | "--svg" => { i += 1; out_svg = args.get(i).cloned(); }
                    "--normal-map" => { i += 1; out_normal = args.get(i).cloned(); }
                    "--ao-map" => { i += 1; out_ao = args.get(i).cloned(); }
                    "--albedo-map" => { i += 1; out_albedo = args.get(i).cloned(); }
                    other if !other.starts_with('-') => script_path = Some(other.to_string()),
                    other => {
                        eprintln!("unknown flag: {other}");
                        process::exit(2);
                    }
                }
                i += 1;
            }

            let script = match script_path {
                Some(p) => fs::read_to_string(&p).unwrap_or_else(|e| {
                    eprintln!("failed to read '{p}': {e}");
                    process::exit(1);
                }),
                None => {
                    let mut buf = String::new();
                    if let Err(e) = io::stdin().read_to_string(&mut buf) {
                        eprintln!("failed to read stdin: {e}");
                        process::exit(1);
                    }
                    buf
                }
            };

            let mut session = Session::new();
            let outcome = session.eval(&script, strict);
            print!("{}", outcome.summary);
            if !outcome.ok && strict {
                process::exit(1);
            }

            if let Some(p) = out_glb {
                fs::write(&p, export_glb(&session.asset, include_hulls)).expect("write glb");
            }
            if let Some(p) = out_obj {
                fs::write(&p, export_obj(&session.asset)).expect("write obj");
            }
            if let Some(p) = out_stl {
                fs::write(&p, export_stl_binary(&session.asset.mesh)).expect("write stl");
            }
            if let Some(p) = out_usda {
                fs::write(&p, export_usda(&session.asset, if ue_cm { 0.01 } else { 1.0 })).expect("write usda");
            }
            if let Some(p) = out_tscn {
                fs::write(&p, export_godot_tscn(&session.asset)).expect("write tscn");
            }
            if let Some(p) = out_svg {
                fs::write(&p, export_svg_sheet(&session.asset)).expect("write svg");
            }
            if let Some(p) = out_png {
                fs::write(&p, export_studio_png(&session.asset, 760, 560)).expect("write png");
            }
            if let Some(p) = out_normal {
                match export_normal_png(&session.asset) {
                    Ok(b) => fs::write(&p, b).expect("write normal map"),
                    Err(e) => { eprintln!("normal map export failed: {e}"); process::exit(1); }
                }
            }
            if let Some(p) = out_ao {
                match export_ao_png(&session.asset) {
                    Ok(b) => fs::write(&p, b).expect("write ao map"),
                    Err(e) => { eprintln!("ao map export failed: {e}"); process::exit(1); }
                }
            }
            if let Some(p) = out_albedo {
                match export_albedo_png(&session.asset) {
                    Ok(b) => fs::write(&p, b).expect("write albedo map"),
                    Err(e) => { eprintln!("albedo map export failed: {e}"); process::exit(1); }
                }
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            print_usage();
            process::exit(2);
        }
    }
}

fn print_usage() {
    println!(
        r#"hullyeah v0.2 — pure-Rust headless 3D scan & GenAI mesh conditioner

USAGE:
  hullyeah spec [--gbnf]
  hullyeah inspect <file.glb|obj|stl>
  hullyeah eval [--strict|--no-strict] [exports...] [script.hull]

EXPORTS:
  --out / --glb <file.glb>     Export glTF 2.0 (Y-up + UVs + embedded baked PBR + UCX_* hulls)
  --obj <file.obj>             Export Wavefront OBJ with UVs
  --stl <file.stl>             Export binary STL
  --usda <file.usda> [--ue]    Export OpenUSD with PhysicsCollisionAPI convex hulls
  --tscn <file.tscn>           Export Godot 4 StaticBody3D + ConvexPolygonShape3D
  --draw / --svg <file.svg>    Export UV atlas & telemetry SVG sheet
  --render / --png <file.png>  Export zero-GPU 4-view studio PNG (Mesh|Hulls|Front|UV)
  --normal-map <file.png>      Export baked glTF tangent-space normal map PNG
  --ao-map <file.png>          Export baked Fast-SDF-AO / raytraced AO map PNG
  --albedo-map <file.png>      Export baked albedo/color transfer PNG"#
    );
}
