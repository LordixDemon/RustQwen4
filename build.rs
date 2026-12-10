use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_msvc_env(out_dir: &Path) -> HashMap<String, String> {
    let mut env_map = HashMap::new();
    let mut candidates: Vec<PathBuf> = Vec::new();
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.exists() {
        if let Ok(out) = Command::new(vswhere)
            .args(["-all", "-products", "*", "-sort", "-property", "installationPath"])
            .output()
        {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let p = PathBuf::from(line.trim()).join(r"VC\Auxiliary\Build\vcvars64.bat");
                    if p.exists() {
                        candidates.push(p);
                    }
                }
            }
        }
    }
    for fallback in [
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ] {
        let p = PathBuf::from(fallback);
        if p.exists() && !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    let Some(vcvars) = candidates.first() else {
        return env_map;
    };
    let helper = out_dir.join("_detect_vcvars.cmd");
    let script = format!("@echo off\r\ncall \"{}\" >nul 2>&1\r\nset\r\n", vcvars.display());
    if std::fs::write(&helper, script).is_err() {
        return env_map;
    }
    if let Ok(out) = Command::new("cmd").arg("/C").arg(&helper).output() {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    env_map.insert(k.to_string(), v.to_string());
                }
            }
        }
    }
    env_map
}

fn detect_windows_cuda_root() -> String {
    let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(base) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("bin").join("nvcc.exe").exists())
            .collect();
        versions.sort();
        if let Some(latest) = versions.last() {
            return latest.to_string_lossy().into_owned();
        }
    }
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8".to_string()
}

fn find_in_path(env_map: &HashMap<String, String>, exe: &str) -> Option<PathBuf> {
    let path_val = env_map
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("PATH"))
        .map(|(_, v)| v.as_str())?;
    for dir in env::split_paths(path_val) {
        let cand = dir.join(exe);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    let cuda_root = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| {
            if is_windows {
                detect_windows_cuda_root()
            } else {
                "/usr/local/cuda".to_string()
            }
        });

    let nvcc = if is_windows {
        PathBuf::from(&cuda_root).join("bin").join("nvcc.exe")
    } else {
        PathBuf::from(&cuda_root).join("bin").join("nvcc")
    };

    let cu_files = [
        "cuda/gemv_q8_0.cu",
        "cuda/gemv_bf16.cu",
        "cuda/gemv_nvfp4.cu",
        "cuda/gemv_kquant.cu",
        "cuda/moe_kernels.cu",
        "cuda/deltanet_kernels.cu",
        "cuda/attention_kernels.cu",
        "cuda/hc_ple_kernels.cu",
        "cuda/p2p_comm.cu",
        "cuda/vision_kernels.cu",
    ];

    println!("cargo:rerun-if-changed=cuda/api.h");
    println!("cargo:rerun-if-changed=cuda/common.cuh");
    for f in &cu_files {
        println!("cargo:rerun-if-changed={}", f);
    }

    let msvc_env = if is_windows {
        detect_msvc_env(&out_dir)
    } else {
        HashMap::new()
    };

    let mut objs = Vec::with_capacity(cu_files.len());
    for f in &cu_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .expect("file stem")
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(if is_windows {
            format!("{}.obj", stem)
        } else {
            format!("{}.o", stem)
        });
        let mut cmd = Command::new(&nvcc);
        if is_windows {
            if !msvc_env.is_empty() {
                cmd.env_clear().envs(&msvc_env);
            }
            cmd.args([
                "-O3",
                "-std=c++17",
                "--allow-unsupported-compiler",
                &format!("-arch={}", cuda_arch),
                "--use_fast_math",
                "-lineinfo",
                "-Xcompiler",
                "/O2,/MD",
                "-Icuda",
                "-c",
                f,
                "-o",
            ]);
        } else {
            cmd.args([
                "-O3",
                "-std=c++17",
                &format!("-arch={}", cuda_arch),
                "--use_fast_math",
                "-lineinfo",
                "-Xcompiler",
                "-fPIC,-O3,-Wall",
                "-Icuda",
                "-c",
                f,
                "-o",
            ]);
        }
        cmd.arg(&obj);
        let status = cmd.status().expect("failed to launch nvcc");
        assert!(status.success(), "nvcc failed compiling {}", f);
        objs.push(obj);
    }

    if is_windows {
        let lib = out_dir.join("qwen4_cuda.lib");
        let lib_exe = find_in_path(&msvc_env, "lib.exe").unwrap_or_else(|| PathBuf::from("lib.exe"));
        let mut ar = Command::new(lib_exe);
        if !msvc_env.is_empty() {
            ar.env_clear().envs(&msvc_env);
        }
        ar.arg("/NOLOGO").arg(format!("/OUT:{}", lib.display()));
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("failed to run lib.exe");
        assert!(status.success(), "lib.exe failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!(
            "cargo:rustc-link-search=native={}",
            PathBuf::from(&cuda_root).join("lib").join("x64").display()
        );
        println!("cargo:rustc-link-lib=static=qwen4_cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
    } else {
        let lib = out_dir.join("libqwen4_cuda.a");
        let mut ar = Command::new("ar");
        ar.arg("crs").arg(&lib);
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("failed to run ar");
        assert!(status.success(), "ar failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}/lib64", cuda_root);
        println!("cargo:rustc-link-lib=static=qwen4_cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
