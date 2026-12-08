use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cuda_root = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let nvcc = format!("{}/bin/nvcc", cuda_root);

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

    let mut objs = Vec::with_capacity(cu_files.len());
    for f in &cu_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .expect("file stem")
            .to_string_lossy()
            .into_owned();
        let obj = out_dir.join(format!("{}.o", stem));
        let status = Command::new(&nvcc)
            .args([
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
            ])
            .arg(&obj)
            .status()
            .expect("failed to launch nvcc");
        assert!(status.success(), "nvcc failed compiling {}", f);
        objs.push(obj);
    }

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
