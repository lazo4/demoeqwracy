use std::{
    env,
    ffi::c_void,
    fs, io,
    marker::PhantomData,
    path::{Path, PathBuf},
    ptr::NonNull,
};

use memmap2::Mmap;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use tokenizers::{DecodeOptions, EncodeOptions};

use crate::gguf::parse_gguf;

pub mod gguf;
pub mod tokenizer;

const SHADER_SRC: &str = include_str!("kernels/quantize.metal");

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

#[repr(C)]
struct GetRowsArgs {
    ne00t: i32, // hidden_size / 16
    ne10: i32,  // seq_len
    nb01: u64,  // bytes per row in weights: (hidden_size / 256) * 210
    nb02: u64,  // 0
    nb03: u64,  // 0
    nb10: u64,  // 4 (sizeof(int32_t))
    nb11: u64,  // 0
    nb12: u64,  // 0
    nb1: u64,   // bytes per output row: hidden_size * 4
    nb2: u64,   // 0
    nb3: u64,   // 0
}

pub fn hf_hub_cache_dir() -> PathBuf {
    if let Ok(p) = env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(p) = env::var("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    let home = env::var("HOME").expect("HOME not set");
    Path::new(&home).join(".cache/huggingface/hub")
}

pub fn resolve_from_hf_cache(hf_spec: &str) -> io::Result<PathBuf> {
    let (repo_id, quant_filter) = match hf_spec.split_once(':') {
        Some((r, q)) => (r, Some(q.to_ascii_lowercase())),
        None => (hf_spec, None),
    };

    // Resolve the repo id
    let repo_dir = hf_hub_cache_dir().join(format!("models--{}", repo_id.replace('/', "--")));
    if !repo_dir.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("repo not found in HF cache: {}", repo_dir.display()),
        ));
    }

    // Resolve commit hash from refs/main (fallback to first entry in snapshots/)
    let snapshot_dir = match fs::read_to_string(repo_dir.join("refs/main")) {
        Ok(commit) => repo_dir.join("snapshots").join(commit.trim()),
        Err(_) => fs::read_dir(repo_dir.join("snapshots"))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.is_dir())
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no snapshots found"))?,
    };

    // Collect all `.gguf` files in the snapshot
    let mut ggufs = Vec::new();
    collect_ggufs(&snapshot_dir, &mut ggufs)?;

    // Filter by `:quant` if provided (case-insensitive substring match)
    if let Some(q) = quant_filter {
        ggufs.retain(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.to_ascii_lowercase().contains(&q))
                .unwrap_or(false)
        });
    }

    // Prefer shard 00001 if sharded, otherwise shortest filename
    ggufs.sort_by_key(|p| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        (!name.contains("-00001-of-"), name.len())
    });

    let chosen = ggufs
        .into_iter()
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no matching .gguf in snapshot"))?;

    // Resolve symlink -> blobs/<sha256>
    fs::canonicalize(chosen)
}

pub fn collect_ggufs(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_ggufs(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            out.push(path);
        }
    }
    Ok(())
}

/// Make no mistakes.
pub struct MmappedMetalBuffer<'map> {
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    _marker: PhantomData<&'map Mmap>,
}

impl<'map> MmappedMetalBuffer<'map> {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, mmap: &'map Mmap) -> Option<Self> {
        let length = mmap.len().next_multiple_of(1024 * 16);
        let buffer = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(mmap.as_ptr() as *mut c_void)?,
                length,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }?;

        Some(Self {
            buffer,
            _marker: PhantomData,
        })
    }
}

fn main() {
    let resolved = resolve_from_hf_cache("unsloth/Qwen3.5-2B-GGUF").unwrap();
    println!("resolved: {:?}", resolved);
    let gguf = parse_gguf(&resolved).unwrap();
    // let tokenizer = tokenizer::build_tokenizer(&gguf).unwrap();

    println!("{:?}", gguf.tensors);

    let device = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
    let queue = device.newCommandQueue();

    // Map the file to a metal buffer
    let buffer = MmappedMetalBuffer::new(&device, &gguf.mmap).unwrap();

    let source = NSString::from_str(SHADER_SRC);
    let library = device
        .newLibraryWithSource_options_error(&source, None)
        .unwrap();

    let fn_name = NSString::from_str("kernel_get_rows_q6_K");
    let function = library.newFunctionWithName(&fn_name).unwrap();

    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();

    // 1. Find token_embd.weight in the GGUF tensor table
    let embd_tensor = gguf
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("token_embd.weight not found");

    println!(
        "Found token_embd.weight: shape={:?}, type={:?}, offset={}",
        embd_tensor.shape, embd_tensor.ggml_type, embd_tensor.offset
    );

    let hidden_size = embd_tensor.shape[0] as usize;
    let token_ids: Vec<i32> = vec![1]; // test token ID
    let seq_len = token_ids.len();

    let args = GetRowsArgs {
        ne00t: (hidden_size / 16) as i32,
        ne10: seq_len as i32,
        nb01: ((hidden_size / 256) * 210) as u64,
        nb02: 0,
        nb03: 0,
        nb10: std::mem::size_of::<i32>() as u64,
        nb11: 0,
        nb12: 0,
        nb1: (hidden_size * std::mem::size_of::<f32>()) as u64,
        nb2: 0,
        nb3: 0,
    };

    // 2. Allocate input token buffer and output f32 embedding buffer
    let ids_bytes = seq_len * std::mem::size_of::<i32>();
    let ids_buf = unsafe {
        device
            .newBufferWithBytes_length_options(
                NonNull::new(token_ids.as_ptr() as *mut c_void).unwrap(),
                ids_bytes,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap()
    };

    let out_bytes = seq_len * hidden_size * std::mem::size_of::<f32>();
    let out_buf = device
        .newBufferWithLength_options(out_bytes, MTLResourceOptions::StorageModeShared)
        .unwrap();

    // 3. Encode and execute on Metal
    let queue = queue.expect("failed to create command queue");
    let cmd_buf = queue.commandBuffer().unwrap();
    let encoder = cmd_buf.computeCommandEncoder().unwrap();

    encoder.setComputePipelineState(&pipeline);
    unsafe {
        encoder.setBytes_length_atIndex(
            NonNull::new(&args as *const _ as *mut c_void).unwrap(),
            std::mem::size_of::<GetRowsArgs>(),
            0,
        );
        encoder.setBuffer_offset_atIndex(
            Some(&buffer.buffer),
            (gguf.data_offset + embd_tensor.offset) as usize,
            1,
        );
        encoder.setBuffer_offset_atIndex(Some(&ids_buf), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(&out_buf), 0, 3);
    }

    let ne00t = hidden_size / 16;
    let threads_per_tg = MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    let tgs_per_grid = MTLSize {
        width: ne00t.div_ceil(32) * seq_len,
        height: 1,
        depth: 1,
    };

    encoder.dispatchThreadgroups_threadsPerThreadgroup(tgs_per_grid, threads_per_tg);
    encoder.endEncoding();

    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();

    // 4. Read back the f32 embedding vector directly from unified memory
    let out_ptr = out_buf.contents().as_ptr() as *const f32;
    let embeddings = unsafe { std::slice::from_raw_parts(out_ptr, seq_len * hidden_size) };
    println!("First 10 embedding values: {:?}", &embeddings[..10]);
}
