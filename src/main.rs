use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

use tokenizers::{DecodeOptions, EncodeOptions};

use crate::gguf::parse_gguf;

pub mod gguf;
pub mod tokenizer;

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

fn main() {
    let resolved = resolve_from_hf_cache("unsloth/Qwen3.5-2B-GGUF").unwrap();
    let gguf = parse_gguf(&resolved).unwrap();
    let tokenizer = tokenizer::build_tokenizer(&gguf).unwrap();

    let encodings = tokenizer
        .encode(
            "<|im_start|>user\nHello!<|im_end|>\n",
            &EncodeOptions::default(),
        )
        .wait()
        .unwrap();
    println!("IDs: {:?}", encodings[0].ids());

    let mut decode_opts = DecodeOptions::default();
    decode_opts.skip_special_tokens = false;

    let text = tokenizer.decode(encodings[0].ids(), &decode_opts).unwrap();
    println!("Decoded: {:?}", text);
    // Prints: "<|im_start|>user\nHello!\n<|im_end|>\n"
}
