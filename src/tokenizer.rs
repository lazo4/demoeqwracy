use std::collections::{BTreeMap, HashMap};
use std::io;
use tokenizers::{
    SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, BpeConfig},
    pipeline::{Model, Normalizer, PostProcessor, PreTokenizer},
    pre_tokenizers::{Split, SplitPattern},
    vocab::{AddedToken, AddedVocabulary},
};

use crate::gguf::{GgufFile, GgufMetadataValue};

const QWEN_PRETOKENIZER_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn build_tokenizer(gguf: &GgufFile) -> io::Result<Tokenizer> {
    let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg);

    let GgufMetadataValue::Array(tokens_arr) = gguf
        .metadata
        .get("tokenizer.ggml.tokens")
        .ok_or_else(|| invalid("missing tokenizer.ggml.tokens"))?
    else {
        return Err(invalid("tokens is not an array"));
    };

    let types_arr = match gguf.metadata.get("tokenizer.ggml.token_type") {
        Some(GgufMetadataValue::Array(arr)) => Some(arr),
        _ => None,
    };

    let GgufMetadataValue::Array(merges_arr) = gguf
        .metadata
        .get("tokenizer.ggml.merges")
        .ok_or_else(|| invalid("missing tokenizer.ggml.merges"))?
    else {
        return Err(invalid("merges is not an array"));
    };

    // 1. Separate normal vocab tokens from special/control tokens (3 = CONTROL, 4 = USER_DEFINED)
    let mut vocab = HashMap::with_capacity(tokens_arr.len());
    let mut control_tokens = Vec::new();

    for (id, val) in tokens_arr.iter().enumerate() {
        let GgufMetadataValue::String(tok) = val else {
            return Err(invalid("non-string token"));
        };
        let tok_type = match types_arr.and_then(|arr| arr.get(id)) {
            Some(GgufMetadataValue::Int32(t)) => *t,
            _ => 1,
        };

        if tok_type == 1 {
            vocab.insert(tok.clone(), id as u32);
        } else {
            let is_special = tok_type == 3 || tok_type == 4;
            control_tokens.push(AddedToken::from(tok.clone(), is_special));
        }
    }
    // 2. Parse BPE merge pairs
    let mut merges = Vec::with_capacity(merges_arr.len());
    for val in merges_arr {
        let GgufMetadataValue::String(m) = val else {
            return Err(invalid("non-string merge"));
        };
        if let Some((left, right)) = m.split_once(' ') {
            merges.push((left.to_owned(), right.to_owned()));
        }
    }

    // 3. Build BPE model (byte_level = true handles GPT-2 byte encoding & decoding natively)
    let vocab_size = vocab.len();
    let mut cfg = BpeConfig::default();
    cfg.vocab = vocab.clone();
    cfg.merges = merges;
    cfg.byte_level = true;

    let bpe = BPE::from_config(cfg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    // 4. Replay control tokens against our vocab map in order
    let mut added_vocab = AddedVocabulary::new();
    added_vocab
        .add_tokens::<Normalizer>(
            control_tokens,
            vocab_size,
            |tok| vocab.get(tok).copied(),
            None,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    // 5. Build Qwen Split pre-tokenizer
    let split = Split::new(
        SplitPattern::Regex(QWEN_PRETOKENIZER_REGEX.to_owned().into()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    Ok(Tokenizer::from_parts(
        added_vocab,
        vec![],
        None,
        PreTokenizer::Split(split),
        Model::BPE(bpe),
        PostProcessor::default(),
        None,
        BTreeMap::new(),
        None,
        None,
    ))
}
