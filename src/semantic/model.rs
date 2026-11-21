//! The sentence encoders semantic search can use, and running them on the CPU with candle.

use crate::models::{self, ModelInfo};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{bert, xlm_roberta};
use std::path::Path;
use tokenizers::{Tokenizer, TruncationParams};

/// How a model turns its per-token outputs into one vector per text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// Average over the text's tokens (E5).
    Mean,
    /// The first token's output (BGE).
    Cls,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Bert,
    XlmRoberta,
}

pub struct EmbedModel {
    pub name: &'static str,
    pub arch: Arch,
    pub pooling: Pooling,
    /// Prepended to search queries and to indexed text; E5 is trained with them.
    pub query_prefix: &'static str,
    pub passage_prefix: &'static str,
    pub dims: usize,
    /// Longer texts are cut to this many tokens. Chunks stay well under it.
    pub max_tokens: usize,
    pub config: ModelInfo,
    pub tokenizer: ModelInfo,
    /// `.safetensors`, or a PyTorch `.bin` where the model ships no safetensors (read by
    /// candle's own pickle reader, which runs no code from the file).
    pub weights: ModelInfo,
}

impl EmbedModel {
    pub fn files(&self) -> [&ModelInfo; 3] {
        [&self.config, &self.tokenizer, &self.weights]
    }

    pub fn size(&self) -> u64 {
        self.files().iter().map(|f| f.size).sum()
    }

    pub fn is_downloaded(&self, models_dir: &Path) -> bool {
        self.files()
            .iter()
            .all(|f| models::path_for(models_dir, f).is_file())
    }
}

pub const DEFAULT_MODEL: &str = "multilingual-e5-small";

pub const EMBED_MODELS: &[EmbedModel] = &[
    EmbedModel {
        name: "multilingual-e5-small",
        arch: Arch::Bert,
        pooling: Pooling::Mean,
        query_prefix: "query: ",
        passage_prefix: "passage: ",
        dims: 384,
        max_tokens: 512,
        config: ModelInfo {
            name: "multilingual-e5-small config",
            file: "multilingual-e5-small/config.json",
            url: "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/config.json",
            sha256: "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
            size: 655,
        },
        tokenizer: ModelInfo {
            name: "multilingual-e5-small tokenizer",
            file: "multilingual-e5-small/tokenizer.json",
            url: "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/tokenizer.json",
            sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            size: 17_082_730,
        },
        weights: ModelInfo {
            name: "multilingual-e5-small",
            file: "multilingual-e5-small/model.safetensors",
            url: "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/model.safetensors",
            sha256: "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
            size: 470_641_600,
        },
    },
    EmbedModel {
        name: "bge-m3",
        arch: Arch::XlmRoberta,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
        dims: 1024,
        max_tokens: 512,
        config: ModelInfo {
            name: "bge-m3 config",
            file: "bge-m3/config.json",
            url: "https://huggingface.co/BAAI/bge-m3/resolve/5617a9f61b028005a4858fdac845db406aefb181/config.json",
            sha256: "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
            size: 687,
        },
        tokenizer: ModelInfo {
            name: "bge-m3 tokenizer",
            file: "bge-m3/tokenizer.json",
            url: "https://huggingface.co/BAAI/bge-m3/resolve/5617a9f61b028005a4858fdac845db406aefb181/tokenizer.json",
            sha256: "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
            size: 17_098_108,
        },
        weights: ModelInfo {
            name: "bge-m3",
            file: "bge-m3/pytorch_model.bin",
            url: "https://huggingface.co/BAAI/bge-m3/resolve/5617a9f61b028005a4858fdac845db406aefb181/pytorch_model.bin",
            sha256: "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
            size: 2_271_145_830,
        },
    },
];

pub fn find(name: &str) -> Option<&'static EmbedModel> {
    EMBED_MODELS.iter().find(|m| m.name == name)
}

/// The names `search.model` accepts, for error messages.
pub fn known_names() -> String {
    EMBED_MODELS
        .iter()
        .map(|m| m.name)
        .chain(["none"])
        .collect::<Vec<_>>()
        .join(", ")
}

enum Encoder {
    Bert(bert::BertModel),
    XlmRoberta(xlm_roberta::XLMRobertaModel),
}

/// A loaded model. Runs on the CPU: it only embeds a few chunks per conversation, and the
/// GPU belongs to Whisper.
pub struct Embedder {
    pub info: &'static EmbedModel,
    encoder: Encoder,
    tokenizer: Tokenizer,
}

/// Texts embedded in one forward pass. Sorted by length first, so little of it is padding.
const BATCH: usize = 16;

impl Embedder {
    pub fn load(models_dir: &Path, info: &'static EmbedModel) -> Result<Embedder> {
        if !info.is_downloaded(models_dir) {
            bail!(
                "the search model {} is not downloaded yet; run `kute model download {}`",
                info.name,
                info.name
            );
        }
        let path = |f: &ModelInfo| models::path_for(models_dir, f);
        Embedder::from_files(
            info,
            &path(&info.config),
            &path(&info.tokenizer),
            &path(&info.weights),
        )
    }

    pub fn from_files(
        info: &'static EmbedModel,
        config: &Path,
        tokenizer: &Path,
        weights: &Path,
    ) -> Result<Embedder> {
        let device = Device::Cpu;
        let config_text = std::fs::read_to_string(config)
            .with_context(|| format!("reading {}", config.display()))?;
        let vb = if weights.extension().is_some_and(|e| e == "safetensors") {
            // SAFETY: the file is ours (checksummed download) and not changed while mapped.
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &device)? }
        } else {
            VarBuilder::from_pth(weights, DType::F32, &device)?
        };
        let encoder = match info.arch {
            Arch::Bert => {
                let cfg: bert::Config = serde_json::from_str(&config_text)
                    .with_context(|| format!("parsing {}", config.display()))?;
                // `BertModel::load` also tries the `<model_type>.` prefix itself.
                Encoder::Bert(bert::BertModel::load(vb, &cfg)?)
            }
            Arch::XlmRoberta => {
                let cfg: xlm_roberta::Config = serde_json::from_str(&config_text)
                    .with_context(|| format!("parsing {}", config.display()))?;
                let vb = if vb.contains_tensor("roberta.embeddings.word_embeddings.weight") {
                    vb.pp("roberta")
                } else {
                    vb
                };
                Encoder::XlmRoberta(xlm_roberta::XLMRobertaModel::new(&cfg, vb)?)
            }
        };
        let mut tokenizer = Tokenizer::from_file(tokenizer)
            .map_err(|e| anyhow::anyhow!("loading {}: {e}", tokenizer.display()))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: info.max_tokens,
                ..TruncationParams::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer.with_padding(None);
        Ok(Embedder {
            info,
            encoder,
            tokenizer,
        })
    }

    pub fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = self.embed(&[format!("{}{text}", self.info.query_prefix)])?;
        Ok(v.pop().expect("one text in, one vector out"))
    }

    pub fn embed_passages(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<String> = texts
            .iter()
            .map(|t| format!("{}{t}", self.info.passage_prefix))
            .collect();
        self.embed(&texts)
    }

    /// One unit-length vector per text, in the order given.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut encodings = Vec::with_capacity(texts.len());
        for t in texts {
            let e = self
                .tokenizer
                .encode(t.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?;
            encodings.push(e.get_ids().to_vec());
        }
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| encodings[i].len());
        let mut out = vec![Vec::new(); texts.len()];
        for batch in order.chunks(BATCH) {
            let ids: Vec<&[u32]> = batch.iter().map(|&i| encodings[i].as_slice()).collect();
            for (&i, v) in batch.iter().zip(self.forward(&ids)?) {
                out[i] = v;
            }
        }
        Ok(out)
    }

    fn forward(&self, batch: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let device = Device::Cpu;
        let len = batch.iter().map(|ids| ids.len()).max().unwrap_or(0).max(1);
        let pad = self.pad_id();
        let mut ids = Vec::with_capacity(batch.len() * len);
        let mut mask = Vec::with_capacity(batch.len() * len);
        for row in batch {
            ids.extend_from_slice(row);
            ids.extend(std::iter::repeat_n(pad, len - row.len()));
            mask.extend(std::iter::repeat_n(1u32, row.len()));
            mask.extend(std::iter::repeat_n(0u32, len - row.len()));
        }
        let ids = Tensor::from_vec(ids, (batch.len(), len), &device)?;
        let mask = Tensor::from_vec(mask, (batch.len(), len), &device)?;
        let types = ids.zeros_like()?;
        let hidden = match &self.encoder {
            Encoder::Bert(m) => m.forward(&ids, &types, Some(&mask))?,
            Encoder::XlmRoberta(m) => m.forward(&ids, &mask, &types, None, None, None)?,
        };
        let pooled = match self.info.pooling {
            Pooling::Cls => hidden.narrow(1, 0, 1)?.squeeze(1)?,
            Pooling::Mean => {
                let mask = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
                let sum = hidden.broadcast_mul(&mask)?.sum(1)?;
                sum.broadcast_div(&mask.sum(1)?)?
            }
        };
        let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
        let unit = pooled.broadcast_div(&norm.clamp(1e-12, f64::MAX)?)?;
        Ok(unit.to_vec2::<f32>()?)
    }

    fn pad_id(&self) -> u32 {
        self.tokenizer
            .get_padding()
            .map(|p| p.pad_id)
            .or_else(|| self.tokenizer.token_to_id("<pad>"))
            .or_else(|| self.tokenizer.token_to_id("[PAD]"))
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    const WORDS: &[&str] = &["[PAD]", "<pad>", "[UNK]", "a", "b", "c", "d", "e", "f"];

    fn info(arch: Arch, pooling: Pooling) -> &'static EmbedModel {
        let model = EMBED_MODELS
            .iter()
            .find(|m| m.arch == arch)
            .expect("a model of this arch");
        Box::leak(Box::new(EmbedModel {
            pooling,
            dims: 8,
            config: ModelInfo { ..model.config },
            tokenizer: ModelInfo { ..model.tokenizer },
            weights: ModelInfo { ..model.weights },
            ..*model
        }))
    }

    /// A tiny random model of `arch`, with a word-level tokenizer, written to `dir`.
    fn tiny(dir: &Path, arch: Arch, pooling: Pooling) -> Embedder {
        let vocab: HashMap<String, u32> = WORDS
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i as u32))
            .collect();
        let wordlevel = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(wordlevel);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        let tokenizer_path = dir.join("tokenizer.json");
        tokenizer.save(&tokenizer_path, false).unwrap();

        let (config, pad) = match arch {
            Arch::Bert => ("", 0),
            Arch::XlmRoberta => (r#""position_embedding_type": "absolute","#, 1),
        };
        let config = format!(
            r#"{{"vocab_size": {}, "hidden_size": 8, "num_hidden_layers": 2,
                "num_attention_heads": 2, "intermediate_size": 16, "hidden_act": "gelu",
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "max_position_embeddings": 40, "type_vocab_size": 1, "initializer_range": 0.02,
                "layer_norm_eps": 1e-5, {config} "pad_token_id": {pad}}}"#,
            WORDS.len()
        );
        let config_path = dir.join("config.json");
        std::fs::write(&config_path, &config).unwrap();

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        match arch {
            Arch::Bert => {
                let cfg: bert::Config = serde_json::from_str(&config).unwrap();
                bert::BertModel::load(vb, &cfg).unwrap();
            }
            Arch::XlmRoberta => {
                let cfg: xlm_roberta::Config = serde_json::from_str(&config).unwrap();
                xlm_roberta::XLMRobertaModel::new(&cfg, vb.pp("roberta")).unwrap();
            }
        }
        let weights = dir.join("model.safetensors");
        varmap.save(&weights).unwrap();
        Embedder::from_files(info(arch, pooling), &config_path, &tokenizer_path, &weights).unwrap()
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn vectors_are_unit_length_and_padding_does_not_change_them() {
        for (arch, pooling) in [
            (Arch::Bert, Pooling::Mean),
            (Arch::Bert, Pooling::Cls),
            (Arch::XlmRoberta, Pooling::Cls),
            (Arch::XlmRoberta, Pooling::Mean),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let e = tiny(dir.path(), arch, pooling);
            let alone = e.embed(&["a b".into()]).unwrap().remove(0);
            // In one batch with a longer text, "a b" is padded; it must come out the same,
            // and the vectors must come back in the order given.
            let batch = e.embed(&["c d e f a b".into(), "a b".into()]).unwrap();
            assert_eq!(alone.len(), 8);
            let norm: f32 = alone.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-4,
                "{arch:?} {pooling:?}: norm {norm}"
            );
            assert!(
                close(&batch[1], &alone),
                "{arch:?} {pooling:?}: padding changed it"
            );
            assert!(!close(&batch[0], &alone), "{arch:?} {pooling:?}");
        }
    }

    #[test]
    fn registry_is_consistent() {
        assert!(find(DEFAULT_MODEL).is_some());
        for m in EMBED_MODELS {
            for f in m.files() {
                assert!(f.file.starts_with(&format!("{}/", m.name)), "{}", f.file);
                assert!(
                    f.url.contains("/resolve/")
                        && f.url.ends_with(f.file.rsplit('/').next().unwrap())
                );
                assert_eq!(f.sha256.len(), 64);
                assert!(f.size > 0);
            }
        }
        assert!(known_names().ends_with("none"));
    }

    #[test]
    fn a_missing_model_says_how_to_get_it() {
        let dir = tempfile::tempdir().unwrap();
        let err = Embedder::load(dir.path(), find(DEFAULT_MODEL).unwrap())
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("kute model download multilingual-e5-small"));
    }
}
