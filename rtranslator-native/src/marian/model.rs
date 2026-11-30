//! Marian binary model loading and the transformer encoder/decoder used by
//! Mozilla's translation models (bergamot fork of Marian), reproducing the
//! arm64 inference path.

use super::math::{self, vectorized};
use super::yaml::Yaml;
use std::collections::HashMap;

/// Debug aid: with MARIAN_DUMP set, prints checksums of intermediate
/// tensors in the same format as the instrumented C++ reference.
static DUMP_FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();

fn dump_file() -> &'static Option<std::sync::Mutex<std::fs::File>> {
    DUMP_FILE.get_or_init(|| std::env::var("MARIAN_DUMP").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new))
}

pub(crate) fn dump_enabled() -> bool {
    dump_file().is_some()
}

pub(crate) fn dump(label: &str, v: &[f32]) {
    use std::io::Write;
    if let Some(f) = dump_file() {
        let mut h: u64 = 1469598103934665603;
        for x in v {
            h = (h ^ x.to_bits() as u64).wrapping_mul(1099511628211);
        }
        let mut line = format!("{label} n={} h={h:016x}", v.len());
        for x in v.iter().take(6) {
            line += &format!(" {:08x}", x.to_bits());
        }
        let _ = writeln!(f.lock().unwrap(), "{line}");
    }
}

const TYPE_FLOAT32: u64 = 0x404;
const TYPE_INTGEMM8: u64 = 0x4101;
const MASK_FACTOR: f32 = -99999999.0; // max(lowest/2, -99999999.f)

#[derive(Debug)]
pub struct ModelError(pub String);
impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "marian: {}", self.0)
    }
}
impl std::error::Error for ModelError {}

fn err<T>(m: impl Into<String>) -> Result<T, ModelError> {
    Err(ModelError(m.into()))
}

/// One tensor from the binary file, after the loader's conversions.
enum Item {
    Float { #[allow(dead_code)] shape: Vec<usize>, data: Vec<f32> },
    /// int8 weights as stored (ruy column-major: `n` rows of `k`), plus the
    /// quantization multiplier stored after the data.
    Int8 { shape: Vec<usize>, data: Vec<i8>, quant_mult: f32 },
}

fn read_items(buf: &[u8]) -> Result<(HashMap<String, Item>, Option<String>), ModelError> {
    let mut p = 0usize;
    let u64_at = |p: &mut usize| -> Result<u64, ModelError> {
        let s = buf.get(*p..*p + 8).ok_or_else(|| ModelError("truncated model".into()))?;
        *p += 8;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    };
    let version = u64_at(&mut p)?;
    if version != 1 {
        return err(format!("binary file version {version} != 1"));
    }
    let n = u64_at(&mut p)? as usize;
    let mut headers = Vec::with_capacity(n);
    for _ in 0..n {
        let name_len = u64_at(&mut p)? as usize;
        let ty = u64_at(&mut p)?;
        let shape_len = u64_at(&mut p)? as usize;
        let data_len = u64_at(&mut p)? as usize;
        headers.push((name_len, ty, shape_len, data_len));
    }
    let mut names = Vec::with_capacity(n);
    for h in &headers {
        let raw = buf.get(p..p + h.0).ok_or_else(|| ModelError("truncated names".into()))?;
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        names.push(String::from_utf8_lossy(&raw[..end]).into_owned());
        p += h.0;
    }
    let mut shapes = Vec::with_capacity(n);
    for h in &headers {
        let mut s = Vec::with_capacity(h.2);
        for i in 0..h.2 {
            let b = buf.get(p + 4 * i..p + 4 * i + 4).ok_or_else(|| ModelError("truncated shapes".into()))?;
            s.push(i32::from_le_bytes(b.try_into().unwrap()) as usize);
        }
        p += 4 * h.2;
        shapes.push(s);
    }
    let offset = u64_at(&mut p)? as usize;
    p += offset;
    let mut items = HashMap::new();
    let mut config = None;
    for ((h, name), shape) in headers.iter().zip(names).zip(shapes) {
        let data = buf.get(p..p + h.3).ok_or_else(|| ModelError(format!("truncated data for {name}")))?;
        p += h.3;
        if name.starts_with("special:") {
            if name == "special:model.yml" {
                let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                config = Some(String::from_utf8_lossy(&data[..end]).into_owned());
            }
            continue;
        }
        let elements: usize = shape.iter().product();
        let item = match h.1 {
            TYPE_FLOAT32 => {
                let v = data.chunks_exact(4).take(elements).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                Item::Float { shape, data: v }
            }
            TYPE_INTGEMM8 => {
                if data.len() < elements + 4 {
                    return err(format!("intgemm8 item {name} too short"));
                }
                let q: Vec<i8> = data[..elements].iter().map(|&b| b as i8).collect();
                let quant_mult = f32::from_le_bytes(data[elements..elements + 4].try_into().unwrap());
                if name.contains("Wemb") {
                    // unquantizeWemb: int8 * (1 / quantMult)
                    let inv = 1.0f32 / quant_mult;
                    Item::Float { shape, data: q.iter().map(|&v| v as f32 * inv).collect() }
                } else {
                    Item::Int8 { shape, data: q, quant_mult }
                }
            }
            t => return err(format!("unsupported tensor type {t:#x} for {name}")),
        };
        items.insert(name, item);
    }
    Ok((items, config))
}

/// How the activation quantization multiplier is obtained.
#[derive(Clone, Copy)]
enum Alpha {
    /// Precomputed in the model (`*_QuantMultA`, `int8shiftAlphaAll`).
    Fixed(f32),
    /// `127 / max|A|` over the whole input tensor (`int8shiftAll`).
    Dynamic,
}

/// An int8 affine/dot layer (`affineOrDotRUI`).
pub struct Linear {
    w: Vec<i8>,
    k: usize,
    n: usize,
    quant_mult_b: f32,
    alpha: Alpha,
    bias: Option<Vec<f32>>,
}

fn max_absolute(x: &[f32]) -> f32 {
    let mut r = 0.0f32;
    for &v in x {
        let a = v.abs();
        r = if r < a { a } else { r };
    }
    r
}

impl Linear {
    /// `x` is `m x k`; returns `m x n`.
    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), m * self.k);
        let a_mult = match self.alpha {
            Alpha::Fixed(a) => a,
            Alpha::Dynamic => 127.0f32 / max_absolute(x),
        };
        let q = math::quantize_slice(x, a_mult);
        let unquant = 1.0f32 / (a_mult * self.quant_mult_b);
        math::gemm_i8(&q, m, self.k, &self.w, self.n, unquant, self.bias.as_deref())
    }
}

struct AttnParams {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    ln_scale: Vec<f32>,
    ln_bias: Vec<f32>,
}

struct FfnParams {
    layers: Vec<Linear>,
    ln_scale: Vec<f32>,
    ln_bias: Vec<f32>,
}

struct SsruParams {
    w: Linear,
    wf: Linear,
    ln_scale: Vec<f32>,
    ln_bias: Vec<f32>,
}

enum DecoderAutoreg {
    Ssru(SsruParams),
    SelfAttention(AttnParams),
}

struct DecoderLayer {
    autoreg: DecoderAutoreg,
    context: AttnParams,
    ffn: FfnParams,
}

struct EncoderLayer {
    attn: AttnParams,
    ffn: FfnParams,
}

/// The tied (or separate) output projection, quantized at load time.
enum OutputWeights {
    /// Float embedding matrix quantized with `127 / max|W|` (PrepareNode for B).
    Tied { q: Vec<i8>, quant_mult_b: f32 },
    Separate { q: Vec<i8>, quant_mult_b: f32 },
}

pub struct Model {
    pub dim: usize,
    heads: usize,
    src_emb: Vec<f32>,
    trg_emb: Vec<f32>,
    vocab_trg: usize,
    encoder: Vec<EncoderLayer>,
    decoder: Vec<DecoderLayer>,
    output: OutputWeights,
    output_alpha: Alpha,
    output_bias: Option<Vec<f32>>,
    ffn_relu: bool,
    pub skip_cost: bool,
    positions: std::sync::Mutex<Vec<std::sync::Arc<Vec<f32>>>>,
}

struct Loader {
    items: HashMap<String, Item>,
    precomputed_alpha: bool,
}

impl Loader {
    fn float(&mut self, name: &str) -> Result<Vec<f32>, ModelError> {
        match self.items.remove(name) {
            Some(Item::Float { data, .. }) => Ok(data),
            Some(_) => err(format!("{name} is not float32")),
            None => err(format!("missing parameter {name}")),
        }
    }

    fn alpha_value(&self, name: &str) -> Result<f32, ModelError> {
        match self.items.get(&format!("{name}_QuantMultA")) {
            Some(Item::Float { data, .. }) if !data.is_empty() => Ok(data[0]),
            _ => err(format!("We did not find an alpha in the model named: {name}_QuantMultA")),
        }
    }

    fn linear(&mut self, w_name: &str, b_name: Option<&str>) -> Result<Linear, ModelError> {
        let alpha = if self.precomputed_alpha { Alpha::Fixed(self.alpha_value(w_name)?) } else { Alpha::Dynamic };
        let (shape, data, quant_mult) = match self.items.remove(w_name) {
            Some(Item::Int8 { shape, data, quant_mult }) => (shape, data, quant_mult),
            Some(Item::Float { .. }) => return err(format!("{w_name}: float32 weights are not supported (expected an intgemm8 model)")),
            None => return err(format!("missing parameter {w_name}")),
        };
        if shape.len() != 2 {
            return err(format!("{w_name}: expected a matrix"));
        }
        let bias = match b_name {
            Some(b) => Some(self.float(b)?),
            None => None,
        };
        Ok(Linear { w: data, k: shape[0], n: shape[1], quant_mult_b: quant_mult, alpha, bias })
    }

    fn attn(&mut self, prefix: &str) -> Result<AttnParams, ModelError> {
        Ok(AttnParams {
            wq: self.linear(&format!("{prefix}_Wq"), Some(&format!("{prefix}_bq")))?,
            wk: self.linear(&format!("{prefix}_Wk"), Some(&format!("{prefix}_bk")))?,
            wv: self.linear(&format!("{prefix}_Wv"), Some(&format!("{prefix}_bv")))?,
            wo: self.linear(&format!("{prefix}_Wo"), Some(&format!("{prefix}_bo")))?,
            ln_scale: self.float(&format!("{prefix}_Wo_ln_scale"))?,
            ln_bias: self.float(&format!("{prefix}_Wo_ln_bias"))?,
        })
    }

    fn ffn(&mut self, prefix: &str, depth: usize) -> Result<FfnParams, ModelError> {
        let mut layers = Vec::new();
        for i in 1..=depth {
            layers.push(self.linear(&format!("{prefix}_W{i}"), Some(&format!("{prefix}_b{i}")))?);
        }
        Ok(FfnParams {
            layers,
            ln_scale: self.float(&format!("{prefix}_ffn_ln_scale"))?,
            ln_bias: self.float(&format!("{prefix}_ffn_ln_bias"))?,
        })
    }
}

impl Model {
    pub fn load(path: &str, gemm_precision: &str, skip_cost: bool) -> Result<Model, ModelError> {
        let buf = std::fs::read(path).map_err(|e| ModelError(format!("{path}: {e}")))?;
        Self::from_bytes(&buf, gemm_precision, skip_cost)
    }

    pub fn from_bytes(buf: &[u8], gemm_precision: &str, skip_cost: bool) -> Result<Model, ModelError> {
        let (items, config) = read_items(buf)?;
        let cfg = Yaml::parse(&config.ok_or_else(|| ModelError("model has no special:model.yml".into()))?);
        let get = |k: &str| cfg.get(k).unwrap_or("");
        let geti = |k: &str| -> usize { get(k).parse().unwrap_or(0) };
        let getb = |k: &str| get(k) == "true";
        if get("type") != "transformer" {
            return err(format!("unsupported model type '{}'", get("type")));
        }
        let pre = get("transformer-preprocess");
        let post = get("transformer-postprocess");
        let post_emb = get("transformer-postprocess-emb");
        if !pre.is_empty() || post != "dan" || !(post_emb.is_empty() || post_emb == "d") || !get("transformer-postprocess-top").is_empty() {
            return err("only transformer-preprocess '' / postprocess 'dan' models are supported");
        }
        let dim = geti("dim-emb");
        let heads = geti("transformer-heads");
        let enc_depth = geti("enc-depth");
        let dec_depth = geti("dec-depth");
        let ffn_depth = geti("transformer-ffn-depth").max(1);
        let dec_ffn_depth = match geti("transformer-decoder-ffn-depth") {
            0 => ffn_depth,
            d => d,
        };
        let ffn_relu = match get("transformer-ffn-activation") {
            "relu" => true,
            a => return err(format!("unsupported ffn activation '{a}'")),
        };
        let autoreg = match cfg.get("transformer-decoder-autoreg").unwrap_or("self-attention") {
            "rnn" if get("dec-cell") == "ssru" => "rnn",
            "self-attention" => "self-attention",
            a => return err(format!("unsupported decoder autoreg '{a}' / cell '{}'", get("dec-cell"))),
        };
        if getb("layer-normalization") {
            return err("SSRU with layer-normalization is not supported");
        }
        let tied_all = getb("tied-embeddings-all");
        let tied_src = getb("tied-embeddings-src");
        let tied = getb("tied-embeddings") || tied_all;
        let vocab_trg = cfg.list("dim-vocabs").get(1).and_then(|s| s.parse().ok()).unwrap_or(0);

        let precomputed_alpha = gemm_precision.contains("Alpha");
        let mut l = Loader { items, precomputed_alpha };

        let src_emb_name = if tied_all || tied_src { "Wemb" } else { "encoder_Wemb" };
        let trg_emb_name = if tied_all { "Wemb" } else { "decoder_Wemb" };
        let src_emb = match l.items.get(src_emb_name) {
            Some(Item::Float { data, .. }) => data.clone(),
            _ => return err(format!("missing {src_emb_name}")),
        };
        let trg_emb = match l.items.get(trg_emb_name) {
            Some(Item::Float { data, .. }) => data.clone(),
            _ => return err(format!("missing {trg_emb_name}")),
        };

        let mut encoder = Vec::new();
        for i in 1..=enc_depth {
            encoder.push(EncoderLayer {
                attn: l.attn(&format!("encoder_l{i}_self"))?,
                ffn: l.ffn(&format!("encoder_l{i}_ffn"), ffn_depth)?,
            });
        }
        let mut decoder = Vec::new();
        for i in 1..=dec_depth {
            let autoreg = if autoreg == "rnn" {
                let p = format!("decoder_l{i}_rnn");
                DecoderAutoreg::Ssru(SsruParams {
                    w: l.linear(&format!("{p}_W"), None)?,
                    wf: l.linear(&format!("{p}_Wf"), Some(&format!("{p}_bf")))?,
                    ln_scale: l.float(&format!("{p}_ffn_ln_scale"))?,
                    ln_bias: l.float(&format!("{p}_ffn_ln_bias"))?,
                })
            } else {
                DecoderAutoreg::SelfAttention(l.attn(&format!("decoder_l{i}_self"))?)
            };
            decoder.push(DecoderLayer {
                autoreg,
                context: l.attn(&format!("decoder_l{i}_context"))?,
                ffn: l.ffn(&format!("decoder_l{i}_ffn"), dec_ffn_depth)?,
            });
        }

        let omit_bias = getb("output-omit-bias");
        let output_bias = if omit_bias { None } else { Some(l.float("decoder_ff_logit_out_b")?) };
        let (output, output_alpha) = if tied {
            let name = if tied_all || tied_src { "Wemb" } else { "decoder_Wemb" };
            let w = match l.items.get(name) {
                Some(Item::Float { data, .. }) => data,
                _ => return err(format!("missing {name}")),
            };
            let quant_mult_b = 127.0f32 / max_absolute(w);
            let q = math::quantize_slice(w, quant_mult_b);
            let alpha = if precomputed_alpha { Alpha::Fixed(l.alpha_value(name)?) } else { Alpha::Dynamic };
            (OutputWeights::Tied { q, quant_mult_b }, alpha)
        } else {
            let lin = l.linear("decoder_ff_logit_out_W", None)?;
            if lin.k != dim {
                return err("unexpected output matrix shape");
            }
            (OutputWeights::Separate { q: lin.w, quant_mult_b: lin.quant_mult_b }, lin.alpha)
        };
        let vocab_trg = if vocab_trg > 0 { vocab_trg } else { trg_emb.len() / dim.max(1) };

        if dim == 0 || heads == 0 || dim % heads != 0 {
            return err("invalid model dimensions");
        }
        Ok(Model { dim, heads, src_emb, trg_emb, vocab_trg, encoder, decoder, output, output_alpha, output_bias, ffn_relu, skip_cost, positions: std::sync::Mutex::new(Vec::new()) })
    }

    pub fn vocab_trg(&self) -> usize {
        self.vocab_trg
    }

    /// `inits::sinusoidalPositionEmbeddings` for one position.
    fn position(&self, p: usize) -> std::sync::Arc<Vec<f32>> {
        let mut cache = self.positions.lock().unwrap_or_else(|e| e.into_inner());
        while cache.len() <= p {
            let next = cache.len();
            cache.push(std::sync::Arc::new(self.compute_position(next)));
        }
        cache[p].clone()
    }

    fn compute_position(&self, p: usize) -> Vec<f32> {
        let dim = self.dim;
        let num_timescales = dim as f32 / 2.0;
        // std::log(10000.f) is folded at compile time to the correctly
        // rounded float.
        let log_inc = (10000f64.ln() as f32) / (num_timescales - 1.0);
        let mut v = vec![0.0f32; dim];
        let nt = num_timescales as usize;
        for i in 0..nt {
            let x = p as f32 * ((i as f32) * -log_inc).exp();
            v[i] = x.sin();
            v[nt + i] = x.cos();
        }
        v
    }

    fn embed(&self, emb: &[f32], word: Option<u32>, pos: usize) -> Vec<f32> {
        let d = self.dim;
        let scale = (d as f32).sqrt();
        let signal = self.position(pos);
        let mut out = vec![0.0f32; d];
        for j in 0..d {
            let e = match word {
                Some(w) => emb[w as usize * d + j],
                None => 0.0,
            };
            out[j] = scale * e + signal[j];
        }
        out
    }

    fn ln_rows(x: &[f32], rows: usize, d: usize, scale: &[f32], bias: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * d];
        for r in 0..rows {
            math::layer_norm_row(&x[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d], scale, bias, 1e-6);
        }
        out
    }

    /// Multi-head attention: `q_in` is `b x tq x d`, `kv` is `b x tk x d`
    /// (already projected when `kv_proj` is given), `mask` is `b x tk`
    /// additive. Returns the projected output `b x tq x d`.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, p: &AttnParams, q_in: &[f32], b: usize, tq: usize, k: &[f32], v: &[f32], tk: usize, mask: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let h = self.heads;
        let dh = d / h;
        let q = p.wq.apply(q_in, b * tq);
        let scale = 1.0f32 / (dh as f32).sqrt();
        let mut joined = vec![0.0f32; b * tq * d];
        let dumping = dump_enabled();
        let (mut all_z, mut all_w, mut all_o) = (Vec::new(), Vec::new(), Vec::new());
        for bi in 0..b {
            for hi in 0..h {
                let qa = |i: usize, t: usize| q[(bi * tq + i) * d + hi * dh + t];
                let kb = |t: usize, j: usize| k[(bi * tk + j) * d + hi * dh + t];
                let mut z = math::sgemm_fma(tq, tk, dh, qa, kb, scale);
                if dumping { all_z.extend_from_slice(&z); }
                for i in 0..tq {
                    let row = &mut z[i * tk..(i + 1) * tk];
                    for j in 0..tk {
                        row[j] += mask[bi * tk + j];
                    }
                    math::softmax_row(row);
                }
                if dumping { all_w.extend_from_slice(&z); }
                let wa = |i: usize, j: usize| z[i * tk + j];
                let vb = |j: usize, t: usize| v[(bi * tk + j) * d + hi * dh + t];
                let o = math::sgemm_fma(tq, dh, tk, wa, vb, 1.0);
                if dumping { all_o.extend_from_slice(&o); }
                for i in 0..tq {
                    for t in 0..dh {
                        joined[(bi * tq + i) * d + hi * dh + t] = o[i * dh + t];
                    }
                }
            }
        }
        if dumping {
            dump("bdot_qk", &all_z);
            dump("softmax", &all_w);
        }
        if dumping {
            dump("bdot_wv", &all_o);
        }
        dump("attn_joined", &joined);
        let o = p.wo.apply(&joined, b * tq);
        dump("Wo", &o);
        o
    }

    /// `LayerAttention` with postprocess "dan": LN(attn(x) + x).
    #[allow(clippy::too_many_arguments)]
    fn layer_attention(&self, p: &AttnParams, x: &[f32], b: usize, tq: usize, k: &[f32], v: &[f32], tk: usize, mask: &[f32]) -> Vec<f32> {
        let mut o = self.attention(p, x, b, tq, k, v, tk, mask);
        for (a, &r) in o.iter_mut().zip(x) {
            *a += r;
        }
        dump("attn_residual", &o);
        let r = Self::ln_rows(&o, b * tq, self.dim, &p.ln_scale, &p.ln_bias);
        dump("attn_ln", &r);
        r
    }

    fn layer_ffn(&self, p: &FfnParams, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        let last = p.layers.len() - 1;
        for (i, lin) in p.layers.iter().enumerate() {
            h = lin.apply(&h, rows);
            dump("ffn_affine", &h);
            if i < last && self.ffn_relu {
                let vec = vectorized(&[lin.n]);
                for v in h.iter_mut() {
                    *v = if vec { math::relu_vec(*v) } else { math::relu_scalar(*v) };
                }
            }
        }
        for (a, &r) in h.iter_mut().zip(x) {
            *a += r;
        }
        dump("ffn_residual", &h);
        let r = Self::ln_rows(&h, rows, self.dim, &p.ln_scale, &p.ln_bias);
        dump("ffn_ln", &r);
        r
    }

    /// Encodes a padded batch. `tokens[i]` are the source ids of sentence i
    /// (including EOS); positions past its length are padded with id 0.
    pub fn encode(&self, tokens: &[Vec<u32>]) -> Encoded {
        let b = tokens.len();
        let w = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        let d = self.dim;
        let mut x = vec![0.0f32; b * w * d];
        let mut mask = vec![0.0f32; b * w];
        for bi in 0..b {
            for t in 0..w {
                let (word, m) = match tokens[bi].get(t) {
                    Some(&id) => (id, 1.0f32),
                    None => (0, 0.0),
                };
                let e = self.embed(&self.src_emb, Some(word), t);
                x[(bi * w + t) * d..(bi * w + t + 1) * d].copy_from_slice(&e);
                mask[bi * w + t] = (1.0 - m) * MASK_FACTOR;
            }
        }
        dump("enc_emb", &x);
        for layer in &self.encoder {
            let k = layer.attn.wk.apply(&x, b * w);
            dump("Wk", &k);
            let v = layer.attn.wv.apply(&x, b * w);
            dump("Wv", &v);
            x = self.layer_attention(&layer.attn, &x, b, w, &k, &v, w, &mask);
            x = self.layer_ffn(&layer.ffn, &x, b * w);
        }
        Encoded { ctx: x, mask, width: w }
    }

    pub fn start_state(&self, b: usize) -> DecoderState {
        let d = self.dim;
        DecoderState {
            layers: self
                .decoder
                .iter()
                .map(|l| match l.autoreg {
                    DecoderAutoreg::Ssru(_) => LayerState::Ssru(vec![0.0; b * d]),
                    DecoderAutoreg::SelfAttention(_) => LayerState::Self_ { history: vec![Vec::new(); b] },
                })
                .collect(),
            context_kv: vec![None; self.decoder.len()],
        }
    }

    /// One decoder step for the active rows. `rows[i]` is the index of the
    /// encoder batch entry for active row i; `prev` is the previous word
    /// (`None` at step 0). Returns `rows x shortlist` scores.
    pub fn step(&self, enc: &Encoded, state: &mut DecoderState, rows: &[usize], prev: &[Option<u32>], pos: usize, out: &OutputLayer) -> Vec<f32> {
        let b = rows.len();
        let d = self.dim;
        let w = enc.width;
        let mut x = vec![0.0f32; b * d];
        for i in 0..b {
            let e = self.embed(&self.trg_emb, prev[i], pos);
            x[i * d..(i + 1) * d].copy_from_slice(&e);
        }
        // encoder context / mask for the active rows
        let mut ctx = vec![0.0f32; b * w * d];
        let mut emask = vec![0.0f32; b * w];
        for (i, &r) in rows.iter().enumerate() {
            ctx[i * w * d..(i + 1) * w * d].copy_from_slice(&enc.ctx[r * w * d..(r + 1) * w * d]);
            emask[i * w..(i + 1) * w].copy_from_slice(&enc.mask[r * w..(r + 1) * w]);
        }
        for (li, layer) in self.decoder.iter().enumerate() {
            match (&layer.autoreg, &mut state.layers[li]) {
                (DecoderAutoreg::Ssru(p), LayerState::Ssru(cell)) => {
                    let xw = p.w.apply(&x, b);
                    let f = p.wf.apply(&x, b);
                    let vec = vectorized(&[d]);
                    let mut out = vec![0.0f32; b * d];
                    for i in 0..b * d {
                        let s = if vec { math::sigmoid_vec(f[i]) } else { math::sigmoid_scalar(f[i]) };
                        let c = s * cell[i] + (1.0 - s) * xw[i];
                        cell[i] = c;
                        out[i] = if vec { math::relu_vec(c) } else { math::relu_scalar(c) };
                    }
                    for (a, &r) in out.iter_mut().zip(&x) {
                        *a += r;
                    }
                    x = Self::ln_rows(&out, b, d, &p.ln_scale, &p.ln_bias);
                    dump("ssru_ln", &x);
                }
                (DecoderAutoreg::SelfAttention(p), LayerState::Self_ { history }) => {
                    let t = pos + 1;
                    let mut vals = vec![0.0f32; b * t * d];
                    for i in 0..b {
                        history[i].extend_from_slice(&x[i * d..(i + 1) * d]);
                        vals[i * t * d..(i + 1) * t * d].copy_from_slice(&history[i]);
                    }
                    let k = p.wk.apply(&vals, b * t);
                    let v = p.wv.apply(&vals, b * t);
                    // triangle mask for a single query row is all ones -> -0.0
                    let mask = vec![(1.0f32 - 1.0) * MASK_FACTOR; b * t];
                    x = self.layer_attention(p, &x, b, 1, &k, &v, t, &mask);
                }
                _ => unreachable!(),
            }
            // cross-attention; Marian caches K/V and recomputes them only
            // when the number of elements changes (i.e. after purging).
            let p = &layer.context;
            let recompute = !matches!(&state.context_kv[li], Some((rows_cached, _, _)) if *rows_cached == b);
            if recompute {
                let k = p.wk.apply(&ctx, b * w);
                let v = p.wv.apply(&ctx, b * w);
                state.context_kv[li] = Some((b, k, v));
            }
            let (_, k, v) = state.context_kv[li].as_ref().unwrap();
            x = self.layer_attention(p, &x, b, 1, k, v, w, &emask);
            x = self.layer_ffn(&layer.ffn, &x, b);
        }
        let mut logits = out.apply(&x, b);
        if !self.skip_cost {
            let n = out.indices.len();
            for r in 0..b {
                math::log_softmax_row(&mut logits[r * n..(r + 1) * n]);
            }
        }
        logits
    }

    /// Selects the shortlisted output columns (`SelectColumnsB` + bias).
    pub fn output_layer(&self, indices: Vec<u32>) -> OutputLayer {
        let d = self.dim;
        let (q, qm) = match &self.output {
            OutputWeights::Tied { q, quant_mult_b } | OutputWeights::Separate { q, quant_mult_b } => (q, *quant_mult_b),
        };
        let mut w = Vec::with_capacity(indices.len() * d);
        for &i in &indices {
            w.extend_from_slice(&q[i as usize * d..(i as usize + 1) * d]);
        }
        let bias = self.output_bias.as_ref().map(|b| indices.iter().map(|&i| b[i as usize]).collect());
        OutputLayer { lin: Linear { w, k: d, n: indices.len(), quant_mult_b: qm, alpha: self.output_alpha, bias }, indices }
    }
}

pub struct OutputLayer {
    lin: Linear,
    pub indices: Vec<u32>,
}

impl OutputLayer {
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        self.lin.apply(x, rows)
    }
}

pub struct Encoded {
    ctx: Vec<f32>,
    mask: Vec<f32>,
    pub width: usize,
}

enum LayerState {
    Ssru(Vec<f32>),
    Self_ { history: Vec<Vec<f32>> },
}

pub struct DecoderState {
    layers: Vec<LayerState>,
    context_kv: Vec<Option<(usize, Vec<f32>, Vec<f32>)>>,
}

impl DecoderState {
    /// Keeps only the given active rows (batch purging), in order.
    pub fn select(&mut self, keep: &[usize], d: usize) {
        // Cached cross-attention K/V belong to the old row set.
        self.context_kv.iter_mut().for_each(|c| *c = None);
        for l in &mut self.layers {
            match l {
                LayerState::Ssru(cell) => {
                    let mut n = Vec::with_capacity(keep.len() * d);
                    for &k in keep {
                        n.extend_from_slice(&cell[k * d..(k + 1) * d]);
                    }
                    *cell = n;
                }
                LayerState::Self_ { history } => {
                    *history = keep.iter().map(|&k| std::mem::take(&mut history[k])).collect();
                }
            }
        }
    }
}
