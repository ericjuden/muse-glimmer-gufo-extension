// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
// (src/hymemory/tokenizer-rs/src/lib.rs, Apache-2.0). Changes: names and
// symbols renamed to muse_glimmer; stop ids come from generation_config.json
// (Muse has two) instead of config.json; the special-token spellings passed
// to the template (bos_token, eos_token, pad_token) are read from
// tokenizer_config.json and generation_config.json instead of being fixed
// strings; the model-config EOS cross-check follows Muse's nested text_config.
//! Thin C ABI over the official HF tokenizer and the model's actual Jinja.
//! The only decoder glue is the published ByteLevel byte alphabet, needed
//! because HF's String decode intentionally replaces incomplete UTF-8 while
//! Gufo's constraint vocabulary must consume the underlying bytes.
use minijinja::{Environment, Error as TemplateError, ErrorKind, Value};
use serde_json::Value as Json;
use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use tokenizers::Tokenizer;

#[repr(C)]
pub struct MuseGlimmerBytes { pub data: *mut u8, pub len: usize, pub capacity: usize }
#[repr(C)]
pub struct MuseGlimmerIds { pub data: *mut i32, pub len: usize, pub capacity: usize }
pub struct MuseGlimmerTokenizerHandle {
    tokenizer: Tokenizer,
    templates: Environment<'static>,
    vocab_size: u32,
    added: HashSet<u32>,
    stops: HashSet<u32>,
    byte_decoder: HashMap<char, u8>,
    bos_token: String,
    eos_token: String,
}
fn bytes(mut v: Vec<u8>) -> MuseGlimmerBytes {
    let b = MuseGlimmerBytes { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
fn ids(mut v: Vec<i32>) -> MuseGlimmerIds {
    let b = MuseGlimmerIds { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
unsafe fn input<'a>(p: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 { return Ok(""); }
    if p.is_null() { return Err("null input".into()); }
    std::str::from_utf8(std::slice::from_raw_parts(p, len)).map_err(|e| e.to_string())
}
unsafe fn handle<'a>(p: *const MuseGlimmerTokenizerHandle) -> Result<&'a MuseGlimmerTokenizerHandle, String> {
    p.as_ref().ok_or_else(|| "null tokenizer".into())
}
unsafe fn run(error: *mut MuseGlimmerBytes, f: impl FnOnce() -> Result<(), String>) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(f));
    let message = match result {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => "panic in native tokenizer".into(),
    };
    if !error.is_null() { *error = bytes(message.into_bytes()); }
    -1
}
// Matches tokenizers 0.23.1 pre_tokenizers/byte_level.rs bytes_char() exactly.
fn byte_decoder() -> HashMap<char, u8> {
    let visible = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut extra = 0;
    (0..=255).map(|b| {
        let cp = if visible(b) { b } else { let cp = 256 + extra; extra += 1; cp };
        (char::from_u32(cp).unwrap(), b as u8)
    }).collect()
}
// HF overrides Jinja's HTML-oriented tojson with json.dumps(ensure_ascii=False),
// preserving member order and default separators. Do the same for templates.
fn python_float(number: &serde_json::Number) -> String {
    let text = number.to_string();
    let (sign, unsigned) = if let Some(t) = text.strip_prefix('-') { ("-", t) } else { ("", text.as_str()) };
    let (mantissa, power) = match unsigned.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().unwrap()),
        None => (unsigned, 0),
    };
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let all: String = mantissa.chars().filter(|c| *c != '.').collect();
    let Some(first) = all.find(|c| c != '0') else { return format!("{sign}0.0"); };
    let exponent = power + point as i32 - first as i32 - 1;
    let digits = all[first..].trim_end_matches('0');
    if !(-4..16).contains(&exponent) {
        let fraction = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        return format!("{sign}{}{fraction}e{}{:02}", &digits[..1], if exponent < 0 { "-" } else { "+" }, exponent.abs());
    }
    if exponent < 0 { return format!("{sign}0.{}{}", "0".repeat((-exponent - 1) as usize), digits); }
    let width = exponent as usize + 1;
    if width >= digits.len() { format!("{sign}{digits}{}.0", "0".repeat(width - digits.len())) }
    else { format!("{sign}{}.{}", &digits[..width], &digits[width..]) }
}
fn python_json(value: &Json, indent: Option<usize>, depth: usize) -> String {
    let sep = if indent.is_some() { ",\n" } else { ", " };
    let pad = |d: usize| " ".repeat(indent.unwrap_or(0) * d);
    let container = |open: &str, close: &str, members: Vec<String>| {
        if members.is_empty() { return format!("{open}{close}"); }
        if indent.is_some() {
            format!("{open}\n{}{}\n{}{close}", pad(depth + 1), members.join(&format!("{sep}{}", pad(depth + 1))), pad(depth))
        } else { format!("{open}{}{close}", members.join(sep)) }
    };
    match value {
        Json::Array(a) => container("[", "]", a.iter().map(|v| python_json(v, indent, depth + 1)).collect()),
        Json::Object(o) => container("{", "}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), python_json(v, indent, depth + 1))).collect()),
        Json::Number(n) if n.is_f64() => python_float(n),
        _ => serde_json::to_string(value).unwrap(),
    }
}
fn tojson(value: Value, indent: Option<usize>) -> Result<String, TemplateError> {
    let json: Json = serde_json::to_value(value).map_err(|e| TemplateError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    Ok(python_json(&json, indent, 0))
}

// MiniJinja 2.12 parses a keyword argument's value without the inline
// `a if c else b` form, which Python Jinja accepts and Muse's template uses in
// `namespace(name=tcid if tcid else '')`. Parenthesising such a value changes
// the parse only, never the meaning. Only `namespace(...)` calls are touched;
// every other construct reaches MiniJinja unchanged, and anything it still
// rejects fails loudly when the template is compiled.
fn parenthesise_namespace_kwargs(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 16);
    let mut i = 0;
    while i < bytes.len() {
        let rest = &source[i..];
        let at_call = rest.starts_with("namespace(") && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'));
        if !at_call {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        out.push_str("namespace(");
        i += "namespace(".len();
        // Split the call's arguments at depth-0 commas up to the matching `)`.
        let (mut depth, mut quote, mut arg) = (0usize, None::<char>, String::new());
        let mut args: Vec<String> = Vec::new();
        let mut closed = false;
        while i < bytes.len() {
            let ch = source[i..].chars().next().unwrap();
            i += ch.len_utf8();
            if let Some(q) = quote {
                arg.push(ch);
                if ch == '\\' { if let Some(next) = source[i..].chars().next() { arg.push(next); i += next.len_utf8(); } }
                else if ch == q { quote = None; }
                continue;
            }
            match ch {
                '\'' | '"' => { quote = Some(ch); arg.push(ch); }
                '(' | '[' | '{' => { depth += 1; arg.push(ch); }
                ')' | ']' | '}' if depth > 0 => { depth -= 1; arg.push(ch); }
                ')' => { closed = true; break; }
                ',' if depth == 0 => { args.push(std::mem::take(&mut arg)); }
                _ => arg.push(ch),
            }
        }
        args.push(arg);
        let fixed: Vec<String> = args.into_iter().map(|a| {
            let Some((name, value)) = a.split_once('=') else { return a };
            let simple = !name.trim().is_empty() && name.trim().chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            let value = value.trim();
            if simple && !value.starts_with('=') && value.contains(" if ") && !(value.starts_with('(') && value.ends_with(')')) {
                format!("{}=({})", name.trim(), value)
            } else { a }
        }).collect();
        out.push_str(&fixed.join(", "));
        if closed { out.push(')'); }
    }
    out
}

/// What the GGUF container supplies in place of config.json,
/// generation_config.json and chat_template.jinja (release 0.3.0).
struct GgufSource { template: String, bos_id: u32, eos_ids: Vec<u32> }

#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_open(p: *const u8, len: usize, error: *mut MuseGlimmerBytes) -> *mut MuseGlimmerTokenizerHandle {
    let mut result = ptr::null_mut();
    run(error, || {
        result = Box::into_raw(Box::new(open_root(Path::new(input(p, len)?), None)?));
        Ok(())
    });
    result
}

/// Opens tokenizer.json and tokenizer_config.json from `p`; the chat template,
/// the BOS id and the stop ids come from the caller (the main GGUF's
/// tokenizer.chat_template, tokenizer.ggml.bos_token_id and the EOS ids).
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_open_gguf(p: *const u8, len: usize, template: *const u8, template_len: usize, bos_id: u32, eos: *const u32, eos_len: usize, error: *mut MuseGlimmerBytes) -> *mut MuseGlimmerTokenizerHandle {
    let mut result = ptr::null_mut();
    run(error, || {
        if template_len == 0 { return Err("the GGUF has no chat template".into()); }
        if eos_len == 0 || eos.is_null() { return Err("no stop ids given".into()); }
        let source = GgufSource {
            template: input(template, template_len)?.to_string(),
            bos_id,
            eos_ids: std::slice::from_raw_parts(eos, eos_len).to_vec(),
        };
        result = Box::into_raw(Box::new(open_root(Path::new(input(p, len)?), Some(source))?));
        Ok(())
    });
    result
}

fn open_root(root: &Path, gguf: Option<GgufSource>) -> Result<MuseGlimmerTokenizerHandle, String> {
    {
        let tokenizer_json = std::fs::read_to_string(root.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let raw: Json = serde_json::from_str(&tokenizer_json).map_err(|e| e.to_string())?;
        if raw["decoder"]["type"] != "ByteLevel" {
            return Err("constraint pieces require the ByteLevel decoder of the pinned Muse-Glimmer tokenizer".into());
        }
        let mut tokenizer = Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(|e| e.to_string())?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        let vocab_size = tokenizer.get_vocab(true).values().copied().max().ok_or("empty vocabulary")?.checked_add(1).ok_or("vocabulary overflow")?;
        if vocab_size > i32::MAX as u32 { return Err("vocabulary exceeds int32".into()); }
        let added = tokenizer.get_added_tokens_decoder().keys().copied().collect();
        let config: Json = serde_json::from_str(&std::fs::read_to_string(root.join("tokenizer_config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        // AutoTokenizer applies this map after loading tokenizer.json. These
        // snapshots already contain it; reject a mismatched bundle explicitly.
        if let Some(entries) = config["added_tokens_decoder"].as_object() {
            for (id, value) in entries {
                let expected = id.parse::<u32>().map_err(|e| e.to_string())?;
                if let Some(token) = value["content"].as_str() {
                    if tokenizer.token_to_id(token) != Some(expected) { return Err(format!("tokenizer config/JSON disagree on token {id}")); }
                }
            }
        }
        let mut stops = HashSet::new();
        let id_of = |v: &Json| -> Result<u32, String> {
            let n = v.as_u64().ok_or("token id is not an unsigned integer")?;
            u32::try_from(n).map_err(|e| e.to_string())
        };
        let ids_of = |v: &Json| -> Result<Vec<u32>, String> {
            match v { Json::Array(a) => a.iter().map(&id_of).collect(), other => Ok(vec![id_of(other)?]) }
        };
        let bos_id;
        if let Some(source) = &gguf {
            for id in &source.eos_ids { stops.insert(*id); }
            bos_id = source.bos_id;
        } else {
            let model_config: Json = serde_json::from_slice(&std::fs::read(root.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let generation: Json = serde_json::from_slice(&std::fs::read(root.join("generation_config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            for id in ids_of(&generation["eos_token_id"])? { stops.insert(id); }
            // The text config's EOS must be one of the generation stops.
            let text_eos = id_of(&model_config["text_config"]["eos_token_id"])?;
            if !stops.contains(&text_eos) { return Err("model config/generation config EOS disagree".into()); }
            bos_id = id_of(&model_config["text_config"]["bos_token_id"])?;
        }
        if stops.is_empty() { return Err("generation_config has no EOS ids".into()); }
        let special = |name: &str| -> Result<String, String> {
            let text = config[name].as_str().ok_or_else(|| format!("tokenizer_config has no {name}"))?;
            tokenizer.token_to_id(text).ok_or_else(|| format!("{name} {text:?} is not in the vocabulary"))?;
            Ok(text.to_string())
        };
        let bos_token = special("bos_token")?;
        let eos_token = special("eos_token")?;
        if tokenizer.token_to_id(&bos_token) != Some(bos_id) { return Err("model config/tokenizer BOS disagree".into()); }
        let source = match &gguf {
            Some(g) => g.template.clone(),
            None => std::fs::read_to_string(root.join("chat_template.jinja")).map_err(|e| e.to_string())?,
        };
        // Transformers marks assistant spans for return_assistant_tokens_mask.
        // Rendering needs the enclosed text, but no mask. The empty Jinja
        // comments preserve the exact whitespace trimming of the 1.5 tags.
        let source = source.replace("{%- generation %}", "{#- generation #}")
            .replace("{%- endgeneration %}", "{#- endgeneration #}");
        let mut templates = Environment::new();
        templates.set_trim_blocks(true);
        templates.set_lstrip_blocks(true);
        // minijinja-contrib 2.12 accepts only dict.get(key). Image and
        // text parts in the 1.5 template use dict.get(key, default).
        templates.set_unknown_method_callback(|state, value, method, args| {
            if method == "get" && value.kind() == minijinja::value::ValueKind::Map {
                if let [key, default] = args {
                    let item = value.get_item(key)?;
                    return Ok(if item.is_undefined() { default.clone() } else { item });
                }
            }
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        });
        templates.add_filter("tojson", tojson);
        templates.add_function("raise_exception", |message: String| -> Result<String, TemplateError> { Err(TemplateError::new(ErrorKind::InvalidOperation, message)) });
        templates.add_template_owned("chat", parenthesise_namespace_kwargs(&source)).map_err(|e| e.to_string())?;
        Ok(MuseGlimmerTokenizerHandle { tokenizer, templates, vocab_size, added, stops, byte_decoder: byte_decoder(), bos_token, eos_token })
    }
}
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_close(p: *mut MuseGlimmerTokenizerHandle) { if !p.is_null() { drop(Box::from_raw(p)); } }
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_bytes_free(b: MuseGlimmerBytes) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_ids_free(b: MuseGlimmerIds) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_encode(p: *const MuseGlimmerTokenizerHandle, text: *const u8, len: usize, special: c_int, out: *mut MuseGlimmerIds, error: *mut MuseGlimmerBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null output".into()); }
        let t = handle(p)?;
        let encoding = t.tokenizer.encode(input(text, len)?, special != 0).map_err(|e| e.to_string())?;
        *out = ids(encoding.get_ids().iter().map(|id| *id as i32).collect());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_decode(p: *const MuseGlimmerTokenizerHandle, input_ids: *const i32, len: usize, skip: c_int, out: *mut MuseGlimmerBytes, error: *mut MuseGlimmerBytes) -> c_int {
    run(error, || {
        if out.is_null() || (len > 0 && input_ids.is_null()) { return Err("null decode buffer".into()); }
        let t = handle(p)?;
        let input_ids = if len == 0 { &[][..] } else { std::slice::from_raw_parts(input_ids, len) };
        let ids: Result<Vec<u32>, _> = input_ids.iter().map(|id| {
            if *id < 0 || *id as u32 >= t.vocab_size { Err(format!("token id {id} out of range")) } else { Ok(*id as u32) }
        }).collect();
        *out = bytes(t.tokenizer.decode(&ids?, skip != 0).map_err(|e| e.to_string())?.into_bytes());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_vocab_size(p: *const MuseGlimmerTokenizerHandle) -> u32 { p.as_ref().map_or(0, |t| t.vocab_size) }
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_token_id(p: *const MuseGlimmerTokenizerHandle, text: *const u8, len: usize) -> i32 {
    let Some(t) = p.as_ref() else { return -1; };
    input(text, len).ok().and_then(|s| t.tokenizer.token_to_id(s)).map_or(-1, |id| id as i32)
}
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_is_stop(p: *const MuseGlimmerTokenizerHandle, id: i32) -> c_int { p.as_ref().map_or(0, |t| t.stops.contains(&(id as u32)) as c_int) }
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_piece(p: *const MuseGlimmerTokenizerHandle, id: u32, out: *mut MuseGlimmerBytes, error: *mut MuseGlimmerBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null piece output".into()); }
        let t = handle(p)?;
        if id >= t.vocab_size { return Err("piece id out of range".into()); }
        let token = t.tokenizer.id_to_token(id).unwrap_or_default();
        let piece = if t.added.contains(&id) { token.into_bytes() } else {
            token.chars().map(|c| t.byte_decoder.get(&c).copied().ok_or_else(|| format!("base token {id} is not ByteLevel"))).collect::<Result<Vec<u8>, _>>()?
        };
        *out = bytes(piece);
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn muse_glimmer_tokenizer_render(p: *const MuseGlimmerTokenizerHandle, json: *const u8, len: usize, out: *mut MuseGlimmerBytes, error: *mut MuseGlimmerBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null render output".into()); }
        let t = handle(p)?;
        let mut context: Json = serde_json::from_str(input(json, len)?).map_err(|e| e.to_string())?;
        if context["messages"].as_array().is_none_or(|m| m.is_empty()) { return Err("chat messages must be a nonempty array".into()); }
        // HF passes tokenizer special tokens as template kwargs.
        for (name, token) in [("bos_token", &t.bos_token), ("eos_token", &t.eos_token)] {
            if context.get(name).is_none() { context[name] = Json::String(token.clone()); }
        }
        let rendered = t.templates.get_template("chat").map_err(|e| e.to_string())?.render(context).map_err(|e| e.to_string())?;
        *out = bytes(rendered.into_bytes());
        Ok(())
    })
}
