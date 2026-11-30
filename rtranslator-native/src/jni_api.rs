//! JNI entry points. Symbol names, signatures and observable behaviour
//! match the C++ files they replace, so RTranslator's Java classes work
//! unchanged.
//!
//! Every entry point catches Rust panics and turns them into a Java
//! `RuntimeException` instead of aborting the process.

use jni::objects::{JByteBuffer, JClass, JIntArray, JObject, JObjectArray, JString};
use jni::sys::{jboolean, jdouble, jint, jlong, jobject, jobjectArray, jstring};
use jni::JNIEnv;
use std::ffi::CStr;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::cache_container::CacheContainer;
use crate::dictionary::DictionaryTranslator;
use crate::fasttext::FastText;
use crate::sentencepiece::SentencePieceProcessor;

fn throw(env: &mut JNIEnv, msg: &str) {
    let _ = env.throw_new("java/lang/RuntimeException", msg);
}

/// Runs `f`, converting both `Err` and panics into a Java exception.
fn guard<'l, T: Default>(env: &mut JNIEnv<'l>, f: impl FnOnce(&mut JNIEnv<'l>) -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(|| f(env))) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            throw(env, &e);
            T::default()
        }
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "native panic".into());
            throw(env, &msg);
            T::default()
        }
    }
}

/// The bytes `GetStringUTFChars` returns (Modified UTF-8), which is what
/// the C++ code operated on.
pub(crate) fn jstring_bytes(env: &mut JNIEnv, s: &JString) -> Result<Vec<u8>, String> {
    let js = env.get_string(s).map_err(|e| e.to_string())?;
    let bytes = unsafe { CStr::from_ptr(js.get_raw()) }.to_bytes().to_vec();
    Ok(bytes)
}

/// Decodes Modified UTF-8 / CESU-8 (surrogate pairs, `C0 80`) to UTF-8.
pub(crate) fn mutf8_to_string(b: &[u8]) -> String {
    let mut units: Vec<u16> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c < 0x80 {
            units.push(c as u16);
            i += 1;
        } else if c & 0xE0 == 0xC0 && i + 1 < b.len() {
            units.push((((c & 0x1F) as u16) << 6) | (b[i + 1] & 0x3F) as u16);
            i += 2;
        } else if c & 0xF0 == 0xE0 && i + 2 < b.len() {
            units.push((((c & 0x0F) as u16) << 12) | (((b[i + 1] & 0x3F) as u16) << 6) | (b[i + 2] & 0x3F) as u16);
            i += 3;
        } else {
            units.push(0xFFFD);
            i += 1;
        }
    }
    String::from_utf16_lossy(&units)
}

pub(crate) fn new_jstring(env: &mut JNIEnv, bytes: &[u8]) -> Result<jstring, String> {
    let s = String::from_utf8_lossy(bytes);
    env.new_string(s.as_ref()).map(|s| s.into_raw()).map_err(|e| e.to_string())
}

pub(crate) fn new_string_array(env: &mut JNIEnv, items: &[String]) -> Result<jobjectArray, String> {
    let arr = env
        .new_object_array(items.len() as i32, "java/lang/String", JObject::null())
        .map_err(|e| e.to_string())?;
    for (i, s) in items.iter().enumerate() {
        let js = env.new_string(s).map_err(|e| e.to_string())?;
        env.set_object_array_element(&arr, i as i32, &js).map_err(|e| e.to_string())?;
        env.delete_local_ref(js).map_err(|e| e.to_string())?;
    }
    Ok(arr.into_raw())
}

fn read_int_array(env: &mut JNIEnv, arr: &JIntArray) -> Result<Vec<i32>, String> {
    let n = env.get_array_length(arr).map_err(|e| e.to_string())? as usize;
    let mut v = vec![0i32; n];
    env.get_int_array_region(arr, 0, &mut v).map_err(|e| e.to_string())?;
    Ok(v)
}

fn new_int_array(env: &mut JNIEnv, v: &[i32]) -> Result<jni::sys::jintArray, String> {
    let arr = env.new_int_array(v.len() as i32).map_err(|e| e.to_string())?;
    env.set_int_array_region(&arr, 0, v).map_err(|e| e.to_string())?;
    Ok(arr.into_raw())
}

unsafe fn handle<'a, T>(ptr: jlong) -> Result<&'a mut T, String> {
    if ptr == 0 {
        return Err("null native handle".into());
    }
    Ok(&mut *(ptr as *mut T))
}

// ---------------------------------------------------------------------------
// CacheContainerNative (nie.translator.rtranslator.tools.nn)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_tools_nn_CacheContainerNative_initialize(
    mut env: JNIEnv,
    _this: JObject,
    dim1: jint,
    dim2: jint,
    dim3: jint,
    dim4: jint,
    dim5: jint,
) -> jlong {
    guard(&mut env, |_| {
        if [dim1, dim2, dim3, dim4, dim5].iter().any(|&d| d < 0) {
            return Err("negative cache dimension".into());
        }
        let c = CacheContainer::new(dim1 as usize, dim2 as usize, dim3 as usize, dim4 as usize, dim5 as usize);
        Ok(Box::into_raw(Box::new(c)) as jlong)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_tools_nn_CacheContainerNative_insertValues(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    index: jint,
    data: JByteBuffer,
) {
    guard(&mut env, |env| {
        let c = unsafe { handle::<CacheContainer>(ptr)? };
        let addr = env.get_direct_buffer_address(&data).map_err(|e| e.to_string())?;
        let cap = env.get_direct_buffer_capacity(&data).map_err(|e| e.to_string())?;
        if cap != c.buffer_bytes() {
            // The C++ version only logged this; refusing avoids out-of-bounds access.
            return Err(format!("size of buffer different from expected ({cap} != {})", c.buffer_bytes()));
        }
        if index < 0 || index as usize >= c.num_slots() {
            return Err("cache index out of range".into());
        }
        unsafe { c.insert(index as usize, addr as *mut f32) };
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_tools_nn_CacheContainerNative_reorder(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    indexes: JIntArray,
) {
    guard(&mut env, |env| {
        let c = unsafe { handle::<CacheContainer>(ptr)? };
        let idx = read_int_array(env, &indexes)?;
        if !c.all_slots_filled() {
            return Err("cache container has unfilled slots".into());
        }
        unsafe { c.reorder(&idx) };
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_tools_nn_CacheContainerNative_getBuffer(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    index: jint,
) -> jobject {
    guard(&mut env, |env| {
        let c = unsafe { handle::<CacheContainer>(ptr)? };
        if index < 0 || index as usize >= c.num_slots() {
            return Err("cache index out of range".into());
        }
        let p = c.slot(index as usize) as *mut u8;
        let buf = unsafe { env.new_direct_byte_buffer(p, c.buffer_bytes()) }.map_err(|e| e.to_string())?;
        Ok(buf.into_raw())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_tools_nn_CacheContainerNative_close(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
) {
    guard(&mut env, |_| {
        if ptr != 0 {
            drop(unsafe { Box::from_raw(ptr as *mut CacheContainer) });
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// SentencePieceProcessorJava
// ---------------------------------------------------------------------------

/// The C++ object exists before `Load`; an unloaded processor encodes to
/// nothing, like a SentencePieceProcessor with a failed status.
type SpHandle = Option<SentencePieceProcessor>;

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_SentencePieceProcessorNative(
    mut env: JNIEnv,
    _this: JObject,
) -> jlong {
    guard(&mut env, |_| Ok(Box::into_raw(Box::new(SpHandle::None)) as jlong))
}

/// MagiTranslator addition: frees the processor (C++: `delete processor`).
/// The Java side guarantees it is called at most once per handle.
#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_destroyNative(
    _env: JNIEnv,
    _this: JObject,
    ptr: jlong,
) {
    if ptr != 0 {
        drop(unsafe { Box::from_raw(ptr as *mut SpHandle) });
    }
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_LoadNative(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    vocab_file: JString,
) {
    guard(&mut env, |env| {
        let h = unsafe { handle::<SpHandle>(ptr)? };
        let path = mutf8_to_string(&jstring_bytes(env, &vocab_file)?);
        // The C++ code ignored the returned status; so do we, leaving the
        // processor unloaded on failure.
        *h = SentencePieceProcessor::load(&path).ok();
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_encodeNative(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    text: JString,
) -> jni::sys::jintArray {
    guard(&mut env, |env| {
        let h = unsafe { handle::<SpHandle>(ptr)? };
        let bytes = jstring_bytes(env, &text)?;
        let ids = h.as_ref().map(|sp| sp.encode(&bytes)).unwrap_or_default();
        new_int_array(env, &ids)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_PieceToIDNative(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    token: JString,
) -> jint {
    guard(&mut env, |env| {
        let h = unsafe { handle::<SpHandle>(ptr)? };
        let bytes = jstring_bytes(env, &token)?;
        // An unloaded C++ processor returns 0 here.
        Ok(h.as_ref().map(|sp| sp.piece_to_id(&bytes)).unwrap_or(0))
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_IDToPieceNative(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    id: jint,
) -> jstring {
    guard(&mut env, |env| {
        let h = unsafe { handle::<SpHandle>(ptr)? };
        let piece = h.as_ref().map(|sp| sp.id_to_piece(id).to_vec()).unwrap_or_default();
        new_jstring(env, &piece)
    })
}

/// Broken in the C++ version (wrote through an uninitialised pointer);
/// implemented properly here.
#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_SentencePieceProcessorJava_decodeNative(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    ids: JIntArray,
) -> jstring {
    guard(&mut env, |env| {
        let h = unsafe { handle::<SpHandle>(ptr)? };
        let ids = read_int_array(env, &ids)?;
        let text = h.as_ref().map(|sp| sp.decode(&ids)).unwrap_or_default();
        new_jstring(env, &text)
    })
}

// ---------------------------------------------------------------------------
// LanguageDetector (fastText)
// ---------------------------------------------------------------------------

/// `new fasttext::FastText()`: an empty object until `loadModel`.
type FtHandle = Option<FastText>;

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_LanguageDetector_initFastText(
    mut env: JNIEnv,
    _this: JObject,
) -> jlong {
    guard(&mut env, |_| Ok(Box::into_raw(Box::new(FtHandle::None)) as jlong))
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_LanguageDetector_loadModel(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    path: JString,
) {
    guard(&mut env, |env| {
        let h = unsafe { handle::<FtHandle>(ptr)? };
        let path = mutf8_to_string(&jstring_bytes(env, &path)?);
        // The C++ version threw std::invalid_argument (aborting the app);
        // we raise a Java exception with the same message instead.
        *h = Some(FastText::load(&path).map_err(|e| format!("{path} {e}"))?);
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_LanguageDetector_predictLanguage(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    text: JString,
    confidence_threshold: jdouble,
) -> jstring {
    guard(&mut env, |env| {
        let h = unsafe { handle::<FtHandle>(ptr)? };
        let ft = h.as_ref().ok_or("fastText model is not loaded")?;
        let bytes = jstring_bytes(env, &text)?;
        let preds = ft.predict_line(&bytes, 1, confidence_threshold as f32)?;
        let label = match preds.first() {
            Some((_score, label)) => label.strip_prefix("__label__").unwrap_or(label).to_string(),
            None => "und".to_string(),
        };
        new_jstring(env, label.as_bytes())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_LanguageDetector_release(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
) {
    guard(&mut env, |_| {
        if ptr != 0 {
            drop(unsafe { Box::from_raw(ptr as *mut FtHandle) });
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// DictionaryTranslator (static methods, global state like the C++ file)
// ---------------------------------------------------------------------------

fn dict_service() -> &'static DictionaryTranslator {
    static S: std::sync::OnceLock<DictionaryTranslator> = std::sync::OnceLock::new();
    S.get_or_init(DictionaryTranslator::new)
}

fn new_bytes_array(env: &mut JNIEnv, items: &[Vec<u8>]) -> Result<jobjectArray, String> {
    let strings: Vec<String> = items.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect();
    new_string_array(env, &strings)
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_initializeServiceNative(
    mut env: JNIEnv,
    _class: JClass,
    db_path: JString,
) {
    guard(&mut env, |env| {
        let p = mutf8_to_string(&jstring_bytes(env, &db_path)?);
        dict_service().initialize_service(&p);
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_loadDictionaryNative(
    mut env: JNIEnv,
    _class: JClass,
    lang: JString,
) {
    guard(&mut env, |env| {
        let l = mutf8_to_string(&jstring_bytes(env, &lang)?);
        dict_service().load_dictionary(&l);
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_unloadDictionaryNative(
    mut env: JNIEnv,
    _class: JClass,
    lang: JString,
) {
    guard(&mut env, |env| {
        let l = mutf8_to_string(&jstring_bytes(env, &lang)?);
        dict_service().unload_dictionary(&l);
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_translateWordNative(
    mut env: JNIEnv,
    _class: JClass,
    word: JString,
    src_lang: JString,
    trg_lang: JString,
) -> jobjectArray {
    guard(&mut env, |env| {
        let w = jstring_bytes(env, &word)?;
        let s = mutf8_to_string(&jstring_bytes(env, &src_lang)?);
        let t = mutf8_to_string(&jstring_bytes(env, &trg_lang)?);
        let out = dict_service().translate_word(&w, &s, &t)?;
        new_bytes_array(env, &out)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_containsWordNative(
    mut env: JNIEnv,
    _class: JClass,
    word: JString,
    lang: JString,
) -> jboolean {
    guard(&mut env, |env| {
        let w = jstring_bytes(env, &word)?;
        let l = mutf8_to_string(&jstring_bytes(env, &lang)?);
        Ok(dict_service().contains_word(&w, &l)? as jboolean)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_DictionaryTranslator_cleanupNative(
    mut env: JNIEnv,
    _class: JClass,
) {
    guard(&mut env, |_| {
        dict_service().cleanup();
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// BergamotTranslator (static methods, global service like the C++ file)
// ---------------------------------------------------------------------------

fn bergamot_service() -> &'static crate::bergamot::BergamotService {
    static S: std::sync::OnceLock<crate::bergamot::BergamotService> = std::sync::OnceLock::new();
    S.get_or_init(crate::bergamot::BergamotService::new)
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_BergamotTranslator_initializeServiceNative(
    mut env: JNIEnv,
    _class: JClass,
) {
    guard(&mut env, |_| {
        let _ = bergamot_service();
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_BergamotTranslator_loadModelIntoCacheNative(
    mut env: JNIEnv,
    _class: JClass,
    to_eng_cfg: JString,
    from_eng_cfg: JString,
    lang: JString,
) {
    guard(&mut env, |env| {
        let to = mutf8_to_string(&jstring_bytes(env, &to_eng_cfg)?);
        let from = mutf8_to_string(&jstring_bytes(env, &from_eng_cfg)?);
        let l = mutf8_to_string(&jstring_bytes(env, &lang)?);
        bergamot_service().load_model_into_cache(&to, &from, &l)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_BergamotTranslator_unloadModelFromCacheNative(
    mut env: JNIEnv,
    _class: JClass,
    lang: JString,
) {
    guard(&mut env, |env| {
        let l = mutf8_to_string(&jstring_bytes(env, &lang)?);
        bergamot_service().unload_model_from_cache(&l);
        Ok(())
    })
}

/// Inputs are passed on as the Modified UTF-8 bytes the C++ code received
/// from `GetStringUTFChars`, so behaviour (including on supplementary
/// characters) is the same.
#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_BergamotTranslator_translateMultipleNative(
    mut env: JNIEnv,
    _class: JClass,
    inputs: JObjectArray,
    src_lang: JString,
    trg_lang: JString,
) -> jobjectArray {
    guard(&mut env, |env| {
        let n = env.get_array_length(&inputs).map_err(|e| e.to_string())?;
        let mut texts = Vec::with_capacity(n as usize);
        for i in 0..n {
            let o = env.get_object_array_element(&inputs, i).map_err(|e| e.to_string())?;
            let js = JString::from(o);
            texts.push(jstring_bytes(env, &js)?);
            env.delete_local_ref(js).map_err(|e| e.to_string())?;
        }
        let s = mutf8_to_string(&jstring_bytes(env, &src_lang)?);
        let t = mutf8_to_string(&jstring_bytes(env, &trg_lang)?);
        let out = bergamot_service().translate_multiple(texts, &s, &t)?;
        // NewStringUTF stops at the first NUL, as with c_str() in C++.
        let out: Vec<String> = out
            .into_iter()
            .map(|b| {
                let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                mutf8_to_string(&b[..end])
            })
            .collect();
        new_string_array(env, &out)
    })
}

#[no_mangle]
pub extern "system" fn Java_nie_translator_rtranslator_voice_1translation_neural_1networks_translation_BergamotTranslator_cleanupNative(
    mut env: JNIEnv,
    _class: JClass,
) {
    guard(&mut env, |_| {
        bergamot_service().cleanup();
        Ok(())
    })
}
