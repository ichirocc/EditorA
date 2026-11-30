//! Pure-Rust replacement for RTranslator's C++ NDK layer.
//!
//! Each module is a port of one native component of the base app. The JNI
//! entry points (feature `jni`) keep the exact symbol names of the C++
//! originals, so the Java side of RTranslator works unchanged.

pub mod cache_container;
pub mod proto;
pub mod sentencepiece;
pub mod fasttext;
pub mod sqlite;
pub mod dictionary;

#[cfg(feature = "jni")]
pub mod jni_ort;
#[cfg(feature = "jni")]
pub mod jni_api;
pub mod marian;
pub mod bergamot;
pub mod onnx;
pub mod plamo;
