//! JNI backend of the drop-in `ai.onnxruntime` Java package (java/ai/onnxruntime):
//! sessions run on the pure-Rust ONNX interpreter instead of ONNX Runtime.
//!
//! Tensors cross the boundary as (dtype code, shape, little-endian bytes);
//! string tensors as Java String[] created with NewStringUTF, exactly as
//! onnxruntime's Java binding does (so strings stop at the first NUL byte).

use jni::objects::{JByteArray, JClass, JLongArray, JObject, JObjectArray, JString};
use jni::sys::{jlong, jobjectArray, jsize};
use jni::JNIEnv;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::onnx::tensor::{Data, Tensor};
use crate::onnx::Session;

fn throw(env: &mut JNIEnv, msg: &str) {
    let _ = env.throw_new("ai/onnxruntime/OrtException", msg);
}

fn guard<'l, T>(env: &mut JNIEnv<'l>, default: T, f: impl FnOnce(&mut JNIEnv<'l>) -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(|| f(env))) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            throw(env, &e);
            default
        }
        Err(p) => {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "native panic".into());
            throw(env, &msg);
            default
        }
    }
}

const FLOAT: i32 = 1;
const UINT8: i32 = 2;
const INT8: i32 = 3;
const INT32: i32 = 6;
const INT64: i32 = 7;
const STRING: i32 = 8;
const BOOL: i32 = 9;

fn tensor_from_bytes(code: i32, shape: Vec<usize>, b: &[u8]) -> Result<Tensor, String> {
    let n: usize = shape.iter().product();
    let es = match code {
        FLOAT | INT32 => 4,
        INT64 => 8,
        UINT8 | INT8 | BOOL => 1,
        _ => return Err(format!("unsupported input tensor type {code}")),
    };
    if b.len() != n * es {
        return Err(format!("tensor data has {} bytes, shape {:?} needs {}", b.len(), shape, n * es));
    }
    let data = match code {
        FLOAT => Data::F32(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        INT32 => Data::I32(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()),
        INT64 => Data::I64(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        UINT8 => Data::U8(b.to_vec()),
        INT8 => Data::I8(b.iter().map(|&x| x as i8).collect()),
        _ => Data::Bool(b.iter().map(|&x| x != 0).collect()),
    };
    Ok(Tensor { shape, data })
}

fn tensor_bytes(t: &Tensor) -> (i32, Vec<u8>) {
    match &t.data {
        Data::F32(v) => (FLOAT, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Data::I32(v) => (INT32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Data::I64(v) => (INT64, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Data::U8(v) => (UINT8, v.clone()),
        Data::I8(v) => (INT8, v.iter().map(|&x| x as u8).collect()),
        Data::Bool(v) => (BOOL, v.iter().map(|&x| x as u8).collect()),
        Data::Str(_) => (STRING, vec![]),
    }
}

/// NewStringUTF on the raw bytes, as onnxruntime's Java binding does.
fn new_string_utf<'l>(env: &mut JNIEnv<'l>, b: &[u8]) -> Result<JObject<'l>, String> {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    let c = std::ffi::CString::new(&b[..end]).unwrap();
    let raw = env.get_raw();
    let s = unsafe { ((**raw).NewStringUTF.unwrap())(raw, c.as_ptr()) };
    if s.is_null() {
        return Err("NewStringUTF failed".into());
    }
    Ok(unsafe { JObject::from_raw(s) })
}

fn string_array<'l>(env: &mut JNIEnv<'l>, v: &[String]) -> Result<JObjectArray<'l>, String> {
    let a = env.new_object_array(v.len() as jsize, "java/lang/String", JObject::null()).map_err(|e| e.to_string())?;
    for (i, s) in v.iter().enumerate() {
        let js = env.new_string(s).map_err(|e| e.to_string())?;
        env.set_object_array_element(&a, i as jsize, js).map_err(|e| e.to_string())?;
    }
    Ok(a)
}

#[no_mangle]
pub extern "system" fn Java_ai_onnxruntime_OrtSession_nativeLoad(mut env: JNIEnv, _c: JClass, path: JString, opt_level: jni::sys::jint) -> jlong {
    guard(&mut env, 0, |env| {
        let p: String = env.get_string(&path).map_err(|e| e.to_string())?.into();
        let s = Session::load_with_level(&p, opt_level)?;
        Ok(Box::into_raw(Box::new(s)) as jlong)
    })
}

#[no_mangle]
pub extern "system" fn Java_ai_onnxruntime_OrtSession_nativeClose(_env: JNIEnv, _c: JClass, h: jlong) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut Session) });
    }
}

#[no_mangle]
pub extern "system" fn Java_ai_onnxruntime_OrtSession_nativeNames(mut env: JNIEnv, _c: JClass, h: jlong, outputs: jni::sys::jboolean) -> jobjectArray {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let s = unsafe { &*(h as *const Session) };
        let v = if outputs != 0 { s.output_names() } else { s.input_names() };
        Ok(string_array(env, v)?.into_raw())
    })
}

/// Runs the session. `datas[i]` is a byte[] (or String[] for strings);
/// returns [Integer-coded int[]{type}, long[] shape, byte[]|String[] data] * n.
#[no_mangle]
pub extern "system" fn Java_ai_onnxruntime_OrtSession_nativeRun<'l>(
    mut env: JNIEnv<'l>,
    _c: JClass,
    h: jlong,
    names: JObjectArray<'l>,
    types: jni::objects::JIntArray<'l>,
    shapes: JObjectArray<'l>,
    datas: JObjectArray<'l>,
    out_names: JObjectArray<'l>,
) -> jobjectArray {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let s = unsafe { &*(h as *const Session) };
        let n = env.get_array_length(&names).map_err(|e| e.to_string())? as usize;
        let mut ty = vec![0i32; n];
        env.get_int_array_region(&types, 0, &mut ty).map_err(|e| e.to_string())?;
        let mut inputs = HashMap::new();
        for i in 0..n {
            let name: String = {
                let o = env.get_object_array_element(&names, i as jsize).map_err(|e| e.to_string())?;
                env.get_string(&JString::from(o)).map_err(|e| e.to_string())?.into()
            };
            let sh = JLongArray::from(env.get_object_array_element(&shapes, i as jsize).map_err(|e| e.to_string())?);
            let sl = env.get_array_length(&sh).map_err(|e| e.to_string())? as usize;
            let mut shape = vec![0i64; sl];
            env.get_long_array_region(&sh, 0, &mut shape).map_err(|e| e.to_string())?;
            let shape: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            let d = env.get_object_array_element(&datas, i as jsize).map_err(|e| e.to_string())?;
            let t = if ty[i] == STRING {
                let arr = JObjectArray::from(d);
                let len = env.get_array_length(&arr).map_err(|e| e.to_string())?;
                let mut v = Vec::new();
                for k in 0..len {
                    let o = env.get_object_array_element(&arr, k).map_err(|e| e.to_string())?;
                    let st: String = env.get_string(&JString::from(o)).map_err(|e| e.to_string())?.into();
                    v.push(st.into_bytes());
                }
                Tensor { shape, data: Data::Str(v) }
            } else {
                let b = env.convert_byte_array(JByteArray::from(d)).map_err(|e| e.to_string())?;
                tensor_from_bytes(ty[i], shape, &b)?
            };
            inputs.insert(name, t);
        }
        let all = s.run_all(inputs)?;
        let on = env.get_array_length(&out_names).map_err(|e| e.to_string())? as usize;
        let res = env.new_object_array((3 * on) as jsize, "java/lang/Object", JObject::null()).map_err(|e| e.to_string())?;
        for i in 0..on {
            let name: String = {
                let o = env.get_object_array_element(&out_names, i as jsize).map_err(|e| e.to_string())?;
                env.get_string(&JString::from(o)).map_err(|e| e.to_string())?.into()
            };
            let t = all.get(&name).or_else(|| s.model.graph.initializers.get(&name)).ok_or_else(|| format!("output {name} not produced"))?;
            let (code, bytes) = tensor_bytes(t);
            let ta = env.new_int_array(1).map_err(|e| e.to_string())?;
            env.set_int_array_region(&ta, 0, &[code]).map_err(|e| e.to_string())?;
            let sh: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
            let sa = env.new_long_array(sh.len() as jsize).map_err(|e| e.to_string())?;
            env.set_long_array_region(&sa, 0, &sh).map_err(|e| e.to_string())?;
            let data: JObject = if let Data::Str(v) = &t.data {
                let a = env.new_object_array(v.len() as jsize, "java/lang/String", JObject::null()).map_err(|e| e.to_string())?;
                for (k, b) in v.iter().enumerate() {
                    let js = new_string_utf(env, b)?;
                    env.set_object_array_element(&a, k as jsize, js).map_err(|e| e.to_string())?;
                }
                a.into()
            } else {
                env.byte_array_from_slice(&bytes).map_err(|e| e.to_string())?.into()
            };
            env.set_object_array_element(&res, (3 * i) as jsize, ta).map_err(|e| e.to_string())?;
            env.set_object_array_element(&res, (3 * i + 1) as jsize, sa).map_err(|e| e.to_string())?;
            env.set_object_array_element(&res, (3 * i + 2) as jsize, data).map_err(|e| e.to_string())?;
        }
        Ok(res.into_raw())
    })
}
