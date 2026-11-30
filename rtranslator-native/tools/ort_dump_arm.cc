// arm64 reference harness: runs a model (with all intermediates exposed as
// outputs) on onnxruntime's aarch64 build and writes inputs + every value in
// the dump format of ort_dump.py. Run under qemu-aarch64.
// usage: ort_dump_arm model_all.onnx inputs.bin out.bin [optlevel 0|1|2|99]
// (ORT_OPTIMIZED_OUT=path saves the optimized graph)
#include <onnxruntime_cxx_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
struct T { std::string name; int code; std::vector<int64_t> shape; std::vector<char> data; };
static std::vector<T> read(const char* p) {
  std::ifstream f(p, std::ios::binary); std::vector<T> out;
  while (true) { uint32_t nl; if (!f.read((char*)&nl, 4)) break; T t; t.name.resize(nl); f.read(&t.name[0], nl);
    uint32_t nd; f.read((char*)&t.code, 4); f.read((char*)&nd, 4); t.shape.resize(nd); size_t n = 1;
    for (auto& d : t.shape) { uint64_t v; f.read((char*)&v, 8); d = v; n *= v; }
    size_t es = t.code == 1 || t.code == 6 ? 4 : t.code == 7 ? 8 : 1; t.data.resize(n * es); f.read(t.data.data(), t.data.size()); out.push_back(t); }
  return out;
}
static void write(FILE* f, const std::string& name, int code, const std::vector<int64_t>& shape, const void* data, size_t bytes) {
  uint32_t nl = name.size(), nd = shape.size(); fwrite(&nl, 4, 1, f); fwrite(name.data(), 1, nl, f); fwrite(&code, 4, 1, f); fwrite(&nd, 4, 1, f);
  for (auto d : shape) { uint64_t v = d; fwrite(&v, 8, 1, f); } fwrite(data, 1, bytes, f);
}
int main(int argc, char** argv) {
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "dump");
  Ort::SessionOptions so; so.SetIntraOpNumThreads(getenv("ORT_THREADS") ? atoi(getenv("ORT_THREADS")) : 1);
  int lvl = argc > 4 ? atoi(argv[4]) : 0;
  so.SetGraphOptimizationLevel(lvl == 99 ? ORT_ENABLE_ALL : lvl == 2 ? ORT_ENABLE_EXTENDED : lvl == 1 ? ORT_ENABLE_BASIC : ORT_DISABLE_ALL);
  if (const char* o = getenv("ORT_OPTIMIZED_OUT")) so.SetOptimizedModelFilePath(o);
  Ort::Session sess(env, argv[1], so);
  auto ins = read(argv[2]);
  Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<Ort::Value> vals; std::vector<std::string> inames; std::vector<const char*> inp;
  auto onnx_type = [](int c) { return c == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : c == 7 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : c == 6 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : c == 9 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL : c == 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8; };
  for (auto& t : ins) { inames.push_back(t.name.substr(4));
    vals.push_back(Ort::Value::CreateTensor(mi, t.data.data(), t.data.size(), t.shape.data(), t.shape.size(), onnx_type(t.code))); }
  for (auto& n : inames) inp.push_back(n.c_str());
  Ort::AllocatorWithDefaultOptions alloc; std::vector<std::string> onames; std::vector<const char*> outp;
  for (size_t i = 0; i < sess.GetOutputCount(); i++) onames.push_back(sess.GetOutputNameAllocated(i, alloc).get());
  for (auto& n : onames) outp.push_back(n.c_str());
  auto outs = sess.Run(Ort::RunOptions{nullptr}, inp.data(), vals.data(), vals.size(), outp.data(), outp.size());
  FILE* f = fopen(argv[3], "wb");
  for (auto& t : ins) write(f, t.name, t.code, t.shape, t.data.data(), t.data.size());
  for (size_t i = 0; i < outs.size(); i++) {
    auto info = outs[i].GetTensorTypeAndShapeInfo(); auto shape = info.GetShape(); size_t n = info.GetElementCount();
    int et = info.GetElementType(); int code; size_t es;
    switch (et) { case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: code = 1; es = 4; break; case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: code = 7; es = 8; break;
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: code = 6; es = 4; break; case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: code = 9; es = 1; break;
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: code = 2; es = 1; break; case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: code = 3; es = 1; break; default: continue; }
    write(f, onames[i], code, shape, outs[i].GetTensorRawData(), n * es);
  }
  fclose(f); printf("%zu values dumped (arm64 onnxruntime %s)\n", outs.size(), Ort::GetVersionString().c_str());
}
