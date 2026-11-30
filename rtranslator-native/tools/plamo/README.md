# PLaMo reference tools (llama.cpp f5e6915c2, as vendored by MagiTranslator)

- `CMakeLists.txt` + `tc.cmake`: cross-builds the vendored llama.cpp for arm64 with the app's flags
  (armv8.6-a+dotprod+i8mm+fp16, clang like the NDK), plus `plamo_cli` and `dump`. Run under
  `qemu-aarch64 -cpu cortex-a710` (i8mm, fp16; the Pixel 10's Tensor G5 has both).
- `dump.cpp`: runs one prompt with the engine's context settings (n_ubatch 512, unified KV, swa_full,
  F16 KV cache, flash attention auto) and writes every intermediate tensor of the prompt pass
  (name, type, ne, nb, data) plus the greedy tokens.
- `tok.cpp` (host build): llama_tokenize(add_special, parse_special) per line, the reference of
  `src/plamo/tokenizer.rs` (6012 lines identical: eval sentences, PFML prompts, edge cases).
