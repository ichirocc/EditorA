// Reference tokenizer dump: one input line per output line of token ids (parse_special = true, add BOS as llama does).
#include "llama.h"
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    const llama_vocab *v = llama_model_get_vocab(m);
    std::string line;
    while (std::getline(std::cin, line)) {
        // literal \n in the test file stands for a newline
        std::string t; for (size_t i = 0; i < line.size(); i++) { if (line[i] == '\\' && i + 1 < line.size() && line[i+1] == 'n') { t += '\n'; i++; } else t += line[i]; }
        std::vector<llama_token> ids(t.size() * 4 + 16);
        int n = llama_tokenize(v, t.c_str(), (int) t.size(), ids.data(), (int) ids.size(), true, true);
        for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
    }
    return 0;
}
