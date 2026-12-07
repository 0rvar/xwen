// Render a chat template through llama.cpp's own Jinja engine (common/jinja),
// with no model and no server: the template is a file, the variables are JSON.
//
//   llama-jinja-render <template.jinja> < contexts.json > results.json
//
// stdin is a JSON array of contexts, each the object of template variables for
// one render (`messages`, `tools`, `add_generation_prompt`, `enable_thinking`,
// ...). stdout is a JSON array of the same length: `{"ok": "<rendered>"}`, or
// `{"error": "<message>"}` when the template raised or the engine refused it.
//
// This is the template alone. `llama-server /apply-template` renders through
// the server's message normalization first (it rewrites roles, fills tool
// descriptions, parses call arguments) and needs a loadable model; a template
// whose checkpoint is not on disk, and the branches a server never reaches
// (`raise_exception`), are graded here instead.
//
// Built by the script that uses it, against a llama.cpp build tree:
//
//   clang++ -std=c++17 -O2 -o $BIN/llama-jinja-render scripts/llama-jinja-render.cpp \
//     -I $REPO/common -I $REPO/vendor -L $BIN -lllama-common -Wl,-rpath,@loader_path

#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>

#include "json.h"

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"

using json = common_json;

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <template.jinja> < contexts.json\n";
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) {
        std::cerr << "cannot read " << argv[1] << "\n";
        return 2;
    }
    const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());

    json contexts;
    try {
        contexts = json::parse(input);
    } catch (const std::exception & e) {
        std::cerr << "stdin is not JSON: " << e.what() << "\n";
        return 2;
    }

    const auto program = jinja::parse_from_tokens(jinja::lexer().tokenize(source));
    json results = json::array();
    for (size_t i = 0; i < contexts.size(); ++i) {
        json result = json::object();
        try {
            jinja::context ctx(source);
            jinja::global_from_json(ctx, contexts[i], true);
            const auto rendered = jinja::runtime::gather_string_parts(jinja::runtime(ctx).execute(program));
            result["ok"] = rendered->as_string().str();
        } catch (const std::exception & e) {
            result["error"] = std::string(e.what());
        }
        results.push_back(result);
    }
    std::cout << results.dump() << "\n";
    return 0;
}
