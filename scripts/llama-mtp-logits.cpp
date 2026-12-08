// llama-mtp-logits — dump what llama.cpp's MTP draft head computes for a prompt.
//
// The oracle for xwen's draft heads. It runs the target over the ids with its
// nextn hidden rows exposed, then drives the MTP context the way
// common/speculative.cpp's draft-mtp driver does: the head's row for position p
// is built from (token_p, target hidden at p - 1), position 0 taking zeros, and a
// chain continues from a row by feeding the head's own argmax and its own hidden
// one position further on. No shipped binary writes any of this out.
//
// Both inputs of the head are dumped beside its outputs, so a comparison can
// grade the head alone (feed it these hiddens) or the pipeline (feed it xwen's).
//
// Outputs, given --out <prefix>:
//   <prefix>.h.f32        target nextn hidden, [n_tokens, n_embd_out] f32
//   <prefix>.mtp.f32      head logits of the row at every position,
//                         [n_tokens, n_vocab] f32; row p predicts token p + 1
//   <prefix>.mtp_h.f32    head nextn hidden of the same rows, [n_tokens, n_embd_out]
//   <prefix>.mtp2.f32     head logits of the SECOND chain step from every position,
//                         [n_tokens, n_vocab] f32 (only with --depth >= 2)
//   <prefix>.json         shapes, the target's argmax and top-2 margin per position,
//                         and each chain's ids with the top token's probability over
//                         the full vocabulary and renormalized over the top 10
//
// Build: see scripts/build-llamacpp.sh, which owns the exact compile line.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const std::string & msg) {
    fprintf(stderr, "llama-mtp-logits: error: %s\n", msg.c_str());
    exit(1);
}

void log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

std::string arg_after(int argc, char ** argv, int & i, const char * name) {
    if (i + 1 >= argc) {
        die(std::string("missing value for ") + name);
    }
    return argv[++i];
}

const char * kUsage =
    "usage: llama-mtp-logits --model <target gguf> --mtp <sidecar gguf> --ids <file> --out <prefix>\n"
    "                        [--depth N] [--n-gpu-layers N] [--batch N] [--threads N]\n"
    "\n"
    "  --ids           file of whitespace-separated token ids (no BOS is added)\n"
    "  --depth         chain steps per position, the row itself being step 1 (default 4)\n"
    "  --n-gpu-layers  layers offloaded to the GPU, both models (default 0 = CPU only)\n"
    "  --batch         cap on the target's n_batch/n_ubatch (default 512)\n"
    "  --threads       CPU threads (default 8)\n";

struct Top {
    int   id;
    float p_full;  // softmax over the whole vocabulary
    float p_top10; // renormalized over the ten largest, llama.cpp's draft p_min
    float margin;  // top logit minus the second
};

Top top_of(const float * row, int n_vocab) {
    std::vector<int> order(n_vocab);
    for (int i = 0; i < n_vocab; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                      [&](int a, int b) { return row[a] > row[b]; });
    const float mx = row[order[0]];
    double z = 0.0;
    for (int i = 0; i < n_vocab; i++) z += std::exp((double) (row[i] - mx));
    double z10 = 0.0;
    for (int k = 0; k < 10; k++) z10 += std::exp((double) (row[order[k]] - mx));
    return { order[0], (float) (1.0 / z), (float) (1.0 / z10), mx - row[order[1]] };
}

void write_rows(FILE * f, const float * data, size_t n, const std::string & what) {
    if (fwrite(data, sizeof(float), n, f) != n) die("short write to " + what);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path, mtp_path, ids_path, out_prefix;
    int depth = 4, n_gpu_layers = 0, batch_cap = 512, n_threads = 8;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { fputs(kUsage, stdout); return 0; }
        else if (a == "--model") model_path = arg_after(argc, argv, i, "--model");
        else if (a == "--mtp")   mtp_path   = arg_after(argc, argv, i, "--mtp");
        else if (a == "--ids")   ids_path   = arg_after(argc, argv, i, "--ids");
        else if (a == "--out")   out_prefix = arg_after(argc, argv, i, "--out");
        else if (a == "--depth") depth = atoi(arg_after(argc, argv, i, "--depth").c_str());
        else if (a == "--n-gpu-layers" || a == "-ngl") n_gpu_layers = atoi(arg_after(argc, argv, i, "--n-gpu-layers").c_str());
        else if (a == "--batch")   batch_cap = atoi(arg_after(argc, argv, i, "--batch").c_str());
        else if (a == "--threads") n_threads = atoi(arg_after(argc, argv, i, "--threads").c_str());
        else { fputs(kUsage, stderr); die("unknown argument: " + a); }
    }
    if (model_path.empty() || mtp_path.empty() || ids_path.empty() || out_prefix.empty()) {
        fputs(kUsage, stderr);
        die("--model, --mtp, --ids and --out are all required");
    }
    if (depth < 1) die("--depth must be at least 1");

    std::vector<llama_token> ids;
    {
        FILE * f = fopen(ids_path.c_str(), "rb");
        if (!f) die("cannot open ids file: " + ids_path);
        long long v;
        while (fscanf(f, "%lld", &v) == 1) ids.push_back((llama_token) v);
        int c;
        while ((c = fgetc(f)) != EOF) {
            if (!isspace(c)) die("ids file contains non-numeric data: " + ids_path);
        }
        fclose(f);
    }
    if (ids.empty()) die("ids file is empty: " + ids_path);
    const int n_tokens = (int) ids.size();

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    // --- the target, with its nextn hidden exposed at every row.
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) die("cannot load the target: " + model_path);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_h     = llama_model_n_embd_out(model);
    for (int i = 0; i < n_tokens; i++) {
        if (ids[i] < 0 || ids[i] >= n_vocab) die("token id out of range at position " + std::to_string(i));
    }

    const int n_ubatch = std::min(n_tokens, batch_cap);
    const int n_ctx    = ((n_tokens + depth + 255) / 256) * 256;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = n_ubatch;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = 1;
    cparams.n_outputs_max   = n_ubatch;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.no_perf         = true;

    llama_context * ctx_tgt = llama_init_from_model(model, cparams);
    if (!ctx_tgt) die("cannot create the target context");
    llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);

    std::vector<float> h_tgt((size_t) n_tokens * n_h);
    std::vector<Top>   tgt_top(n_tokens);
    {
        llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
        for (int start = 0; start < n_tokens; start += n_ubatch) {
            const int m = std::min(n_ubatch, n_tokens - start);
            batch.n_tokens = m;
            for (int i = 0; i < m; i++) {
                batch.token[i]     = ids[start + i];
                batch.pos[i]       = start + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = 1;
            }
            if (llama_decode(ctx_tgt, batch) != 0) die("the target decode failed at " + std::to_string(start));
            const float * h = llama_get_embeddings_nextn(ctx_tgt);
            if (!h) die("the target produced no nextn hidden");
            memcpy(h_tgt.data() + (size_t) start * n_h, h, (size_t) m * n_h * sizeof(float));
            for (int i = 0; i < m; i++) {
                const float * row = llama_get_logits_ith(ctx_tgt, i);
                if (!row) die("the target produced no logits row");
                tgt_top[start + i] = top_of(row, n_vocab);
            }
        }
        llama_batch_free(batch);
    }
    {
        FILE * f = fopen((out_prefix + ".h.f32").c_str(), "wb");
        if (!f) die("cannot open " + out_prefix + ".h.f32");
        write_rows(f, h_tgt.data(), h_tgt.size(), ".h.f32");
        fclose(f);
    }

    // --- the head, as common_speculative_init_result builds it for a sidecar.
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = n_gpu_layers;
    mparams_dft.load_mtp     = true;
    llama_model * model_dft = llama_model_load_from_file(mtp_path.c_str(), mparams_dft);
    if (!model_dft) die("cannot load the sidecar: " + mtp_path);
    if (llama_model_n_embd_out(model_dft) != n_h) die("the sidecar's hidden row width is not the target's");
    if (llama_vocab_n_tokens(llama_model_get_vocab(model_dft)) != n_vocab) die("the sidecar's vocabulary is not the target's");

    llama_context_params cparams_dft = cparams;
    cparams_dft.ctx_type      = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq      = 0;
    cparams_dft.ctx_other     = ctx_tgt;
    cparams_dft.n_batch       = 16;
    cparams_dft.n_ubatch      = 16;
    cparams_dft.n_outputs_max = 16;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cparams_dft);
    if (!ctx_dft) die("cannot create the MTP context");
    llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

    FILE * f_mtp   = fopen((out_prefix + ".mtp.f32").c_str(), "wb");
    FILE * f_mtp_h = fopen((out_prefix + ".mtp_h.f32").c_str(), "wb");
    FILE * f_mtp2  = depth >= 2 ? fopen((out_prefix + ".mtp2.f32").c_str(), "wb") : nullptr;
    if (!f_mtp || !f_mtp_h || (depth >= 2 && !f_mtp2)) die("cannot open the head outputs under " + out_prefix);

    llama_batch_ext * bx = llama_batch_ext_init(ctx_dft);
    llama_memory_t mem   = llama_get_memory(ctx_dft);

    const std::vector<float> zeros((size_t) n_h, 0.0f);
    std::vector<float> h_prev((size_t) n_h);
    std::vector<std::vector<Top>> chains(n_tokens);

    auto step = [&](llama_token id, llama_pos pos, const float * h) -> int32_t {
        llama_batch_ext_clear(bx);
        const int32_t idx = llama_batch_ext_add_token(bx, 0, id);
        if (idx < 0) die("cannot add a row to the head batch");
        if (!llama_batch_ext_set_pos(bx, idx, &pos)) die("cannot set the row position");
        if (!llama_batch_ext_set_embd_state(bx, idx, { h, 1, (size_t) n_h })) die("the MTP context took no state row");
        if (!llama_batch_ext_set_output_logits(bx, idx, true)) die("cannot flag the row as an output");
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bx) != 0) die("the head decode failed at " + std::to_string(pos));
        return idx;
    };

    for (int p = 0; p < n_tokens; p++) {
        // The committed row: token p with the target's hidden one position back.
        const float * h_in = p == 0 ? zeros.data() : h_tgt.data() + (size_t) (p - 1) * n_h;
        int32_t idx = step(ids[p], p, h_in);

        const float * row = llama_get_logits_ith(ctx_dft, idx);
        const float * h   = llama_get_embeddings_nextn_ith(ctx_dft, idx);
        if (!row || !h) die("the head produced no output at " + std::to_string(p));
        write_rows(f_mtp, row, (size_t) n_vocab, ".mtp.f32");
        write_rows(f_mtp_h, h, (size_t) n_h, ".mtp_h.f32");
        chains[p].push_back(top_of(row, n_vocab));
        memcpy(h_prev.data(), h, (size_t) n_h * sizeof(float));

        // The chain past it: the head's own argmax and its own hidden, one position on.
        for (int k = 2; k <= depth; k++) {
            idx = step(chains[p].back().id, p + k - 1, h_prev.data());
            row = llama_get_logits_ith(ctx_dft, idx);
            h   = llama_get_embeddings_nextn_ith(ctx_dft, idx);
            if (!row || !h) die("the head produced no chain output at " + std::to_string(p));
            if (k == 2) write_rows(f_mtp2, row, (size_t) n_vocab, ".mtp2.f32");
            chains[p].push_back(top_of(row, n_vocab));
            memcpy(h_prev.data(), h, (size_t) n_h * sizeof(float));
        }
        if (depth >= 2 && !llama_memory_seq_rm(mem, 0, p + 1, -1)) die("cannot drop the chain rows at " + std::to_string(p));
    }

    fclose(f_mtp);
    fclose(f_mtp_h);
    if (f_mtp2) fclose(f_mtp2);

    {
        FILE * f = fopen((out_prefix + ".json").c_str(), "wb");
        if (!f) die("cannot open " + out_prefix + ".json");
        fprintf(f, "{\n  \"n_tokens\": %d,\n  \"n_vocab\": %d,\n  \"n_embd_out\": %d,\n  \"depth\": %d,\n",
                n_tokens, n_vocab, n_h, depth);
        fprintf(f, "  \"n_gpu_layers\": %d,\n  \"positions\": [\n", n_gpu_layers);
        for (int p = 0; p < n_tokens; p++) {
            fprintf(f, "    {\"id\": %d, \"target\": {\"id\": %d, \"p\": %.6f, \"margin\": %.4f}, \"chain\": [",
                    ids[p], tgt_top[p].id, tgt_top[p].p_full, tgt_top[p].margin);
            for (size_t k = 0; k < chains[p].size(); k++) {
                const Top & t = chains[p][k];
                fprintf(f, "%s{\"id\": %d, \"p\": %.6f, \"p_top10\": %.6f, \"margin\": %.4f}",
                        k ? ", " : "", t.id, t.p_full, t.p_top10, t.margin);
            }
            fprintf(f, "]}%s\n", p + 1 < n_tokens ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
    }

    llama_batch_ext_free(bx);
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    llama_free(ctx_tgt);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
