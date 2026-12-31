#include "layout.h"

#include "encoder.h"
#include "error.h"

namespace maai_vap {
namespace {

const Storage f32 = float32_storage();

std::vector<TensorSpec> tensors(const ModelFile & m) {
    check_model_keys(m, "turn_taking", "checked");
    auto size = m.one_of("maai-vap.size", {"small", "medium", "medium+", "large"});
    auto require = [&](bool ok, const char * key) {
        if (!ok) throw Error(Fault::File, m.path() + ": invalid " + key + " for MaAI VAP " + size + "; " + m.remedy());
    };
    require(m.size("speech.sample_rate") == 16000 && m.size("maai-vap.frame_samples") == 1280, "audio frame");
    require(m.i32_array("maai-vap.bin_frames") == std::vector<int32_t>{3, 6, 9, 12}, "bin_frames");
    require(m.u32("maai-vap.input_delay_samples") == (size == "small" ? 0u : 80u), "input_delay_samples");
    const int d = m.size("maai-vap.dim"), heads = m.size("maai-vap.heads");
    const int ch = m.size("maai-vap.ch_layers"), cross = m.size("maai-vap.cross_layers");
    require(d <= 1024 && heads <= 16 && d == heads * 64, "attention dimensions");
    require(ch <= 4 && cross <= 8 && m.size("maai-vap.window") == 375, "transformer configuration");
    const auto head = m.one_of("maai-vap.head", {"vap", "nod_timing", "nod", "nod_para", "bc_type"});
    require(size != "large" || head == "vap", "head");
    std::vector<TensorSpec> t;
    if (size == "small") cpc_tensors(m, t);
    if (size == "medium" || size == "medium+") mimi_tensors(m, t);
    if (size == "medium+") nemotron_tensors(m, t);
    if (size == "large") voxtral_tensors(m, t);
    t.push_back({"alibi", {heads}, f32});
    auto norm = [&](const std::string & p) {
        add_block(t, p, {{".weight", {d}, f32}, {".bias", {d}, f32}});
    };
    auto attention = [&](const std::string & p) {
        for (auto name : {"key", "query", "value", "proj"}) t.push_back({p + "." + name + ".weight", {d, d}, f32});
    };
    auto trunk = [&](const std::string & channel, const std::string & stereo, int cross_layers) {
        for (int i = 0; i < ch + cross_layers; ++i) {
            std::string p = i < ch ? channel + ".layers." + std::to_string(i) : stereo + ".layers." + std::to_string(i - ch);
            attention(p + ".mha");
            norm(p + ".ln_self_attn");
            norm(p + ".ln_ffnetwork");
            add_block(t, p, {{".ffnetwork.0.weight", {d, 3 * d}, f32}, {".ffnetwork.3.weight", {3 * d, d}, f32}});
            if (i >= ch) {
                attention(p + ".mha_cross");
                norm(p + ".ln_src_attn");
                norm(p + ".ln_src_kv");
            }
        }
        norm(stereo + ".combinator.ln");
        add_block(t, stereo + ".combinator.", {{"h0_a.weight", {d, d}, f32}, {"h0_b.weight", {d, d}, f32}});
    };
    auto linear = [&](const std::string & p, int in, int out) {
        add_block(t, p, {{"weight", {in, out}, f32}, {"bias", {out}, f32}});
    };
    trunk("ar_channel", "ar", cross);
    if (head == "vap") {
        linear("va_classifier.", d, 1);
        linear("vap_head.", d, 256);
    }
    if (head == "nod_timing" || head == "nod" || head == "nod_para") linear("nod_head.", d, head == "nod" ? 4 : 1);
    if (head == "nod_timing" || head == "nod" || head == "bc_type") linear("bc_head.", d, 1);
    if (head == "bc_type") {
        // The frame holds MaAI's eight clusters and 48-dimensional embedding.
        const int hidden = m.size("maai-vap.bc_type.head_hidden");
        require(m.size("maai-vap.bc_type.clusters") == 8 && m.size("maai-vap.bc_type.emb_dim") == 48 && hidden <= 1024, "bc_type");
        linear("bc_detect_head.", d, 1);
        for (auto [name, out] : {std::pair{"bc_cluster_head.", 8}, {"bc_emb_head.", 48}}) {
            add_block(t, name, {{"0.weight", {3 * d}, f32}, {"0.bias", {3 * d}, f32}});
            linear(std::string(name) + "1.", 3 * d, hidden);
            linear(std::string(name) + "4.", hidden, out);
        }
    }
    if (head == "nod_para") {
        const int task = m.size("maai-vap.nod_para.task_layers"), hidden = m.size("maai-vap.nod_para.head_hidden");
        require(task <= 8 && hidden <= 1024, "nod_para");
        for (auto key : {"range_mean", "range_std", "speed_mean", "speed_std"}) m.f32(std::string("maai-vap.nod_para.") + key);
        trunk("ar_channel_p", "task", task);
        for (auto [name, out] : {std::pair{"cnt_head.", 3}, {"rng_head.", 1}, {"spd_head.", 1}, {"swg_head.", 1}}) {
            linear(std::string(name) + "0.", d, hidden);
            linear(std::string(name) + "3.", hidden, out);
        }
    }
    return t;
}

/** Layout 2 names the heads on the trunk, which before it were MaAI VAP's. */
void upgrade(ModelFile & m) {
    m.upgrade_str("maai-vap.head", "vap");
}

}  // namespace

const Layout layout = {"maai-vap", 2, "convert the checkpoint again with reference/maai-vap/convert.py", tensors, upgrade};

}  // namespace maai_vap
