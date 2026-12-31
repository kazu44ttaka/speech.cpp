#include "predictor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "error.h"
#include "graph.h"

namespace maai_vap {
namespace {

using T = ggml_tensor *;

Prediction empty() {
    Prediction p;
    float * all = reinterpret_cast<float *>(&p);
    std::fill(all, all + sizeof(p) / sizeof(float), std::nanf(""));
    return p;
}

void finite(const std::vector<float> & values) {
    for (float x : values) {
        if (!std::isfinite(x)) throw Error(Fault::Device, "MaAI VAP produced non-finite probabilities; check the weights and input levels");
    }
}

Prediction probabilities(const std::vector<float> & vad, const std::vector<float> & states) {
    Prediction p = empty();
    // Bit 4s + b of a class is speaker s's activity in bin b, with the first bin in the least significant bit.
    for (int s = 0; s < 2; ++s) {
        p.vad[s] = vad[s];
        for (int b = 0; b < 4; ++b) {
            p.bins[s][b] = 0;
            for (int i = 0; i < 256; ++i) {
                if (i & (1 << (4 * s + b))) p.bins[s][b] += states[i];
            }
        }
        p.now[s] = p.bins[s][0] + p.bins[s][1];
        p.future[s] = p.bins[s][2] + p.bins[s][3];
    }
    for (auto * pair : {p.now, p.future}) {
        const float sum = pair[0] + pair[1] + 1e-5f;
        pair[0] /= sum;
        pair[1] /= sum;
    }
    // MaAI's end of turn: alone[s] sums over the last two bins the probability that s speaks while the other is
    // silent, and a speaker's turn ends with the other's share.
    float alone[2] = {};
    for (int i = 0; i < 256; ++i) {
        for (int b = 2; b < 4; ++b) {
            const bool a = i & (1 << b), c = i & (1 << (4 + b));
            if (a != c) alone[a ? 0 : 1] += states[i];
        }
    }
    p.eot[0] = alone[1] / (alone[0] + alone[1] + 1e-5f);
    p.eot[1] = alone[0] / (alone[0] + alone[1] + 1e-5f);
    finite({p.now[0], p.future[0], p.vad[0], p.vad[1], p.eot[0]});
    return p;
}


/**
 * Refuses to run `other` on the encoders of `first` unless they are of one size, on one device, and every tensor the
 * encoders share has the same type, shape and values. The values are compared at each end of each tensor, to within
 * 1e-6 of their size for F32, which admits the Nemotron window that two conversions computed 6e-8 apart.
 */
void check_shared(const ModelFile & first, ggml_backend_t device, const ModelFile & other, ggml_backend_t other_device) {
    auto refuse = [&](const std::string & why) {
        throw Error(Fault::InvalidArgument, other.str("general.name") + " cannot share the encoders of " + first.str("general.name") +
                                                ": " + why + "; run it in a stream of its own");
    };
    const std::string size = first.str("maai-vap.size");
    if (other.str("maai-vap.size") != size) refuse("it is of size " + other.str("maai-vap.size") + ", not " + size);
    if (size == "large") refuse("large models run one to a stream");
    if (ggml_backend_get_device(device) != ggml_backend_get_device(other_device)) refuse("it is on another device");
    for (int64_t i = 0; i < first.tensor_count(); ++i) {
        const std::string name = first.tensor_name(i);
        if (!shared_weight(first, name)) continue;
        T x = first.tensor(name), y = other.tensor(name);
        // A model loaded on another's weights holds the very same tensors.
        if (x == y) continue;
        if (x->type != y->type || !ggml_are_same_shape(x, y)) refuse("its " + name + " differs in type or shape");
        const size_t n = ggml_nbytes(x), span = std::min<size_t>(n, 4096);
        for (size_t offset : {size_t(0), n - span}) {
            std::vector<uint8_t> p(span), q(span);
            ggml_backend_tensor_get(x, p.data(), offset, span);
            ggml_backend_tensor_get(y, q.data(), offset, span);
            bool same = p == q;
            if (!same && x->type == GGML_TYPE_F32) {
                same = true;
                for (size_t j = 0; j + 4 <= span; j += 4) {
                    float u, v;
                    std::memcpy(&u, p.data() + j, 4);
                    std::memcpy(&v, q.data() + j, 4);
                    same &= std::fabs(u - v) <= 1e-6f * std::max(1.0f, std::fabs(u));
                }
            }
            if (!same) refuse("its " + name + " differs");
        }
    }
}

}  // namespace

bool shared_weight(const ModelFile & m, const std::string & name) {
    // Each checkpoint mixes and projects the encoders' outputs, and downsamples CPC's, with weights of its own.
    if (name.rfind("layer_logits.", 0) == 0 || name.rfind("proj.", 0) == 0 || name.rfind("cpc.downsample.", 0) == 0) return false;
    const std::string size = m.str("maai-vap.size");
    std::vector<TensorSpec> specs;
    if (size == "small") cpc_tensors(m, specs);
    if (size == "medium" || size == "medium+") mimi_tensors(m, specs);
    if (size == "medium+") nemotron_tensors(m, specs);
    return std::any_of(specs.begin(), specs.end(), [&](const TensorSpec & s) { return s.name == name; });
}

struct Predictor::Trunk {
    const ModelFile & m;
    ggml_backend_t backend;
    std::string head;
    int d, heads, ch, cross, task, window, slot = 0, rows = 0;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator;
    std::vector<T> keys, values;

    Trunk(const ModelFile & file, ggml_backend_t device)
        : m(file), backend(device), head(m.str("maai-vap.head")), d(m.size("maai-vap.dim")), heads(m.size("maai-vap.heads")),
          ch(m.size("maai-vap.ch_layers")), cross(m.size("maai-vap.cross_layers")),
          task(head == "nod_para" ? (int) m.size("maai-vap.nod_para.task_layers") : 0), window(m.size("maai-vap.window")),
          ctx(ggml_init({ggml_tensor_overhead() * 2 * caches(), nullptr, true}), ggml_free),
          allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
        if (!ctx || !allocator) throw Error(Fault::OutOfMemory, "cannot create the VAP attention graph");
        for (int i = 0; i < caches(); ++i) {
            keys.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d / heads, window, heads * 2));
            values.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, window, d / heads, heads * 2));
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) throw Error(Fault::OutOfMemory, "cannot allocate the VAP attention history");
    }

    /** The attention layers that keep a history: self-attention in every layer and cross-attention in the stereo ones. */
    int caches() const {
        return ch + 2 * cross + (task ? ch + 2 * task : 0);
    }

    T norm(ggml_context * c, T x, const std::string & p) {
        return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), m.tensor(p + ".weight")), m.tensor(p + ".bias"));
    }

    T linear(ggml_context * c, T x, const std::string & p) {
        return ggml_add(c, mul_mat(c, m.tensor(p + "weight"), x), m.tensor(p + "bias"));
    }

    T attend(Graph & g, T x, T source, const std::string & p, int layer, T bias) {
        auto * c = g.ctx();
        const int h = d / heads, count = 2 * heads;
        auto project = [&](T input, const char * name) {
            return ggml_reshape_3d(c, mul_mat(c, m.tensor(p + name), input), h, 1, count);
        };
        T q = project(x, ".query.weight");
        T k = project(source, ".key.weight");
        T v = project(source, ".value.weight");
        T kc = keys[layer], vc = values[layer];
        g.copy(k, ggml_view_3d(c, kc, h, 1, count, kc->nb[1], kc->nb[2], slot * kc->nb[1]));
        g.copy(ggml_reshape_3d(c, v, 1, h, count), ggml_view_3d(c, vc, 1, h, count, vc->nb[1], vc->nb[2], slot * vc->nb[0]));
        T scores = mul_mat(c, ggml_view_3d(c, kc, h, rows, count, kc->nb[1], kc->nb[2], 0), q);
        // MaAI scales the dot product by the full channel width, before adding the positional bias.
        scores = ggml_soft_max(c, ggml_add(c, ggml_scale(c, scores, 1.0f / std::sqrt((float) d)), bias));
        T out = mul_mat(c, ggml_view_3d(c, vc, rows, h, count, vc->nb[1], vc->nb[2], 0), scores);
        return mul_mat(c, m.tensor(p + ".proj.weight"), ggml_reshape_2d(c, out, d, 2));
    }

    /** Runs both speakers through a channel transformer and its stereo layers, which MaAI names `channel` and `stereo`. */
    T stack(Graph & g, T x, const std::string & channel, const std::string & stereo, int stereo_layers, int & layer, T bias) {
        auto * c = g.ctx();
        for (int i = 0; i < ch + stereo_layers; ++i) {
            std::string p = i < ch ? channel + ".layers." + std::to_string(i) : stereo + ".layers." + std::to_string(i - ch);
            T previous = x;
            T y = norm(c, x, p + ".ln_self_attn");
            x = ggml_add(c, x, attend(g, y, y, p + ".mha", layer++, bias));
            if (i >= ch) {
                T source = ggml_concat(c, ggml_view_1d(c, previous, d, previous->nb[1]), ggml_view_1d(c, previous, d, 0), 1);
                y = norm(c, x, p + ".ln_src_attn");
                x = ggml_add(c, x, attend(g, y, norm(c, source, p + ".ln_src_kv"), p + ".mha_cross", layer++, bias));
            }
            y = norm(c, x, p + ".ln_ffnetwork");
            y = ggml_gelu_erf(c, mul_mat(c, m.tensor(p + ".ffnetwork.0.weight"), y));
            x = ggml_add(c, x, mul_mat(c, m.tensor(p + ".ffnetwork.3.weight"), y));
        }
        return x;
    }

    /** MaAI's combinator of the two speakers' outputs of a stereo stack. */
    T combine(ggml_context * c, T x, const std::string & stereo) {
        auto side = [&](const char * name, int channel) {
            T y = mul_mat(c, m.tensor(stereo + ".combinator." + name), ggml_view_1d(c, x, d, channel * x->nb[1]));
            return ggml_gelu_erf(c, norm(c, y, stereo + ".combinator.ln"));
        };
        return ggml_add(c, side("h0_a.weight", 0), side("h0_b.weight", 1));
    }

    /** MaAI's two-layer heads of nod_para: a linear layer, GELU and another linear layer. */
    T mlp(ggml_context * c, T x, const std::string & p) {
        return linear(c, ggml_gelu_erf(c, linear(c, x, p + "0.")), p + "3.");
    }

    Prediction run(const std::vector<float> & encoded, std::vector<float> * logits) {
        Graph g(8192);
        auto * c = g.ctx();
        rows = std::min(window, rows + 1);
        // The oldest position moves around the ring. Keys and values stay in place, only their ALiBi positions move.
        std::vector<float> pos(rows);
        for (int i = 0; i < rows; ++i) pos[i] = (i + rows - 1 - slot) % rows;
        T bias = mul_mat(c, g.input(pos, 1, rows), ggml_reshape_2d(c, m.tensor("alibi"), 1, heads));
        bias = ggml_reshape_3d(c, bias, rows, 1, heads);
        T input = g.input(encoded, d, 2);
        int layer = 0;
        T x = stack(g, input, "ar_channel", "ar", cross, layer, bias);
        T both = combine(c, x, "ar");
        Prediction p = empty();
        if (head == "vap") {
            T vad = ggml_sigmoid(c, linear(c, x, "va_classifier."));
            T z = linear(c, both, "vap_head.");
            T states = ggml_soft_max(c, z);
            g.output(vad);
            if (logits) g.output(z);
            g.output(states);
            g.compute(backend, allocator.get());
            if (logits) *logits = Graph::read(z);
            p = probabilities(Graph::read(vad), Graph::read(states));
        } else {
            T nod = nullptr, bc = nullptr, repetitions = nullptr, range = nullptr, speed = nullptr, swing = nullptr;
            T detect = nullptr, clusters = nullptr, embedding = nullptr;
            if (head != "bc_type") {
                nod = linear(c, both, "nod_head.");
                g.output(nod = head == "nod" ? ggml_soft_max(c, nod) : ggml_sigmoid(c, nod));
            }
            if (head != "nod_para") g.output(bc = ggml_sigmoid(c, linear(c, both, "bc_head.")));
            if (head == "bc_type") {
                g.output(detect = ggml_sigmoid(c, linear(c, both, "bc_detect_head.")));
                // The type heads read the combined output beside both speakers' outputs of the trunk.
                T features = ggml_concat(c, ggml_concat(c, both, ggml_view_2d(c, x, d, 1, x->nb[1], 0), 0),
                                         ggml_view_2d(c, x, d, 1, x->nb[1], x->nb[1]), 0);
                auto head_mlp = [&](const std::string & p) {
                    T y = norm(c, features, p + "0");
                    return linear(c, ggml_gelu_erf(c, linear(c, y, p + "1.")), p + "4.");
                };
                g.output(clusters = ggml_soft_max(c, head_mlp("bc_cluster_head.")));
                // MaAI normalizes the embedding to unit length.
                g.output(embedding = ggml_l2_norm(c, head_mlp("bc_emb_head."), 1e-12f));
            }
            if (head == "nod_para") {
                // The parameters come from a second trunk of their own on the same features.
                T y = combine(c, stack(g, input, "ar_channel_p", "task", task, layer, bias), "task");
                g.output(repetitions = ggml_soft_max(c, mlp(c, y, "cnt_head.")));
                g.output(range = mlp(c, y, "rng_head."));
                g.output(speed = mlp(c, y, "spd_head."));
                g.output(swing = ggml_sigmoid(c, mlp(c, y, "swg_head.")));
            }
            g.compute(backend, allocator.get());
            std::vector<float> got;
            if (nod) {
                const auto n = Graph::read(nod);
                got = n;
                if (head == "nod") {
                    p.nod_short = n[1], p.nod_long = n[2], p.nod_long_p = n[3];
                } else {
                    p.nod = n[0];
                }
            }
            if (bc) got.push_back(p.bc = Graph::read(bc)[0]);
            if (head == "nod_para") {
                const auto r = Graph::read(repetitions);
                std::copy(r.begin(), r.end(), p.repetitions);
                // The heads predict range and speed standardized over the annotation.
                p.range = Graph::read(range)[0] * m.f32("maai-vap.nod_para.range_std") + m.f32("maai-vap.nod_para.range_mean");
                p.speed = Graph::read(speed)[0] * m.f32("maai-vap.nod_para.speed_std") + m.f32("maai-vap.nod_para.speed_mean");
                p.swing_up = Graph::read(swing)[0];
                got.insert(got.end(), {p.repetitions[0], p.range, p.speed, p.swing_up});
            }
            if (head == "bc_type") {
                got.push_back(p.bc_detect = Graph::read(detect)[0]);
                const auto k = Graph::read(clusters), e = Graph::read(embedding);
                std::copy(k.begin(), k.end(), p.bc_type);
                std::copy(e.begin(), e.end(), p.bc_emb);
                got.insert(got.end(), k.begin(), k.end());
                got.insert(got.end(), e.begin(), e.end());
            }
            finite(got);
        }
        slot = (slot + 1) % window;
        return p;
    }
};

Predictor::Predictor(const ModelFile & m, ggml_backend_t backend)
    : Predictor(std::vector<std::pair<const ModelFile *, ggml_backend_t>>{{&m, backend}}) {}

Predictor::Predictor(const std::vector<std::pair<const ModelFile *, ggml_backend_t>> & models) {
    if (models.empty()) throw Error(Fault::InvalidArgument, "a MaAI VAP stream needs a model");
    const ModelFile & m = *models.front().first;
    ggml_backend_t backend = models.front().second;
    const std::string size = m.str("maai-vap.size");
    teacher_ = size == "large";
    Heads heads;
    for (auto [file, device] : models) {
        if (file != &m) check_shared(m, backend, *file, device);
        heads.push_back(file);
        trunks_.push_back(std::make_unique<Trunk>(*file, device));
        swap_.push_back(file->str("maai-vap.head") != "vap");
    }
    if (size == "small") encoders_.push_back(make_cpc(heads, backend));
    if (size == "medium" || size == "medium+") encoders_.push_back(make_mimi(heads, backend));
    if (size == "medium+") encoders_.push_back(make_nemotron(heads, backend));
    if (teacher_) {
        encoders_.push_back(make_voxtral(m, backend));
        const std::vector<float> silence(m.size("maai-vap.frame_samples"));
        for (uint32_t i = 0; i < m.u32("maai-vap.voxtral.n_left"); ++i) predict(encode(silence.data(), silence.data()));
    }
}

Predictor::Predictor(const ModelFile & m, ggml_backend_t backend, const std::vector<float> & prefix)
    : teacher_(m.str("maai-vap.size") == "large") {
    trunks_.push_back(std::make_unique<Trunk>(m, backend));
    swap_.push_back(m.str("maai-vap.head") != "vap");
    const size_t width = 2 * trunks_.front()->d;
    if (prefix.size() != width * (teacher_ ? m.u32("maai-vap.voxtral.n_left") : 0)) {
        throw Error(Fault::InvalidArgument, "wrong number of VAP prefix features; regenerate the reference dump");
    }
    for (size_t i = 0; i < prefix.size(); i += width) predict(std::vector<float>(prefix.begin() + i, prefix.begin() + i + width));
}

Predictor::~Predictor() = default;

std::vector<std::vector<float>> Predictor::encode_all(const float * a, const float * b) {
    if (encoders_.empty()) throw Error(Fault::InvalidArgument, "this VAP check takes reference features, not audio");
    std::vector<std::vector<float>> x;
    for (auto & encoder : encoders_) {
        auto y = encoder->step(a, b);
        if (x.empty()) {
            x = std::move(y);
        } else {
            for (size_t k = 0; k < x.size(); ++k) for (size_t i = 0; i < x[k].size(); ++i) x[k][i] += y[k][i];
        }
    }
    for (size_t k = 0; k < x.size(); ++k) {
        if (!teacher_) for (float & value : x[k]) value = std::max(value, 0.0f);
        // Each speaker's features depend on that speaker's audio alone, so the listener models swap them.
        if (swap_[k]) std::rotate(x[k].begin(), x[k].begin() + x[k].size() / 2, x[k].end());
    }
    return x;
}

std::vector<float> Predictor::encode(const float * a, const float * b) {
    return encode_all(a, b).front();
}

std::vector<Prediction> Predictor::predict_all(const float * a, const float * b) {
    const auto x = encode_all(a, b);
    std::vector<Prediction> out;
    for (size_t k = 0; k < x.size(); ++k) out.push_back(trunks_[k]->run(x[k], nullptr));
    return out;
}

Prediction Predictor::predict(const std::vector<float> & encoded, std::vector<float> * logits) {
    return trunks_.front()->run(encoded, logits);
}

}  // namespace maai_vap
