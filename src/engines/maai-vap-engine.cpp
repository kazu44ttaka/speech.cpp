#include "engine.h"
#include "error.h"
#include "maai-vap/layout.h"
#include "maai-vap/predictor.h"

namespace {

class VapStream final : public TurnStream {
public:
    VapStream(const std::vector<std::pair<const ModelFile *, ggml_backend_t>> & models)
        : predictor_(models),
          seconds_((double) models.front().first->size("maai-vap.frame_samples") / models.front().first->size("speech.sample_rate")) {}

    std::vector<speech_turn_frame> predict(const float * a, const float * b) override {
        ++frames_;
        std::vector<speech_turn_frame> out;
        for (const auto & p : predictor_.predict_all(a, b)) out.push_back(frame(p));
        return out;
    }

private:
    speech_turn_frame frame(const maai_vap::Prediction & p) const {
        speech_turn_frame out{};
        out.time_sec = frames_ * seconds_;
        for (int s = 0; s < 2; ++s) {
            out.p_now[s] = p.now[s];
            out.p_future[s] = p.future[s];
            out.vad[s] = p.vad[s];
            out.p_eot[s] = p.eot[s];
            for (int i = 0; i < 4; ++i) out.p_bins[s][i] = p.bins[s][i];
            out.p_bins_now[s] = 0.5f * (p.bins[s][0] + p.bins[s][1]);
            out.p_bins_future[s] = 0.5f * (p.bins[s][2] + p.bins[s][3]);
        }
        out.p_nod = p.nod;
        out.p_bc = p.bc;
        out.p_nod_short = p.nod_short;
        out.p_nod_long = p.nod_long;
        out.p_nod_long_p = p.nod_long_p;
        for (int i = 0; i < 3; ++i) out.nod_repetitions[i] = p.repetitions[i];
        out.nod_range = p.range;
        out.nod_speed = p.speed;
        out.nod_swing_up = p.swing_up;
        out.p_bc_detect = p.bc_detect;
        for (int i = 0; i < 8; ++i) out.p_bc_type[i] = p.bc_type[i];
        for (int i = 0; i < 48; ++i) out.bc_emb[i] = p.bc_emb[i];
        return out;
    }

    maai_vap::Predictor predictor_;
    double seconds_;
    uint64_t frames_ = 0;
};

class VapEngine final : public Engine {
public:
    VapEngine(const std::string & path, ggml_backend_t backend) : file_(path, backend, maai_vap::layout), backend_(backend) {}
    VapEngine(const std::string & path, ggml_backend_t backend, const VapEngine & lender)
        : file_(path, backend, maai_vap::layout, lender.file_, borrowing(path, lender.file_)), backend_(backend) {}
    std::unique_ptr<TurnStream> start_turn(const std::vector<Engine *> & others) override {
        std::vector<std::pair<const ModelFile *, ggml_backend_t>> models{{&file_, backend_}};
        for (Engine * other : others) {
            auto * vap = dynamic_cast<VapEngine *>(other);
            if (!vap) throw Error(Fault::InvalidArgument, "a turn-taking stream groups MaAI VAP models only");
            models.emplace_back(&vap->file_, vap->backend_);
        }
        return std::make_unique<VapStream>(models);
    }
    void warm_up() override {
        const std::vector<float> silence(file_.size("maai-vap.frame_samples"));
        start_turn({})->predict(silence.data(), silence.data());
    }

private:
    /** What a model of `path` takes from `lender`: the encoders' shared weights, refused for models of other sizes. */
    static std::function<bool(const ModelFile &, const std::string &)> borrowing(const std::string & path, const ModelFile & lender) {
        const ModelFile mine(path, maai_vap::layout);
        const std::string size = mine.str("maai-vap.size"), theirs = lender.str("maai-vap.size");
        if (size != theirs || size == "large") {
            throw Error(Fault::InvalidArgument, path + " is of size " + size + " and cannot take the encoders' weights of a model of size " +
                                                    theirs + (size == "large" ? ", and large models share none" : "") + "; load it on its own");
        }
        return [](const ModelFile & file, const std::string & name) { return maai_vap::shared_weight(file, name); };
    }

    ModelFile file_;
    ggml_backend_t backend_;

};

}  // namespace

FamilyInfo describe_maai_vap(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    info.frame_samples = file->size("maai-vap.frame_samples");
    return info;
}

std::unique_ptr<Engine> load_maai_vap(const std::string & path, ggml_backend_t backend, int) {
    return std::make_unique<VapEngine>(path, backend);
}

std::unique_ptr<Engine> load_maai_vap_sharing(const std::string & path, ggml_backend_t backend, int, Engine & lender) {
    auto * vap = dynamic_cast<VapEngine *>(&lender);
    if (!vap) throw Error(Fault::InvalidArgument, path + " takes weights from MaAI models only");
    return std::make_unique<VapEngine>(path, backend, *vap);
}
