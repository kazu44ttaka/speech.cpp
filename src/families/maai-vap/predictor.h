#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "encoder.h"

namespace maai_vap {

/**
 * One frame's outputs. A VAP head fills vad, bins, now, future and eot; a listener's head fills the outputs of
 * MaAI's nodding or backchannel model of its kind. The rest are NaN.
 */
struct Prediction {
    float vad[2], bins[2][4], now[2], future[2], eot[2];
    float nod, bc, nod_short, nod_long, nod_long_p, repetitions[3], range, speed, swing_up;
    float bc_detect, bc_type[8], bc_emb[48];
};

/**
 * Whether the tensor `name` of a file of small, medium or medium+ belongs to the encoders' part that every MaAI
 * checkpoint of its size holds the same, which models of that size may share.
 */
bool shared_weight(const ModelFile & m, const std::string & name);

/**
 * One pair of speakers, including a rolling window of channel and cross-channel attention, for one model or for
 * several whose encoders share their weights.
 */
class Predictor {
public:
    Predictor(const ModelFile & model, ggml_backend_t backend);
    /**
     * Several models, each paired with the backend its weights are on, which must all be on one device. The encoders
     * run once for all of them, with the first model's shared weights; a model whose shared weights differ is refused.
     */
    explicit Predictor(const std::vector<std::pair<const ModelFile *, ggml_backend_t>> & models);
    /** Builds only the prediction network for checks from the reference encoder's features. */
    Predictor(const ModelFile & model, ggml_backend_t backend, const std::vector<float> & prefix);
    ~Predictor();
    /** Gives the next frame's inputs to the channel transformer, in the model's speaker order. */
    std::vector<float> encode(const float * a, const float * b);
    /** Projects one pair of encoded vectors through the first model's heads and advances its attention window. */
    Prediction predict(const std::vector<float> & encoded, std::vector<float> * logits = nullptr);
    /** Encodes the next frame once and gives each model's prediction, in the models' order. */
    std::vector<Prediction> predict_all(const float * a, const float * b);

private:
    struct Trunk;
    std::vector<std::vector<float>> encode_all(const float * a, const float * b);
    std::vector<std::unique_ptr<Trunk>> trunks_;
    std::vector<std::unique_ptr<Encoder>> encoders_;
    bool teacher_ = false;
    // MaAI's listener models take the listener, channel b, as their first speaker.
    std::vector<bool> swap_;
};

}  // namespace maai_vap
