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

/** One pair of speakers, including a rolling window of channel and cross-channel attention. */
class Predictor {
public:
    Predictor(const ModelFile & model, ggml_backend_t backend);
    /** Builds only the prediction network for checks from the reference encoder's features. */
    Predictor(const ModelFile & model, ggml_backend_t backend, const std::vector<float> & prefix);
    ~Predictor();
    /** Gives the next frame's inputs to the channel transformer, in the model's speaker order. */
    std::vector<float> encode(const float * a, const float * b);
    /** Projects one pair of encoded vectors through the heads and advances the attention window. */
    Prediction predict(const std::vector<float> & encoded, std::vector<float> * logits = nullptr);

private:
    struct Trunk;
    std::unique_ptr<Trunk> trunk_;
    std::vector<std::unique_ptr<Encoder>> encoders_;
    bool teacher_;
    // MaAI's listener models take the listener, channel b, as their first speaker.
    bool swap_;
};

}  // namespace maai_vap
