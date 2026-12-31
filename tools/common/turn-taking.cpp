#include "turn-taking.h"

#include <cmath>
#include <exception>
#include <memory>

#include "failure.h"
#include "json.h"

namespace {

template <size_t N>
std::string probabilities(const float (&values)[N]) {
    std::string out = "[";
    for (size_t i = 0; i < N; ++i) out += (i ? "," : "") + json_number(values[i]);
    return out + "]";
}

void check_channel(const Wav & wav, const std::string & field) {
    if (wav.channels != 1 || wav.sample_rate != 16000 || wav.samples.empty()) {
        throw Failure(speech_status_name(SPEECH_ERROR_INVALID_ARGUMENT), field, field + " must be a nonempty mono WAVE file at 16000 Hz");
    }
}

struct Receiver {
    const std::function<bool(const speech_turn_frame &)> & receive;
    std::exception_ptr failure;

    static int frame(const speech_turn_frame * frame, void * data) {
        auto & self = *static_cast<Receiver *>(data);
        try {
            return self.receive(*frame) ? 0 : 1;
        } catch (...) {
            self.failure = std::current_exception();
            return 1;
        }
    }
};

}  // namespace

std::string turn_frame_json(const speech_turn_frame & frame) {
    // A field the model does not fill is NaN, and the line leaves it out.
    std::string out = "{\"time_sec\":" + json_number(frame.time_sec);
    auto add = [&](const char * key, float value, const std::string & json) {
        if (!std::isnan(value)) out += std::string(",\"") + key + "\":" + json;
    };
    add("p_now", frame.p_now[0], probabilities(frame.p_now));
    add("p_future", frame.p_future[0], probabilities(frame.p_future));
    add("vad", frame.vad[0], probabilities(frame.vad));
    add("p_bins", frame.p_bins[0][0], "[" + probabilities(frame.p_bins[0]) + "," + probabilities(frame.p_bins[1]) + "]");
    add("p_bins_now", frame.p_bins_now[0], probabilities(frame.p_bins_now));
    add("p_bins_future", frame.p_bins_future[0], probabilities(frame.p_bins_future));
    add("p_eot", frame.p_eot[0], probabilities(frame.p_eot));
    // MaAI's name for p_bins_future, its intention to speak, which callers that read MaAI's results look for.
    add("p_int", frame.p_bins_future[0], probabilities(frame.p_bins_future));
    for (auto [key, value] : {std::pair{"p_nod", frame.p_nod}, {"p_bc", frame.p_bc}, {"p_nod_short", frame.p_nod_short},
                              {"p_nod_long", frame.p_nod_long}, {"p_nod_long_p", frame.p_nod_long_p}}) {
        add(key, value, json_number(value));
    }
    add("nod_repetitions", frame.nod_repetitions[0], probabilities(frame.nod_repetitions));
    for (auto [key, value] : {std::pair{"nod_range", frame.nod_range}, {"nod_speed", frame.nod_speed}, {"nod_swing_up", frame.nod_swing_up}}) {
        add(key, value, json_number(value));
    }
    add("p_bc_detect", frame.p_bc_detect, json_number(frame.p_bc_detect));
    add("p_bc_type", frame.p_bc_type[0], probabilities(frame.p_bc_type));
    add("bc_emb", frame.bc_emb[0], probabilities(frame.bc_emb));
    return out + "}";
}

void check_turn_audio(const Wav & a, const Wav & b) {
    check_channel(a, "file_a");
    check_channel(b, "file_b");
    if (a.samples.size() != b.samples.size()) {
        throw Failure(speech_status_name(SPEECH_ERROR_INVALID_ARGUMENT), "file_b",
                      "file_a and file_b must have the same number of samples; align the two recordings and include each speaker's silence");
    }
}

speech_status predict_turns(const speech_request * request, const Wav & a, const Wav & b,
                            const std::function<bool(const speech_turn_frame &)> & receive) {
    Receiver receiver{receive, nullptr};
    speech_turn * raw = nullptr;
    check(speech_turn_start(request, Receiver::frame, &receiver, &raw));
    std::unique_ptr<speech_turn, decltype(&speech_turn_free)> turn(raw, speech_turn_free);
    const auto status = speech_turn_push(raw, a.samples.data(), b.samples.data(), a.samples.size());
    if (receiver.failure) std::rethrow_exception(receiver.failure);
    if (check(status) == SPEECH_CANCELLED) return SPEECH_CANCELLED;
    return check(speech_turn_end(raw));
}
