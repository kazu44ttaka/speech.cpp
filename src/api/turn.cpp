#include "api.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

struct speech_turn {
    /** The models in the order of the requests, and the same models once each in the order their locks are taken. */
    std::vector<speech_model *> models, locks;
    speech_turn_callback callback = nullptr;
    speech_turn_group_callback group = nullptr;
    void * data;
    std::unique_ptr<TurnStream> stream;
    std::vector<float> a, b;
    size_t used = 0;
    bool closed = false;

    void check_open() const {
        if (closed) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "the turn-taking stream has closed; start a new one");
    }

    /** Holds every model of the stream, one at a time in a fixed order, so that two streams cannot wait on each other. */
    std::vector<std::unique_lock<std::mutex>> hold() const {
        std::vector<std::unique_lock<std::mutex>> held;
        for (speech_model * model : locks) held.emplace_back(model->busy);
        return held;
    }
};

namespace {

speech_turn * start(const speech_request * const * requests, size_t n, speech_turn_callback callback, speech_turn_group_callback group,
                    void * data) {
    auto turn = std::make_unique<speech_turn>();
    std::vector<Engine *> others;
    for (size_t i = 0; i < n; ++i) {
        const speech_request * request = requests[i];
        const std::string what = group ? "requests[" + std::to_string(i) + "]" : "request";
        require(request, what.c_str());
        const FileInfo & file = *request->model->file;
        if (file.family->task != SPEECH_TASK_TURN_TAKING) {
            throw ApiError(SPEECH_ERROR_UNSUPPORTED, file.identity.name + " cannot predict turn taking; use " + call_of(file.family->task));
        }
        if (file.family != requests[0]->model->file->family) {
            throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, file.identity.name + " is of another family than " +
                           requests[0]->model->file->identity.name + "; give it a stream of its own");
        }
        if (!request->audio.empty()) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "give both channels to speech_turn_push() instead of request audio", "audio");
        run_values(*request);
        turn->models.push_back(request->model);
        if (i) others.push_back(request->model->engine.get());
    }
    turn->locks = turn->models;
    std::sort(turn->locks.begin(), turn->locks.end());
    turn->locks.erase(std::unique(turn->locks.begin(), turn->locks.end()), turn->locks.end());
    turn->callback = callback;
    turn->group = group;
    turn->data = data;
    turn->a.resize((size_t) requests[0]->model->file->described.frame_samples);
    turn->b.resize(turn->a.size());
    const auto held = turn->hold();
    turn->stream = turn->models.front()->engine->start_turn(others);
    return turn.release();
}

}  // namespace

extern "C" {

speech_status speech_turn_start(const speech_request * request, speech_turn_callback callback, void * data, speech_turn ** out) {
    if (out) *out = nullptr;
    return guarded([&] {
        require(request, "request");
        require(out, "turn");
        if (!callback) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "on_frame is NULL; supply a turn-taking callback");
        *out = start(&request, 1, callback, nullptr, data);
        return SPEECH_OK;
    });
}

speech_status speech_turn_start_group(const speech_request * const * requests, size_t n, speech_turn_group_callback callback, void * data,
                                      speech_turn ** out) {
    if (out) *out = nullptr;
    return guarded([&] {
        require(requests, "requests");
        require(out, "turn");
        if (!n) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "n_requests is 0; give one request or more", "requests");
        if (!callback) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "on_frame is NULL; supply a turn-taking callback");
        *out = start(requests, n, nullptr, callback, data);
        return SPEECH_OK;
    });
}

speech_status speech_turn_push(speech_turn * turn, const float * a, const float * b, size_t n) {
    return guarded([&] {
        require(turn, "turn");
        turn->check_open();
        turn->closed = true;
        if (n > turn->a.max_size()) {
            throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "sample count exceeds the maximum channel length; push shorter blocks", "audio");
        }
        if (n) {
            require(a, "a", "audio");
            require(b, "b", "audio");
        }
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "channel " + std::string(std::isfinite(a[i]) ? "b" : "a") +
                               " has a non-finite sample at " + std::to_string(i) + "; supply finite audio", "audio");
            }
        }
        const auto held = turn->hold();
        while (n) {
            const size_t take = std::min(n, turn->a.size() - turn->used);
            std::copy_n(a, take, turn->a.data() + turn->used);
            std::copy_n(b, take, turn->b.data() + turn->used);
            a += take;
            b += take;
            n -= take;
            turn->used += take;
            if (turn->used == turn->a.size()) {
                const auto frames = turn->stream->predict(turn->a.data(), turn->b.data());
                for (size_t i = 0; i < frames.size(); ++i) {
                    if (turn->group ? turn->group(i, &frames[i], turn->data) : turn->callback(&frames[i], turn->data)) return SPEECH_CANCELLED;
                }
                turn->used = 0;
            }
        }
        turn->closed = false;
        return SPEECH_OK;
    });
}

speech_status speech_turn_end(speech_turn * turn) {
    return guarded([&] {
        require(turn, "turn");
        turn->check_open();
        turn->closed = true;
        return SPEECH_OK;
    });
}

void speech_turn_free(speech_turn * turn) {
    delete turn;
}

}  // extern "C"
