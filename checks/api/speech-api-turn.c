// Checks prediction timing, synchronization, callback cancellation and stream lifetime.
// Usage: speech-api-check turn MODEL.gguf [--device NAME]
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "speech-api-check.h"

typedef struct {
    speech_turn_frame first[3];
    int count, stop;
} Predictions;

static int collect_turn(const speech_turn_frame * f, void * user) {
    Predictions * p = (Predictions *) user;
    if (p->count < 3) p->first[p->count] = *f;
    return ++p->count == p->stop;
}

/* The same frame from the same audio, bit for bit with the fields a model leaves NaN, which a VAP model or a listener
   model fills as a whole. */
/* Each model's first three frames of a group, of which the check makes two of the same model. */
typedef struct {
    speech_turn_frame first[2][3];
    int count[2], order;
} Group;

static int collect_group(size_t index, const speech_turn_frame * f, void * user) {
    Group * g = (Group *) user;
    if (index > 1 || (int) index != g->order) return 1;
    g->order = !g->order;
    if (g->count[index] < 3) g->first[index][g->count[index]] = *f;
    ++g->count[index];
    return 0;
}

/* Whether the loaded model is a large MaAI VAP model, whose Voxtral teacher it shares with no other model. */
static int is_large(const speech_model * model) {
    speech_model_info * info = NULL;
    if (speech_model_get_info(model, &info) != SPEECH_OK) return 0;
    int large = 0;
    for (size_t i = 0; i < speech_model_info_meta_count(info); ++i) {
        large |= !strcmp(speech_model_info_meta_key(info, i), "maai-vap.size") && !strcmp(speech_model_info_meta_value(info, i), "\"large\"");
    }
    speech_model_info_free(info);
    return large;
}

static int same(const speech_turn_frame * a, const speech_turn_frame * b, double time) {
    if (fabs(a->time_sec - time) > 1e-9 || memcmp(a, b, sizeof *a)) return 0;
    const int vap = !isnan(a->p_now[0]), nod = !isnan(a->p_nod) || !isnan(a->p_bc) || !isnan(a->p_nod_short);
    if (!isnan(a->p_bc_detect)) {
        float sum = 0, length = 0;
        for (int i = 0; i < 8; ++i) sum += a->p_bc_type[i];
        for (int i = 0; i < 48; ++i) length += a->bc_emb[i] * a->bc_emb[i];
        if (fabsf(sum - 1) > 1e-4f || fabsf(length - 1) > 1e-4f) return 0;
    }
    if (vap == nod) return 0;
    for (int s = 0; vap && s < 2; ++s) {
        for (int i = 0; i < 4; ++i) {
            if (!(a->p_bins[s][i] >= 0 && a->p_bins[s][i] <= 1.00001f)) return 0;
        }
        if (a->p_bins_now[s] != (a->p_bins[s][0] + a->p_bins[s][1]) * 0.5f ||
            a->p_bins_future[s] != (a->p_bins[s][2] + a->p_bins[s][3]) * 0.5f) return 0;
        if (!(a->p_eot[s] >= 0 && a->p_eot[s] <= 1)) return 0;
    }
    return vap || isnan(a->p_now[1]) && isnan(a->vad[0]) && isnan(a->p_eot[0]);
}

int check_turn(int argc, char ** argv) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--device"))) return 2;
    speech_load_params * params = NULL;
    speech_model * model = NULL;
    speech_request * r = NULL;
    if (speech_load_params_new(&params) != SPEECH_OK ||
        (argc == 3 && speech_load_params_set_device(params, argv[2]) != SPEECH_OK) ||
        speech_model_load(argv[0], params, &model) != SPEECH_OK || speech_request_new(model, &r) != SPEECH_OK) return fail("load VAP");
    speech_load_params_free(params);
    float a[4096], b[4096];
    for (int i = 0; i < 4096; ++i) {
        a[i] = 0.1f * sinf(i * 0.2f);
        b[i] = i < 1500 ? 0 : 0.15f * cosf(i * 0.09f);
    }
    Predictions whole = {0}, pieces = {0}, stop = {0};
    stop.stop = 2;
    speech_turn * t = NULL;
    if (speech_turn_start(r, collect_turn, &whole, &t) != SPEECH_OK || speech_turn_push(t, a, b, 4096) != SPEECH_OK ||
        speech_turn_end(t) != SPEECH_OK || whole.count != 3 ||
        speech_turn_push(t, a, b, 1) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("whole recording and partial frame");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &pieces, &t) != SPEECH_OK || speech_turn_push(t, NULL, NULL, 0) != SPEECH_OK ||
        speech_turn_push(t, a, b, 1279) != SPEECH_OK || pieces.count ||
        speech_turn_push(t, a + 1279, b + 1279, 1) != SPEECH_OK || pieces.count != 1 ||
        speech_turn_push(t, a + 1280, b + 1280, 2816) != SPEECH_OK || pieces.count != 3 || speech_turn_end(t) != SPEECH_OK)
        return fail("split frames");
    speech_turn_free(t);
    for (int i = 0; i < 3; ++i) {
        if (!same(&whole.first[i], &pieces.first[i], 0.08 * (i + 1))) return fail("predictions changed with push size");
    }
    /* A group of the model twice shares one encoder pass and gives each model the frames of a stream of its own. */
    Group group = {0};
    const speech_request * pair[2] = {r, r};
    if (speech_turn_start_group(pair, 0, collect_group, &group, &t) != SPEECH_ERROR_INVALID_ARGUMENT || t ||
        speech_turn_start_group(pair, 2, NULL, &group, &t) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("group refusals");
    if (speech_turn_start_group(pair, 2, collect_group, &group, &t) != SPEECH_OK || speech_turn_push(t, a, b, 4096) != SPEECH_OK ||
        speech_turn_end(t) != SPEECH_OK || group.count[0] != 3 || group.count[1] != 3) return fail("group of two");
    speech_turn_free(t);
    for (int i = 0; i < 3; ++i) {
        if (!same(&whole.first[i], &group.first[0][i], 0.08 * (i + 1)) || !same(&whole.first[i], &group.first[1][i], 0.08 * (i + 1)))
            return fail("a group's predictions differ from a stream's");
    }
    /* The model loaded again on the first one's weights predicts as the first one does; large models share none. */
    speech_load_params * sharing = NULL;
    speech_model * twin = NULL;
    if (speech_load_params_new(&sharing) != SPEECH_OK || (argc == 3 && speech_load_params_set_device(sharing, argv[2]) != SPEECH_OK) ||
        speech_load_params_set_share(sharing, model) != SPEECH_OK) return fail("sharing parameters");
    const speech_status loaded = speech_model_load(argv[0], sharing, &twin);
    speech_load_params_free(sharing);
    if (loaded == SPEECH_OK) {
        speech_request * tr = NULL;
        Predictions alone = {0};
        if (speech_request_new(twin, &tr) != SPEECH_OK || speech_turn_start(tr, collect_turn, &alone, &t) != SPEECH_OK ||
            speech_turn_push(t, a, b, 4096) != SPEECH_OK || speech_turn_end(t) != SPEECH_OK || alone.count != 3) return fail("stream on shared weights");
        speech_turn_free(t);
        speech_request_free(tr);
        speech_model_free(twin);
        for (int i = 0; i < 3; ++i) {
            if (!same(&whole.first[i], &alone.first[i], 0.08 * (i + 1))) return fail("predictions on shared weights differ");
        }
    } else if (loaded != SPEECH_ERROR_INVALID_ARGUMENT || twin || !is_large(model)) {
        return fail("load on another model's weights");
    }
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK || speech_turn_push(t, a, b, 4096) != SPEECH_CANCELLED ||
        stop.count != 2 || speech_turn_end(t) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("callback stop");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK) return fail("start");
    if (speech_turn_push(t, a, b, (size_t) -1) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("invalid channel length");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK) return fail("start after invalid length");
    speech_request_free(r);
    b[3000] = NAN;
    if (speech_turn_push(t, a, b, 4096) != SPEECH_ERROR_INVALID_ARGUMENT || stop.count != 2) return fail("non-finite second channel");
    speech_turn_free(t);
    speech_model_free(model);
    puts("turn taking: aligned, identical across chunk sizes, in a group and on shared weights, stopped on request and rejected non-finite audio");
    return 0;
}
