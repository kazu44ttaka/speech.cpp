# MaAI's listener models run through the turn-taking stream, whose frames leave the fields they do not predict NaN

## Context

MaAI's v3 listener models, the nodding models (nod_timing, nod and nod_para) and the backchannel type model
(bc_type), are MaAI VAP v3 networks with other heads: the same encoders,
the same trunk and its attention history, two synchronized channels at 16 kHz and one prediction per 80 ms frame.
What differs is what a frame holds, the order of the speakers (the listener is the trunk's first speaker) and, for
nod_para, a second trunk on the same features.

## Decision

A listener model is a file of the maai-vap family whose `maai-vap.head` names its heads, and of the turn-taking task.
speech_turn_start() and the stream functions, `speech vap`, the worker and `POST /v1/audio/turn_taking` run it as they
run a VAP model, with channel a the speaker and b the listener, as for a VAP model in a call with an assistant.
speech_turn_frame holds the fields of every kind; a model fills its own and leaves the rest NaN, and the JSON of a
frame leaves those out. Layout 2 adds `maai-vap.head`, and the upgrade gives a file of layout 1 the VAP head.

The alternatives were turned down:

- A task of its own with its own frame and functions would repeat the stream, its timing and synchronization rules,
  the server's route, the worker's request and the command for the same two inputs and the same 80 ms frames.
- A family of its own would repeat the encoders and the trunk, which the listener models share with VAP to the tensor.
- Zeros for the fields a model does not predict would read as predictions.

## Consequences

A caller tells the kinds apart by the file's `maai-vap.head` or by which fields are NaN. A field added for another
head of the same trunk goes at the end of the frame and raises the C API's minor version.
