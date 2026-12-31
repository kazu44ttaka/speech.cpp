# A turn-taking group runs its MaAI models on one pass of their shared encoders

## Context

A dialogue system that predicts turn taking, nods and backchannels from the same pair of channels runs several MaAI
v3 models at once. Their checkpoints differ only in how they mix and project the encoders' outputs: Mimi, Nemotron and
CPC's convolutions and LSTM are the published weights in every file of a size. Each stream of its own encodes the
same audio again, which takes most of a medium model's time. MaAI's `MaaiMultiple` shares the encoders of its v2
models and runs each v3 model's anew.

## Decision

`speech_turn_start_group()` and the worker's `--with` run several models of the maai-vap family in one stream. The
encoders compute their shared part once, on the first model's weights and device, and project for each model with its
own weights; each model's trunk and heads then run on its frame. A frame of each model reaches the caller in the order
of the requests, the same as a stream of its own would give. A model joins a group only when it is of the first one's
size, on its device, and holds the same encoder weights in type and shape and, at each end of each tensor, in value to
within 1e-6 of its size, so that two conversions of the same weights qualify; otherwise the start fails, naming it.

The alternatives were turned down:

- A frame that merges the models' fields would lose which model gave a field that two of them fill, such as p_bc.
- Sharing the encoders behind the caller's back, between streams that push the same audio, would need the library to
  decide that two streams hear the same audio.
- A cache of weights inside the library, shared by every load, would keep weights past the models that use them and
  decide by a file's name which weights are the same.
- Trusting the files to share their weights, as `MaaiMultiple` does, would mix one model's encoder with another's
  projections without a word when a file holds other weights, such as Q8_0 Nemotron matrices beside F32 ones.

A model loaded with `speech_load_params_set_share()` takes those weights from the model it names, after checking them
against its file in the same way, and loads only its own, so that a group holds one copy of them.

## Consequences

A model loaded on another's weights is freed before it. Large models, whose Voxtral teacher has no nodding or
backchannel counterpart, run one to a stream and share no weights.
