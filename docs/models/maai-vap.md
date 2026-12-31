# MaAI VAP v3

[MaAI VAP v3](https://github.com/MaAI-Kyoto/MaAI/blob/f8674462a898624038ecf5975a394b476b07005c/readme/vap_v3.md)
predicts which of two speakers will speak next. Its prediction network attends to a rolling window of 30 seconds.
The encoders can retain information from earlier in the conversation.

## Audio

Give each speaker a separate, synchronized mono WAVE file at 16 kHz. The two files must have the same number
of samples. In a call with an assistant, put the microphone on channel A and what actually played on channel B.
Include silence on each side so that playback interruptions and pauses stay aligned.

```sh
speech vap vap-medium-mc-jp-kyoto microphone.wav playback.wav
```

The [command line](../cli.md#speech-vap) writes a JSON object for each complete 80 ms frame. The
[C API](../c-api.md#turn-taking) and the [worker](../worker.md#turn-taking) give predictions as the samples
arrive. The [server](../server.md#turn-taking) takes a pair of recordings.

## Reading a prediction

The first result arrives after 1,280 samples per channel. The model uses only samples through the end of that
frame. A final partial frame gives no result. In each array the first entry describes A and the second describes B.

| Field | Meaning |
|---|---|
| `time_sec` | The end of the input frame in seconds, starting at 0.08. |
| `vad` | Each speaker's probability of speaking in the current frame. |
| `p_now` | Relative activity over the next 720 ms. |
| `p_future` | Relative activity from 720 ms to 2.4 seconds ahead. |
| `p_bins` | Four activity probabilities per speaker, for 0–240, 240–720, 720–1,440 and 1,440–2,400 ms ahead. |
| `p_bins_now`, `p_bins_future` | The means of the first and last two bins respectively, for each speaker. |
| `p_eot` | The probability that each speaker's turn ends: the other speaker's share of the probability that exactly one of them speaks from 720 ms to 2.4 seconds ahead. |
| `p_int` | `p_bins_future` under MaAI's name, the intention to speak. The C API's frame holds it as `p_bins_future` alone. |

MaAI normalizes the two speakers' scores in `p_now` and `p_future` across speakers. During silence, one speaker
can still have the higher score even when both are unlikely to speak. Check `p_bins_now` for the individual
probabilities. MaAI's [TurnBench](https://maai-kyoto.github.io/MaAI-v2-TurnBench/) reads `p_eot` of the speaker
who has stopped to decide whether the turn has ended, and `p_int` of a speaker who has started during the
other's turn to decide whether they mean to take it. The application decides whether to wait, reply or interrupt.

## Models

Each file combines one checkpoint with all the encoders it needs. The language and noise training are fixed in
that file. MC means trained with noise. The table lists the published checkpoints.

| Size | Encoder | Japanese (`jp`) | Kyoto Japanese (`jp_kyoto`) | English (`en`) |
|---|---|---|---|---|
| small | CPC | standard, MC | standard, MC | — |
| medium | Mimi | standard, MC | standard, MC | standard |
| medium+ | Mimi and Nemotron | standard, MC | standard, MC | standard, MC |
| large | Voxtral Mini 4B Realtime | standard | standard | standard |

Small and medium use F32 weights. Medium+ also allows Q8_0 for the Nemotron matrices, and large allows F16 for
the Voxtral matrices. The medium+ and large models compute log-Mel features on the CPU. In addition to the weights,
large reserves about 4 GiB per conversation for the encoder history of both speakers.

`speech quantize` writes a medium+ file in Q8_0 from its F32 file:

```sh
speech quantize MaAI-VAP-674M-mediump-mc-jp-kyoto-v3-F32.gguf . --type q8_0
```

## Nodding and backchannel models

MaAI's v3 nodding models and its backchannel type model predict what the listener on channel B does while A speaks:
when B nods, and with `nod_timing`, `nod` and `bc_type` when B gives a backchannel. In a call with an assistant, B is the assistant's playback, as for
turn taking. Each starts from a Kyoto Japanese VAP checkpoint, trained with noise, and keeps its encoders and trunk;
`speech vap` and the other entry points take them as they take a VAP model. A frame of a nodding model holds
`time_sec` and the fields of its kind, and leaves out the others.

| Model | Fields |
|---|---|
| `nod_timing` | `p_nod`, the probability that B starts a nod within about 0.5 s, and `p_bc`, that B gives a backchannel 0.5 s ahead. |
| `nod` | `p_bc`, and `p_nod_short`, `p_nod_long` and `p_nod_long_p`, the probabilities of a short nod, a long one and a long one after an upward swing, 0.5 s ahead. |
| `bc_type` | `p_bc`; `p_bc_detect`, the probability that B is giving a backchannel now; `p_bc_type`, the probabilities of MaAI's eight clusters of backchannels by form and prosody; and `bc_emb`, the backchannel's unit-length embedding in the space of the clusters. |
| `nod_para` | `p_nod`, and the nod's parameters from a second trunk: `nod_repetitions`, the probabilities of 1, 2 and 3 or more repetitions; `nod_range` and `nod_speed` in the units of MaAI's annotation; and `nod_swing_up`, the probability of an upward swing before it. The parameters mean something where `p_nod` is high. |

MaAI derives `nod_repetitions_pred`, the most probable count, and `nod_swing_up_pred`, `nod_swing_up` of 0.5 or more;
the application takes them from these fields, as it takes the clusters' names and descriptions from MaAI's
`bc_type_clusters_jp.json`. Each kind comes in small, medium and medium+, in
[`vap_nod_timing_jp`](https://huggingface.co/maai-kyoto/vap_nod_timing_jp), [`vap_nod_jp`](https://huggingface.co/maai-kyoto/vap_nod_jp),
[`vap_nod_para_jp`](https://huggingface.co/maai-kyoto/vap_nod_para_jp) and
[`vap_bc_type_jp`](https://huggingface.co/maai-kyoto/vap_bc_type_jp), and needs local conversion, for example
`vap_nod_para_v3_medium_mc_jp` or `vap_bc_type_v3_medium_jp`.

## Running several models together

MaAI's v3 checkpoints of one size share their encoders' weights: Mimi and Nemotron as published, and CPC but for
its last downsampling. A turn-taking stream of several models, through `speech_turn_start_group()` or the worker's
`--with`, runs the shared part of the encoders once and gives each model's frames as a stream of its own would. A model
loaded with `speech_load_params_set_share()`, as each of the worker's `--with` is, takes those weights from another
rather than holding a copy: the shared part is most of a file of medium+, 2.4 GB of 2.7 GB in F32. MaAI's
`MaaiMultiple` shares encoders between its v2 models only, and runs each v3 model's encoders anew.

On 30 s of MaAI's Japanese example (Core Ultra 9 275HX and RTX 5070 Ti Laptop GPU over Vulkan, worker, 2026-12-31):

| Models | Device | Each in its own stream | Together |
|---|---|---|---|
| VAP, nod_timing, nod_para and bc_type, medium, F32 | CPU | 19.1 s | 7.6 s |
| the same | GPU | 10.0 s | 4.8 s |
| VAP and nod_timing, medium+, F32 | CPU | 43.2 s | 23.7 s |
| the same, Nemotron in Q8_0 | CPU | 26.0 s | 14.1 s |
| the same, Nemotron in Q8_0 | GPU | 9.4 s | 5.6 s |

Every frame of every model was the same together as alone. VAP, nod_para and bc_type in medium+ together, with the
worker's `--with`, take 26.0 s against 61.1 s apart in F32 on the CPU, at a peak of 3.24 GiB against 8.10 GiB for the
three processes, and 16.4 against 35.1 s in Q8_0, at 1.64 against 3.31 GiB.

## Downloading Kyoto Japanese models

The first use of a catalog name downloads one [converted GGUF](https://huggingface.co/sakasegawa/vap_jp_kyoto-GGUF).
For example, start with `vap-medium-mc-jp-kyoto` for a conversation in a noisy room.

| Size | Standard | Trained with noise |
|---|---|---|
| medium | `vap-medium-jp-kyoto` | `vap-medium-mc-jp-kyoto` |
| medium+ | `vap-mediump-jp-kyoto` | `vap-mediump-mc-jp-kyoto` |
| large | `vap-large-jp-kyoto` (F16) | — |

The other checkpoints require local conversion. The download excludes small because the redistribution
terms for the pretrained CPC weights are unclear. The large F16 file trades precision for memory.
Against MaAI's F32 predictions on six 80 ms frames of the Japanese sample, the maximum absolute difference
was 0.000744 on an M5 CPU, 0.000361 on Metal and 0.000478 on Vulkan via MoltenVK.
Use local F32 conversion for the closest match on the CPU.

## Converting a checkpoint

Use a checkout of [MaAI](https://github.com/MaAI-Kyoto/MaAI) at `f8674462a898624038ecf5975a394b476b07005c`
to produce reference predictions. Conversion itself takes the weights directly. With [uv](https://docs.astral.sh/uv/)
installed, run these commands in a checkout of speech.cpp.

```sh
cd reference/maai-vap
uv run --locked python convert.py --help
uv run --locked python convert.py ./out/weights vap_v3_small_mc_jp_kyoto ./out/models
speech vap ./out/models/MaAI-VAP-6.0M-small-mc-jp-kyoto-v3-F32.gguf microphone.wav playback.wav
```

Use the checkpoint name without the `.pt` extension. The converter verifies the downloaded files before reading
them. In a checkpoint name, medium+ is written `mediump`.

## Weight types

MaAI [reports](https://github.com/MaAI-Kyoto/MaAI/blob/main/readme/vap_v3.md#accuracy) the same mean AUC, 0.906, for
its Japanese medium+ model with Nemotron in 8 bits on the CPU as in float32. On the same 273 conversations,
`vap-mediump-mc-jp-kyoto` in Q8_0 scores 0.8947, and the official checkpoint in PyTorch float32 0.8945. The AUC is the
mean of hold and shift, overlap and shift prediction.

The RTFx is the seconds of audio over the seconds they took, so that larger is faster, streaming with 8 threads on the
CPU:

| Model | Type | File | RTFx, Core Ultra 9 275HX |
|---|---|---|---|
| `vap-mediump-mc-jp-kyoto` | F32 | 2.70 GB | 1.58 |
| `vap-mediump-mc-jp-kyoto` | Q8_0 | 0.98 GB | 2.75 |

## Licenses

The [Kyoto checkpoints](https://huggingface.co/maai-kyoto/vap_jp_kyoto) and the nodding and backchannel type models carry the MIT license.
The [Japanese](https://huggingface.co/maai-kyoto/vap_jp) and [English](https://huggingface.co/maai-kyoto/vap_en)
checkpoints carry CC BY-NC-ND 4.0. The encoders have their own terms. See
[MaAI's list of sources](https://github.com/MaAI-Kyoto/MaAI/blob/f8674462a898624038ecf5975a394b476b07005c/readme/vap_v3.md#files).
