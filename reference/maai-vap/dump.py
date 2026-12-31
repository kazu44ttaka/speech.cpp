"""Dump official MaAI streaming features, logits and probabilities, or a listener model's outputs.

Usage: uv run python dump.py MAAI_CHECKOUT ROOT MODEL [--frames 380] [--wav STEREO.wav]
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from pins import CPC, FILES, MIMI, MODELS, REV, VOX, official, prepare

# A listener model's outputs in the order speech.cpp's check reads them, of which each model has some.
LISTENER = ("p_nod", "p_bc", "p_nod_short", "p_nod_long", "p_nod_long_p", "nod_repetitions", "nod_range", "nod_speed",
            "nod_swing_up", "p_bc_detect", "p_bc_type", "bc_emb")


def inputs(wav, frames):
    if wav:
        data, rate = sf.read(wav, always_2d=True, dtype="float32", frames=frames * 1280)
        if rate != 16000 or data.shape != (frames * 1280, 2) or not np.isfinite(data).all():
            raise ValueError("Give a finite 16 kHz stereo recording with enough frames.")
        return torch.from_numpy(data.T.copy())
    # Vary levels, overlap, silence and phase independently without depending on a recording.
    time = np.arange(frames * 1280) / 16000
    x = [0.12 * np.sin(hz * time + 3 * np.sin(11 * time)) * (np.sin(5 * time + i * 2) > -0.3)
         for i, hz in enumerate((711, 1225))]
    return torch.tensor(np.array(x), dtype=torch.float32)


@torch.inference_mode()
def dump(args):
    torch.set_num_threads(4)
    os.environ["HF_HUB_OFFLINE"] = "1"
    vap = official(args.source)
    root, name = args.root, args.model
    path = prepare(root, name, stream=True)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    large = obj["format"] == "maai_v3_teacher"
    nod = obj["format"].startswith("maai_v3_nod")
    bc_type = obj["format"] == "maai_v3_bc_type"
    plus = "_mediump_" in name
    if plus:
        prepare(root, name)
    if large:
        obj["config"]["base_model"] = str(root / VOX)
        obj["config"]["base_dtype"] = "float32"
    conf = SimpleNamespace(mimi_onnx_fp32_path=str(root / (MIMI + ".onnx")),
                           mimi_onnx_fp32_meta_path=str(root / (MIMI + ".json")), nemotron_onnx_precision="torch")
    if plus:
        from nemotron import attach_nemotron
        attach_nemotron(obj, root)
        cfg = obj["config"]["nemotron"]["files"]
        conf.nemotron_onnx_dir = str((root / cfg["repo"] / cfg["state"]).parent)
    model = vap.load_v3(obj, device="cpu", cpc_model=str(root / CPC), conf=conf)
    audio = inputs(args.wav, args.frames)
    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "audio.npy", audio.numpy())
    features, logits, outputs = [], [], []
    cache = {}
    for start in range(0, audio.shape[1], 1280):
        pair = audio[:, max(0, start - 320):start + 1280]
        if not start:
            pair = torch.nn.functional.pad(pair, (320, 0))
        x, y = model.encode_audio(pair[:1], pair[1:])
        if large and not start:
            # The teacher passes its leading silence through the trunk before the first audio prediction.
            prefix = torch.cat([x, y], 0)[:, :-1].transpose(0, 1)
            assert prefix.shape == (obj["config"]["n_left"], 2, obj["config"]["dim"])
            np.save(folder / "prefix.npy", prefix.contiguous().float().numpy())
        features.append(torch.cat([x, y], 0)[:, -1].float().numpy())
        if nod or bc_type:
            # The listener models' encode_audio takes the listener, the second channel, as the first speaker.
            if nod:
                frame, cache = model._run(x, y, cache)
            else:
                hidden, cache = model._trunk(x, y, cache)
                frame = model._compute_heads(hidden)
            cache = vap.trim_cache(cache, model.window - 1)
            outputs.append(torch.cat([frame[k][0, -1].flatten().float() for k in LISTENER if k in frame]).numpy())
            continue
        hidden, cache = model._trunk(x, y, cache)
        cache = vap.trim_cache(cache, model.window - 1)
        frame = model._batch_outputs(hidden, logits=True)
        logits.append(frame["logits"][0, -1].float().numpy())
        outputs.append(torch.cat([frame[k][0, -1].flatten() for k in
                                  ("p_now", "p_future", "vad", "p_bins", "p_bins_now", "p_bins_future", "p_eot")]).float().numpy())
    for key, data in (("features", features), ("logits", logits), ("outputs", outputs)):
        if data:
            np.save(folder / (key + ".npy"), np.stack(data))
    (folder / "meta.json").write_text(json.dumps(dict(source=REV, model=name, revision=FILES[MODELS[name]][0],
        frames=args.frames, sample_rate=16000, precision="float32", wav=args.wav.name if args.wav else None), indent=2))
    if plus:
        from nemotron import dump_nemotron
        dump_nemotron(model, audio, folder)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, default=Path("out"))
    parser.add_argument("--frames", type=int, default=380)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    dump(args)
