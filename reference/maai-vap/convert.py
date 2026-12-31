"""Convert a pinned MaAI v3 checkpoint, turn taking or nodding, and its encoders to one F32 GGUF.

Usage: uv run python convert.py ROOT MODEL OUTPUT
ROOT holds pinned files by owner and repository. MODEL is a checkpoint stem such as vap_v3_small_mc_jp_kyoto or
vap_nod_para_v3_medium_mc_jp.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter, LlamaFileType, naming_convention, size_label

from pins import CPC, FILES, MODELS, prepare

ARCH = "maai-vap"
RELEASES = {1: "0.20.1", 2: "9.0.0"}
# The heads on the trunk by the checkpoint's format (MaAI's models/vap_nod_v3.py), and the tensors each one adds.
HEADS = {"maai_v3": "vap", "maai_v3_teacher": "vap", "maai_v3_nod_timing": "nod_timing", "maai_v3_nod": "nod",
         "maai_v3_nod_para": "nod_para", "maai_v3_bc_type": "bc_type"}
HEAD_TENSORS = {"vap": ("va_classifier.", "vap_head."), "nod_timing": ("nod_head.", "bc_head."), "nod": ("nod_head.", "bc_head."),
                "nod_para": ("nod_head.", "ar_channel_p.", "task.", "cnt_head.", "rng_head.", "spd_head.", "swg_head."),
                "bc_type": ("bc_head.", "bc_detect_head.", "bc_cluster_head.", "bc_emb_head.")}


def cpc(w, obj, root):
    sd = obj["state_dict"]
    weights = torch.load(root / CPC, map_location="cpu", weights_only=True)["weights"]
    for k, v in weights.items():
        yield "cpc." + k, v.reshape(-1) if "batchNorm" in k else v
    for k, v in sd.items():
        if k.startswith("encoders.cpc12.enc."):
            yield "cpc." + k.removeprefix("encoders.cpc12.enc."), v
        if k.startswith(("proj.cpc12.", "layer_logits.cpc12")):
            yield k, v


def tensors(w, obj, root, size, head):
    # The teacher omits the deterministic ALiBi buffers. Reconstruct the slopes with MaAI's
    # power-of-two ordering, appending the odd powers of the next set for twelve heads.
    n = obj["config"]["heads"]
    p = 1 << (n.bit_length() - 1)
    slopes = [2 ** (-8 * i / p) for i in range(1, p + 1)]
    slopes += [2 ** (-4 * (2 * i + 1) / p) for i in range(n - p)]
    slope = torch.tensor(slopes)
    sd = obj["state_dict"]
    for k, v in sd.items():
        if k.startswith(("ar.", "ar_channel.") + HEAD_TENSORS[head]):
            if k.endswith(".m"):
                torch.testing.assert_close(v, slope)
            else:
                yield k, v
    yield "alibi", slope
    if size == "small":
        yield from cpc(w, obj, root)
    if size in ("medium", "medium+"):
        import mimi
        yield from mimi.convert(w, obj, root).items()
    if size == "medium+":
        import nemotron
        yield from nemotron.convert(w, obj, root).items()
    if size == "large":
        import voxtral
        yield from voxtral.convert(w, obj, root)


def convert(root, model, output):
    obj = torch.load(prepare(root, model), map_location="cpu", weights_only=True)
    config = obj["config"]
    size = re.search(r"_v3_(small|mediump|medium|large)_", model)[1].replace("mediump", "medium+")
    lang = "en" if model.endswith("_en") else "ja"
    head = HEADS[obj.get("format")]
    expected = {"small": ["cpc12"], "medium": ["mimi"], "medium+": ["mimi", "nemotron"], "large": None}
    assert config.get("encoders") == expected[size] and config["cross_norm"] and config["dff_k"] == 3
    assert config["vap_bins"] == [0.24, 0.48, 0.72, 0.96]
    w = GGUFWriter(None, ARCH)
    w.add_uint32("speech.layout", max(RELEASES))
    w.add_string("speech.requires", RELEASES[max(RELEASES)])
    w.add_string("speech.task", "turn_taking")
    w.add_string("speech.language_use", "checked")
    w.add_uint32("speech.sample_rate", 16000)
    w.add_uint32("maai-vap.frame_samples", 1280)
    w.add_string("maai-vap.size", size)
    w.add_string("maai-vap.head", head)
    if head == "nod_para":
        # The second trunk and the four parameter heads, with the statistics that turn range and speed back into the
        # units of the annotation.
        para = config["nod_para"]
        w.add_uint32("maai-vap.nod_para.task_layers", para["task_layers"])
        w.add_uint32("maai-vap.nod_para.head_hidden", para["head_hidden"])
        for key in ("range_mean", "range_std", "speed_mean", "speed_std"):
            w.add_float32("maai-vap.nod_para." + key, para["stats"][key])
    if head == "bc_type":
        # The cluster and embedding heads read the combined output beside both speakers' (dual_stream_bc_head).
        bc = config["bc_type"]
        assert bc["dual_stream_bc_head"] == 1 and bc["bc_head_hidden"] > 0
        w.add_uint32("maai-vap.bc_type.clusters", bc["num_clusters"])
        w.add_uint32("maai-vap.bc_type.head_hidden", bc["bc_head_hidden"])
        w.add_uint32("maai-vap.bc_type.emb_dim", bc["emb_dim"])
    w.add_uint32("maai-vap.input_delay_samples", 0 if size == "small" else config["input_delay_samples"])
    w.add_array("maai-vap.bin_frames", [int(round(d * 12.5)) for d in config["vap_bins"]])
    for key in ("dim", "heads", "ch_layers", "cross_layers", "window"):
        w.add_uint32(ARCH + "." + key, config[key])
    # Keep the original memory-mapped tensors until the header is complete. Converting one tensor
    # at a time avoids a second 16 GB copy of Voxtral on disk or in memory.
    weights = list(tensors(w, obj, root, size, head))
    for name, tensor in weights:
        w.add_tensor_info(name, tuple(tensor.shape), np.dtype(np.float32), tensor.numel() * 4)
    label = size_label(*w.get_total_parameter_count())
    repo = MODELS[model].rsplit("/", 1)[0]
    url = "https://huggingface.co/" + repo
    variant = model.removeprefix("vap_").replace("v3_", "").replace("_", "-")
    w.add_name(model)
    w.add_organization("maai-kyoto")
    w.add_basename("MaAI-VAP")
    w.add_size_label(label)
    w.add_version("v3")
    w.add_finetune(variant)
    w.add_languages([lang])
    # The Kyoto checkpoints and the nodding models, trained from them, carry the MIT license.
    own = "MIT" if model.endswith("_kyoto") or head != "vap" else "CC-BY-NC-ND-4.0"
    licenses = {
        "small": "LicenseRef-CPC-LibriLight",
        "medium": "CC-BY-4.0",
        "medium+": "CC-BY-4.0 AND " + ("LicenseRef-NVIDIA-Open-Model" if lang == "en" else "OpenMDW-1.1"),
        "large": "Apache-2.0",
    }
    w.add_license(own + " AND " + licenses[size])
    w.add_source_url(url + "/tree/" + FILES[MODELS[model]][0])
    w.add_source_repo_url(url)
    w.add_file_type(LlamaFileType.ALL_F32)
    w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))
    output.mkdir(parents=True, exist_ok=True)
    path = output / (naming_convention(None, "MaAI-VAP", variant, "v3", label, "f32") + ".gguf")
    w.write_header_to_file(path)
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, tensor in weights:
        w.write_tensor_data(np.ascontiguousarray(tensor.detach().float().numpy()))
    w.close()
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.root, args.model, args.output)
