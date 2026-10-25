import asyncio
import importlib.util
from pathlib import Path

import pytest
import torch

import comfy.nested_tensor
import comfy.sampler_helpers
import comfy.utils


MODULE_PATH = Path(__file__).parents[1] / "nodes.py"
SPEC = importlib.util.spec_from_file_location("minimax_h3_audio_transplant_nodes", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_latent(width, height, frame_count, audio=None, **metadata):
    latent_t = ((frame_count - 5) // 17) * 5 + 2
    audio_t = round(frame_count / 24 * 40)
    video = torch.randn(1, 24, latent_t, height // 16, width // 16)
    if audio is None:
        audio = torch.randn(1, 32, 2, audio_t)
    return {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        **metadata,
    }


def transplant(source, target):
    return MODULE.MiniMaxH3TransplantAudioLatent.execute(source, target).result[0]


def test_cross_resolution_transplant_and_masks():
    source = make_latent(32, 32, 124)
    target = make_latent(1280, 736, 124, marker="target metadata")
    source_video, source_audio = source["samples"].unbind()
    target_video, _ = target["samples"].unbind()

    out = transplant(source, target)
    out_video, out_audio = out["samples"].unbind()
    video_mask, audio_mask = out["noise_mask"].unbind()

    assert out["marker"] == "target metadata"
    assert out_video is target_video
    assert out_audio is source_audio
    assert torch.equal(out_video, target_video)
    assert torch.equal(out_audio, source_audio)
    assert video_mask.shape == target_video[:, :1].shape
    assert audio_mask.shape == source_audio[:, :1].shape
    assert torch.equal(video_mask, torch.ones_like(video_mask))
    assert torch.equal(audio_mask, torch.zeros_like(audio_mask))
    assert source_video.shape != target_video.shape


def test_different_duration_rejects():
    source = make_latent(32, 32, 124)
    target = make_latent(1280, 736, 141)

    with pytest.raises(ValueError, match="audio shapes must match exactly"):
        transplant(source, target)


def test_malformed_latents_reject():
    target = make_latent(1280, 736, 124)

    with pytest.raises(ValueError, match="not a MiniMax H3 joint AV latent"):
        transplant({"samples": torch.zeros(1, 4, 8, 8)}, target)


def test_sampler_mask_preparation_and_packing_accept_output():
    source = make_latent(32, 32, 124)
    target = make_latent(1280, 736, 124)
    out = transplant(source, target)
    streams = out["samples"].unbind()
    shapes = [stream.shape for stream in streams]
    masks = [
        comfy.sampler_helpers.prepare_mask(mask, shape, torch.device("cpu"))
        for mask, shape in zip(out["noise_mask"].unbind(), shapes)
    ]

    packed, packed_shapes = comfy.utils.pack_latents(streams)
    packed_mask, mask_shapes = comfy.utils.pack_latents(masks)
    unpacked = comfy.utils.unpack_latents(packed, packed_shapes)

    assert packed.shape == packed_mask.shape
    assert packed_shapes == mask_shapes
    assert torch.equal(unpacked[0], streams[0])
    assert torch.equal(unpacked[1], streams[1])
    assert torch.equal(masks[0], torch.ones_like(masks[0]))
    assert torch.equal(masks[1], torch.zeros_like(masks[1]))


def test_schema_has_complete_help_and_registration():
    schema = MODULE.MiniMaxH3TransplantAudioLatent.define_schema()
    assert schema.description
    assert all(item.tooltip for item in schema.inputs)
    assert all(item.tooltip for item in schema.outputs)

    extension = MODULE.MiniMaxH3AudioTransplantExtension()
    assert asyncio.run(extension.get_node_list()) == [MODULE.MiniMaxH3TransplantAudioLatent]
