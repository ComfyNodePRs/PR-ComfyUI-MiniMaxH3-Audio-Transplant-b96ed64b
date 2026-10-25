import torch

import comfy.nested_tensor
from comfy_api.latest import ComfyExtension, io


VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
AUDIO_STREAMS = 2


def _split_h3_latent(latent, name):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError(f"{name} is not a LATENT dictionary with samples")

    samples = latent["samples"]
    if not isinstance(samples, comfy.nested_tensor.NestedTensor):
        raise ValueError(f"{name} is not a MiniMax H3 joint AV latent")

    streams = samples.unbind()
    if len(streams) != 2:
        raise ValueError(f"{name} must contain exactly video and audio streams")
    video, audio = streams

    if video.ndim != 5 or video.shape[1] != VIDEO_CHANNELS:
        raise ValueError(f"{name} video must have shape [B, 24, T, H, W], got {list(video.shape)}")
    if audio.ndim != 4 or audio.shape[1] != AUDIO_CHANNELS or audio.shape[2] != AUDIO_STREAMS:
        raise ValueError(f"{name} audio must have shape [B, 32, 2, T], got {list(audio.shape)}")
    if video.shape[0] != audio.shape[0]:
        raise ValueError(f"{name} video and audio batch sizes differ")
    if video.shape[2] < 2 or (video.shape[2] - 2) % 5:
        raise ValueError(f"{name} video temporal shape is not on the MiniMax H3 grid")

    frame_count = ((video.shape[2] - 2) // 5) * 17 + 5
    expected_audio_t = round(frame_count / 24 * 40)
    if audio.shape[-1] != expected_audio_t:
        raise ValueError(
            f"{name} audio has {audio.shape[-1]} latent frames; "
            f"its {frame_count}-frame video requires {expected_audio_t}"
        )
    if video.dtype != audio.dtype or video.device != audio.device or video.layout != audio.layout:
        raise ValueError(f"{name} video and audio must have matching dtype, device, and layout")

    return video, audio


class MiniMaxH3TransplantAudioLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TransplantAudioLatent",
            display_name="MiniMax H3 Transplant Audio Latent",
            category="model/latent/minimax",
            description=(
                "Transplants the completed audio stream from one MiniMax H3 joint AV latent into another. "
                "The target video is left unchanged, video is fully denoised, and audio is fully preserved. "
                "Audio shapes must match exactly; the node never crops, pads, resamples, or converts dtype."
            ),
            inputs=[
                io.Latent.Input(
                    "source_av_latent",
                    tooltip="Completed MiniMax H3 AV latent whose exact audio stream will be preserved.",
                ),
                io.Latent.Input(
                    "target_av_latent",
                    tooltip="Fresh MiniMax H3 AV latent providing the target-resolution video stream and metadata.",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    tooltip="Target AV latent with source audio transplanted, video mask 1 (denoise), and audio mask 0 (preserve)."
                )
            ],
        )

    @classmethod
    def execute(cls, source_av_latent, target_av_latent) -> io.NodeOutput:
        _, source_audio = _split_h3_latent(source_av_latent, "source_av_latent")
        target_video, target_audio = _split_h3_latent(target_av_latent, "target_av_latent")

        if source_audio.shape != target_audio.shape:
            raise ValueError(
                "MiniMax H3 source and target audio shapes must match exactly: "
                f"{list(source_audio.shape)} != {list(target_audio.shape)}"
            )
        if source_audio.dtype != target_video.dtype or source_audio.layout != target_video.layout:
            raise ValueError("MiniMax H3 source audio and target video must have matching dtype and layout")

        if source_audio.device != target_video.device:
            source_audio = source_audio.to(device=target_video.device)

        out = target_av_latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((target_video, source_audio))
        video_mask = torch.ones_like(target_video[:, :1], dtype=torch.float32)
        audio_mask = torch.zeros_like(source_audio[:, :1], dtype=torch.float32)
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
        return io.NodeOutput(out)


class MiniMaxH3AudioTransplantExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MiniMaxH3TransplantAudioLatent]
