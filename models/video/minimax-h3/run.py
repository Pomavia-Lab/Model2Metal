#!/usr/bin/env python3
"""Reproducible MiniMax-H3 + pi-H3 1.5 Apple Silicon MPS runner (uses model2metal.patches)."""
import argparse, gc, os, subprocess, time, wave
import numpy as np
import torch
import diffusers  # import BEFORE LakonLab macOS shim!
from diffusers import ComponentsManager
from diffusers.utils import export_to_video
from PIL import Image

from model2metal.patches.minimax_h3_mps import (
    enable_two_stage_mps_offload,
    install_lakonlab_macos_shim,
    patch_adaln_online_folding,
    patch_sol_h3_swiglu_for_mps,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
install_lakonlab_macos_shim()

from lakonlab.models.architectures import RGBColorEncoder  # noqa: E402
from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler  # noqa: E402
from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3BlocksMod, MiniMaxH3DWDBlocks  # noqa: E402
from lakonlab.pipelines.utils import load_lakonlab_adapter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local path to MiniMaxAI/MiniMax-H3")
    ap.add_argument("--adapter-dir", required=True, help="Local path to Lakonik/pi-H3")
    ap.add_argument("--affine", default="", help="Path to 95KB adaln_affine.safetensors (defaults to <adapter-dir>/adaln_affine.safetensors)")
    ap.add_argument("--adapter", default="pi_h3_1_5_4step_dwd_adapter")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--dwd", action="store_true")
    ap.add_argument("--te-offload", action="store_true", help="Two-stage TE <-> DiT MPS offload (88.4 GB Peak Wired, unlocks 128 GB Macs)")
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="minimax_h3_out.mp4")
    ap.add_argument("--prompt", default=(
        'integrated_multimodal_description: [Shot 1] Live-action, cinematic 35mm photography, a slow dolly-in '
        'on a rain-soaked stone street at dusk with warm glowing paper lanterns.\n\n'
        'overall_soundscape: Gentle rain pattering on stone tiles and distant muffled thunder.'
    ))
    a = ap.parse_args()

    patch_sol_h3_swiglu_for_mps(chunk_tokens=16384)
    affine_path = a.affine or os.path.join(a.adapter_dir, "adaln_affine.safetensors")
    if os.path.isfile(affine_path):
        patch_adaln_online_folding(affine_path)

    torch.set_grad_enabled(False)
    manager = ComponentsManager()
    if a.dwd:
        pipe = MiniMaxH3DWDBlocks().init_pipeline(a.model, components_manager=manager)
        load_names = ["text_encoder", "tokenizer", "processor", "audio_vae", "transformer"]
    else:
        pipe = MiniMaxH3BlocksMod().init_pipeline(a.model, components_manager=manager)
        load_names = ["text_encoder", "tokenizer", "processor", "vae", "audio_vae", "transformer"]

    pipe.load_components(names=load_names, dtype=torch.bfloat16)
    load_lakonlab_adapter(pipe, a.adapter_dir, subfolder=a.adapter, local_files_only=True)
    gc.collect()
    pipe.update_components(
        scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=12.0, max_raw_t=1.0, final_step_size_scale=0.5),
        audio_scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=3.0, max_raw_t=1.0, final_step_size_scale=0.5),
    )
    if a.te_offload:
        enable_two_stage_mps_offload(pipe)
    else:
        pipe.to("mps")
    color_encoder = RGBColorEncoder(
        use_affine_norm=True, mean=(-0.03, -0.088, -0.188), std=(0.458, 0.448, 0.45)
    ).to("mps") if a.dwd else None

    t0 = time.time()
    gen = torch.Generator("cpu").manual_seed(a.seed)
    if a.dwd:
        out = pipe(prompt=a.prompt, height=a.height, width=a.width, num_frames=a.frames,
                   num_inference_steps=a.steps, generator=gen, output=["dwd_pixels", "audio", "sampling_rate"])
        vid_t = color_encoder.decode(out["dwd_pixels"].float()).add_(1).mul_(0.5).clamp_(0, 1)
        torch.mps.synchronize()
        arr = (vid_t[0].permute(1, 2, 3, 0).cpu().numpy() * 255).round().astype(np.uint8)
        frames = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
        sr, audio = out.get("sampling_rate", 32000), out["audio"]
    else:
        out = pipe(prompt=a.prompt, height=a.height, width=a.width, num_frames=a.frames,
                   num_inference_steps=a.steps, generator=gen, output=["videos", "audio", "sampling_rate"])
        torch.mps.synchronize()
        frames, audio, sr = out["videos"][0], out["audio"], out.get("sampling_rate", 32000)

    gen_s = time.time() - t0
    silent = a.output.replace(".mp4", "_silent.mp4")
    wav = a.output.replace(".mp4", ".wav")
    export_to_video(frames, silent, fps=24)
    au = audio[0] if isinstance(audio, (list, tuple)) else audio
    au = np.squeeze(au.float().cpu().numpy() if hasattr(au, "cpu") else np.asarray(au, dtype=np.float32))
    if au.ndim == 1:
        au = np.stack([au, au], 0)
    if au.shape[0] != 2 and au.shape[-1] == 2:
        au = au.T
    pcm = (np.clip(au, -1, 1).T * 32767).astype(np.int16)
    with wave.open(wav, "wb") as wf:
        wf.setnchannels(pcm.shape[1]); wf.setsampwidth(2); wf.setframerate(int(sr)); wf.writeframes(pcm.tobytes())
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", silent, "-i", wav,
                    "-c:v", "copy", "-c:a", "aac", "-shortest", a.output], check=True)
    print(f"Saved {a.output} ({len(frames)} frames + {sr}Hz stereo) in {gen_s:.1f}s")


if __name__ == "__main__":
    main()
