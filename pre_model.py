from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ByteDance/LatentSync-1.6",
    revision="c42c7e6c8e9c213626389fa7d9a3c444b8536353",
    local_dir="checkpoints",
    allow_patterns=["latentsync_unet.pt", "whisper/tiny.pt"],
)
snapshot_download(
    repo_id="stabilityai/sd-vae-ft-mse",
    revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
    local_dir="checkpoints/vae",
    allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
)
