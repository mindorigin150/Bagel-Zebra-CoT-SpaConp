from __future__ import annotations

import os
from pathlib import Path

import torch
from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch

from data.data_utils import add_special_tokens
from data.transforms import ImageTransform
from modeling.autoencoder import load_ae
from modeling.bagel import (
    Bagel,
    BagelConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer

from experiments.probe.schemas import ProbeModelBundle


def resolve_weights_path(model_path: Path, weights_name: str | None) -> Path:
    """Resolve the checkpoint file used by probe extraction.

    The probe code should not need to know whether a run exported
    `model_bf16.safetensors` or `ema.safetensors`; that policy lives here.
    """
    if weights_name:
        candidate = model_path / weights_name
        if candidate.is_file():
            return candidate
    for filename in ("model_bf16.safetensors", "ema.safetensors"):
        candidate = model_path / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Unable to find weights under {model_path}")


def load_probe_model_bundle(
    model_path: str | Path,
    weights_name: str | None = None,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    **_: object,
) -> ProbeModelBundle:
    """Load the frozen Bagel stack together with tokenizer and transforms.

    The probe pipeline always forces `Qwen2MoTDecoderLayer` because the current
    checkpoints are interpreted with that layer type in the normal app path.
    """
    model_path = Path(model_path).resolve()
    weights_path = resolve_weights_path(model_path, weights_name)

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))
    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        # Probe experiments currently target the standard 64x64 latent-grid
        # checkpoints used by the repository inference path.
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
        # Probe extraction never uses the generation-side SmoothAP descriptor
        # head. Some released checkpoints do not contain weights for this
        # module, which would otherwise leave meta tensors behind during
        # `load_checkpoint_and_dispatch`.
        if hasattr(model, "gen_refine_conv"):
            model.gen_refine_conv = torch.nn.Identity()

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    if device_map == "auto" and torch.cuda.device_count() == 0:
        # Keep the loader usable in CPU-only environments, even if extraction
        # will be slow. This also makes offline inspection scripts easier to run.
        inferred_device_map = {"": "cpu"}
    elif device_map == "auto":
        inferred_device_map = infer_auto_device_map(
            model,
            max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
            no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
        )
    else:
        inferred_device_map = device_map

    same_device_modules = [
        "language_model.model.embed_tokens",
        "time_embedder",
        "latent_pos_embed",
        "vae2llm",
        "llm2vae",
        "connector",
        "vit_pos_embed",
    ]

    if isinstance(inferred_device_map, dict):
        # Match the repository inference path exactly. In multi-GPU mode we
        # only rewrite keys that already exist in the inferred device map.
        # Adding brand-new keys here can leave some modules on meta tensors.
        if torch.cuda.device_count() <= 1:
            first_device = inferred_device_map.get(same_device_modules[0], "cuda:0")
            for key in same_device_modules:
                if key in inferred_device_map:
                    inferred_device_map[key] = first_device
                else:
                    inferred_device_map[key] = "cuda:0"
        else:
            first_device = inferred_device_map.get(same_device_modules[0])
            for key in same_device_modules:
                if key in inferred_device_map:
                    inferred_device_map[key] = first_device

    torch_dtype = getattr(torch, dtype)
    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=str(weights_path),
        device_map=inferred_device_map,
        offload_buffers=True,
        offload_folder="offload",
        dtype=torch_dtype,
        force_hooks=True,
    ).eval()

    if torch.cuda.is_available():
        vae_device = "cuda:0"
        vae_model = vae_model.to(device=vae_device, dtype=torch_dtype).eval()
    else:
        vae_device = "cpu"
        vae_model = vae_model.to(device=vae_device).eval()

    return ProbeModelBundle(
        model=model,
        vae_model=vae_model,
        vae_device=vae_device,
        tokenizer=tokenizer,
        vit_transform=vit_transform,
        vae_transform=vae_transform,
        new_token_ids=new_token_ids,
        model_path=model_path,
        weights_path=weights_path,
        layer_module=llm_config.layer_module,
        num_hidden_layers=llm_config.num_hidden_layers,
        hidden_size=llm_config.hidden_size,
    )
