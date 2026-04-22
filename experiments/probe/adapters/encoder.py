from __future__ import annotations

from typing import Iterable, List, Sequence

import torch

from inferencer import InterleaveInferencer
from modeling.bagel.qwen2_navit import NaiveCache

from experiments.probe.data.media import open_frame_image
from experiments.probe.schemas import EncodedStates, ExtractionSpec, IndexedFrame, ProbeModelBundle


class ProbeBackboneAdapter:
    """Thin adapter that exposes three probe-oriented extraction semantics.

    The model helpers return raw payload dictionaries; this adapter converts
    them into `EncodedStates` so downstream code can stay agnostic to whether
    the states came from a one-shot packed forward or a cache update.
    """
    def __init__(self, bundle: ProbeModelBundle):
        self.bundle = bundle
        self.inferencer = InterleaveInferencer(
            model=bundle.model,
            vae_model=bundle.vae_model,
            tokenizer=bundle.tokenizer,
            vae_transform=bundle.vae_transform,
            vit_transform=bundle.vit_transform,
            new_token_ids=bundle.new_token_ids,
        )

    def _to_encoded_states(
        self,
        payload: dict,
        spec: ExtractionSpec,
        mode: str,
    ) -> EncodedStates:
        """Normalize raw model payloads into the experiment-side schema."""
        return EncodedStates(
            last_hidden_state=payload["last_hidden_state"],
            intermediate_hidden_states=payload["intermediate_hidden_states"],
            intermediate_hidden_layers=payload["intermediate_hidden_layers"],
            token_index_map=payload["token_index_map"],
            forward_semantics=spec.forward_semantics,
            layer_module=self.bundle.layer_module,
            mode=mode,
            metadata=payload.get("metadata", {}),
        )

    @torch.no_grad()
    def encode_static(self, frame: IndexedFrame, spec: ExtractionSpec) -> EncodedStates:
        """Encode one frame with no extra view history.

        This is the cleanest setting for existence probes because the hidden
        state depends only on the current frame and the fixed prompt.
        """
        image = open_frame_image(frame, spec.image_variant)
        sequence_plan = []
        if spec.prompt:
            sequence_plan.append({"type": "text", "text": spec.prompt})
        if spec.use_vit:
            sequence_plan.append({"type": "vit_image", "image": image, "frame_name": frame.frame_name})
        if spec.use_vae:
            sequence_plan.append(
                {
                    "type": "vae_image",
                    "image": image,
                    "frame_name": frame.frame_name,
                    "timestep": spec.timestep or 0.0,
                    "attn_mode": spec.vae_attn_mode or ("full" if (spec.timestep or 0.0) <= 0 else "noise"),
                }
            )
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            payload = self.bundle.model.forward_probe_sequence(
                sequence_plan=sequence_plan,
                tokenizer=self.bundle.tokenizer,
                new_token_ids=self.bundle.new_token_ids,
                intermediate_layer_indices=spec.layer_indices,
                vit_transform=self.bundle.vit_transform,
                vae_transform=self.bundle.vae_transform,
                vae_model=self.bundle.vae_model,
            )
        payload["metadata"]["frame_id"] = frame.frame_id
        return self._to_encoded_states(payload, spec, mode="static")

    @torch.no_grad()
    def encode_joint(self, frames: Sequence[IndexedFrame], spec: ExtractionSpec) -> EncodedStates:
        """Encode multiple views inside one packed forward pass.

        This path is useful for "joint-context" analyses where views are
        provided together instead of being appended incrementally via cache.
        """
        sequence_plan = []
        if spec.prompt:
            sequence_plan.append({"type": "text", "text": spec.prompt})

        if spec.use_vit:
            for frame_index, frame in enumerate(frames):
                sequence_plan.append(
                    {
                        "type": "vit_image",
                        "image": open_frame_image(frame, spec.image_variant),
                        "frame_name": frame.frame_name,
                        "view_id": frame_index,
                        "split_start": frame_index == 0,
                        "split_end": frame_index == len(frames) - 1,
                        "attn_mode": "full",
                    }
                )

        if spec.use_vae:
            for frame_index, frame in enumerate(frames):
                sequence_plan.append(
                    {
                        "type": "vae_image",
                        "image": open_frame_image(frame, spec.image_variant),
                        "frame_name": frame.frame_name,
                        "view_id": frame_index,
                        "split_start": frame_index == 0,
                        "split_end": frame_index == len(frames) - 1,
                        "timestep": spec.timestep or 0.0,
                        "attn_mode": spec.vae_attn_mode or ("full" if (spec.timestep or 0.0) <= 0 else "noise"),
                    }
                )

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            payload = self.bundle.model.forward_probe_sequence(
                sequence_plan=sequence_plan,
                tokenizer=self.bundle.tokenizer,
                new_token_ids=self.bundle.new_token_ids,
                intermediate_layer_indices=spec.layer_indices,
                vit_transform=self.bundle.vit_transform,
                vae_transform=self.bundle.vae_transform,
                vae_model=self.bundle.vae_model,
            )
        payload["metadata"]["frame_ids"] = [frame.frame_id for frame in frames]
        return self._to_encoded_states(payload, spec, mode="joint")

    @torch.no_grad()
    def encode_incremental(
        self,
        frames: Sequence[IndexedFrame],
        spec: ExtractionSpec,
    ) -> List[EncodedStates]:
        """Append views one by one to the KV cache and collect query states.

        The returned list can contain multiple entries per view because the
        probe may ask for both `vit` and `vae` updates. Each item is tagged in
        `metadata` with `context_size` and `modality`.
        """
        model = self.bundle.model
        prompt = spec.prompt

        past_key_values = NaiveCache(model.config.llm_config.num_hidden_layers)
        kv_lens = [0]
        ropes = [0]
        outputs: List[EncodedStates] = []
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            if prompt:
                # Prompt tokens are added once at the beginning and then stay inside
                # the cache for the remaining incremental steps.
                generation_input, kv_lens, ropes = model.prepare_prompts(
                    curr_kvlens=kv_lens,
                    curr_rope=ropes,
                    prompts=[prompt],
                    tokenizer=self.bundle.tokenizer,
                    new_token_ids=self.bundle.new_token_ids,
                )
                generation_input = {
                    key: value.to(next(model.parameters()).device) if torch.is_tensor(value) else value
                    for key, value in generation_input.items()
                }
                past_key_values = model.forward_cache_update_text(past_key_values, **generation_input)

            for context_size, frame in enumerate(frames, start=1):
                image = open_frame_image(frame, spec.image_variant)
                for modality in spec.incremental_order:
                    if modality == "vit" and spec.use_vit:
                        # Understanding-side cache update for one incoming view.
                        generation_input, kv_lens, ropes = model.prepare_vit_images(
                            curr_kvlens=kv_lens,
                            curr_rope=ropes,
                            images=[image],
                            transforms=self.bundle.vit_transform,
                            new_token_ids=self.bundle.new_token_ids,
                        )
                        generation_input = {
                            key: value.to(next(model.parameters()).device) if torch.is_tensor(value) else value
                            for key, value in generation_input.items()
                        }
                        past_key_values, payload = model.forward_cache_update_vit(
                            past_key_values,
                            intermediate_layer_indices=spec.layer_indices,
                            return_probe_outputs=True,
                            **generation_input,
                        )
                        payload["metadata"].update(
                            frame_id=frame.frame_id,
                            context_size=context_size,
                            modality=modality,
                        )
                        outputs.append(self._to_encoded_states(payload, spec, mode="incremental"))

                    if modality == "vae" and spec.use_vae:
                        # Generation-side cache update for the same view.
                        generation_input, kv_lens, ropes = model.prepare_vae_images(
                            curr_kvlens=kv_lens,
                            curr_rope=ropes,
                            images=[image],
                            transforms=self.bundle.vae_transform,
                            new_token_ids=self.bundle.new_token_ids,
                            timestep=spec.timestep or 0.0,
                        )
                        generation_input = {
                            key: value.to(next(model.parameters()).device) if torch.is_tensor(value) else value
                            for key, value in generation_input.items()
                        }
                        past_key_values, payload = model.forward_cache_update_vae(
                            self.bundle.vae_model,
                            past_key_values,
                            intermediate_layer_indices=spec.layer_indices,
                            return_probe_outputs=True,
                            **generation_input,
                        )
                        payload["metadata"].update(
                            frame_id=frame.frame_id,
                            context_size=context_size,
                            modality=modality,
                        )
                        outputs.append(self._to_encoded_states(payload, spec, mode="incremental"))

        return outputs
