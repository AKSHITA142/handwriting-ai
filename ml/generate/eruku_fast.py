"""Faster Eruku inference: same model weights and maths, different loop.

Eruku's own `generate()` (modeling_eruku.py) is slow for three reasons:
1. "CFG" runs T5 twice per step, but with drop_text = drop_img = False both passes are the
   identical computation, so uncond + (cond - uncond) * s == cond. One pass gives the same result.
2. No cache: every step re-runs the T5 encoder and the decoder over the whole sequence
   (style + everything generated so far), so cost grows with the square of the length.
   Here the encoder runs once and the decoder uses its key/value cache (one new token per step).
3. Batch size 1 (`.item()`). Here several lines that share one style reference run together.

`check_against_original()` verifies the outputs match Eruku's own loop.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

ERUKU_H = 64
MAX_REF_WIDTH = 2048          # px at height 64; longer references are cropped


def token_budget(text: str) -> int:
    """Upper bound on generated strips (8 px each): stops a runaway line."""
    return min(512, 8 * len(text) + 32)


@dataclass
class RawLine:
    image: Image.Image
    stopped: bool              # True = Eruku emitted its end signal (not cut by the budget)
    strips: int


class FastEruku:
    def __init__(self, model, fp16: bool = False):
        self.m = model.eval()
        self.dev = next(model.parameters()).device
        self.fp16 = fp16 and self.dev.type == "cuda"

    # ---- style ----------------------------------------------------------------------------
    @torch.inference_mode()
    def style_latents(self, img: Image.Image, sample: bool = True, max_width: int = MAX_REF_WIDTH) -> torch.Tensor:
        """Reference image -> (1, L, 8) VAE latents, exactly like get_model_inputs()."""
        img = img.convert("RGB")
        w, h = img.size
        img = img.resize((max(64, round(w * ERUKU_H / h)), ERUKU_H), Image.LANCZOS)
        if img.width > max_width:
            img = img.crop((0, 0, max_width, ERUKU_H))
        x = T.ToTensor()(img).to(self.dev)[None]
        dist = self.m.vae.encode(self.m.normalize(x).float()).latent_dist
        z = dist.sample() if sample else dist.mode()                  # (1, 1, 8, W/8)
        sl = max(64, min(img.width, z.shape[-1] * 8)) // 8
        return z[0, :, :, :sl].permute(2, 1, 0).reshape(1, sl, 8)    # 'c h w -> w (h c)'

    # ---- generation -----------------------------------------------------------------------
    def _t5(self, **kw):
        if self.fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                return self.m.T5(**kw)
        return self.m.T5(**kw)

    @torch.inference_mode()
    def generate(self, style: torch.Tensor, texts: list[str], max_new_tokens: int | None = None,
                 style_text: str = "", guidance: float = 1.0) -> list[RawLine]:
        """Write every text in `texts` with the same style latents (1, L, 8), in one batch.

        style_text: what the reference line says. With it Eruku can match each letter to its shape in
            the picture; it must be exactly what is written there. Eruku then marks the start of the new
            text itself, like in its own generate().
        guidance: > 1 pushes the writing towards the asked text (classifier-free guidance on the text).
            Eruku's generate() never does this: its two passes are identical unless drop_text is set.
        Defaults give exactly the live site's behaviour.
        """
        m, B = self.m, len(texts)
        steps = max_new_tokens or max(token_budget(t) for t in texts)
        budgets = torch.tensor([min(steps, token_budget(t)) for t in texts], device=self.dev)

        enc = m.tokenizer([f"{style_text}<sog>{t}" for t in texts], padding=True, return_tensors="pt").to(self.dev)
        encoder_outputs, mask = self._t5_encoder(enc), enc.attention_mask
        guided = guidance != 1.0
        if guided:                                       # second half of the batch: same style, no text
            blank = m.uncond_embedding.weight[None].expand(B, mask.shape[1], -1)
            no_text = self._t5_encoder(None, blank, mask)
            encoder_outputs.last_hidden_state = torch.cat(
                [encoder_outputs.last_hidden_state, no_text.last_hidden_state])
            mask = torch.cat([mask, mask])

        def twice(x):
            return torch.cat([x, x]) if guided else x

        def last(out):
            h = out.logits[:, -1:].float()
            return h[B:] + (h[:B] - h[B:]) * guidance if guided else h

        sos = m.sos.weight[None].expand(B, 1, -1)
        sog = m.sog.weight[None].expand(B, 1, -1)
        # get_model_inputs() appends an all-ones "SOG placeholder" column after the style
        style = torch.cat([style, torch.ones(1, 1, style.shape[-1], device=self.dev)], dim=1)
        prefix = [sos, m.query_emb(style.expand(B, -1, -1))] + ([] if style_text else [sog])
        out = self._t5(encoder_outputs=encoder_outputs, attention_mask=mask,
                       decoder_inputs_embeds=twice(torch.cat(prefix, dim=1)), use_cache=True)
        past, h = out.past_key_values, last(out)

        latents, specials = [], []
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        n_done = torch.zeros(B, dtype=torch.long, device=self.dev)      # strips each line produced
        for i in range(steps):
            special = m.t5_to_special(h).argmax(-1)[:, 0]               # 0 SOG, 1 EOG, 2 IMG
            vae = m.t5_to_vae(h)                                         # (B, 1, 8)
            latents.append(vae)
            specials.append(special)
            n_done = torch.where(done, n_done, n_done + 1)
            done = done | (special == 1) | (n_done >= budgets)
            if bool(done.all()):
                break
            nxt = torch.where((special == 0)[:, None, None], sog, m.query_emb(vae))
            out = self._t5(encoder_outputs=encoder_outputs, attention_mask=mask,
                           decoder_inputs_embeds=twice(nxt), past_key_values=past, use_cache=True)
            past, h = out.past_key_values, last(out)

        lat = torch.cat(latents, dim=1)                                  # (B, steps, 8)
        spc = torch.stack(specials, dim=1)                               # (B, steps)
        results = []
        for b in range(B):
            n = int(n_done[b])
            first = 0
            if style_text:                                               # the start mark is not writing
                sogs = (spc[b, :n] == 0).nonzero()
                first = min(int(sogs[0]) + 1 if len(sogs) else 0, n - 1)
            z = m.z_rearrange(lat[b:b + 1, first:n])                     # (1, 1, 8, n)
            img = torch.clamp(m.vae.decode(z.float()).sample, -1, 1)
            results.append(RawLine(self._to_pil(img), bool(spc[b, n - 1] == 1), n))
        return results

    def _t5_encoder(self, enc, embeds=None, mask=None):
        kw = (dict(input_ids=enc.input_ids, attention_mask=enc.attention_mask) if embeds is None
              else dict(inputs_embeds=embeds, attention_mask=mask))
        if self.fp16:
            with torch.autocast("cuda", dtype=torch.float16):
                return self.m.T5.encoder(**kw)
        return self.m.T5.encoder(**kw)

    def _to_pil(self, img: torch.Tensor) -> Image.Image:
        img = self.m._trim_white(img)
        arr = ((img + 1) * 127.5).byte().squeeze().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] != 3 else np.transpose(arr, (1, 2, 0))
        return Image.fromarray(arr).convert("L")

    # ---- verification ---------------------------------------------------------------------
    @torch.inference_mode()
    def check_against_original(self, ref: Image.Image, text: str) -> dict:
        """Same style latents through Eruku's own generate() and through this loop."""
        style = self.style_latents(ref, sample=False)
        t0 = time.time()
        orig, _ = self.m.generate(decoder_inputs_embeds_vae=torch.cat(
            [style, torch.ones(1, 1, 8, device=self.dev)], dim=1),               # + SOG placeholder
            style_text=[""], gen_text=[text], cfg_scale=1.0, max_new_tokens=token_budget(text))
        t_orig = time.time() - t0
        t0 = time.time()
        fast = self.generate(style, [text])[0]
        t_fast = time.time() - t0
        a = np.array(self._to_pil(orig), dtype=np.float32)
        b = np.array(fast.image, dtype=np.float32)
        same_size = a.shape == b.shape
        diff = float(np.abs(a - b).mean()) if same_size else float("nan")
        return {"original_s": round(t_orig, 1), "fast_s": round(t_fast, 1), "same_size": same_size,
                "mean_pixel_diff": round(diff, 2), "orig_img": self._to_pil(orig), "fast_img": fast.image}
