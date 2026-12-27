"""TrOCR reader for handwritten lines (English and Thai checkpoints)."""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np


class TrOCR:
    def __init__(self, folder: Path):
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
        self.torch, self.name = torch, folder.name
        self.images = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = VisionEncoderDecoderModel.from_pretrained(folder, local_files_only=True).eval()

    def read(self, crops: list[np.ndarray], batch: int = 8, max_new_tokens: int = 96) -> list[tuple[str, float]]:
        out = []
        for s in range(0, len(crops), batch):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops[s:s + batch]]
            px = self.images(images=rgb, return_tensors="pt").pixel_values
            with self.torch.inference_mode():
                g = self.model.generate(px, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                                        output_scores=True, return_dict_in_generate=True)
                lp = self.model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
            ids = g.sequences[:, -lp.shape[1]:]
            pad = self.model.generation_config.pad_token_id
            for i, text in enumerate(self.tok.batch_decode(g.sequences, skip_special_tokens=True)):
                ok = self.torch.isfinite(lp[i]) & (ids[i] != pad)
                out.append((text.strip(), float(lp[i][ok].mean().exp()) if ok.any() else 0.0))
        return out
