"""LayoutLM question answering over OCR words and their positions. English only, so it backs up the label rules."""
from __future__ import annotations
from pathlib import Path

from .fields import Field, clean_value
from .types import Line, rows_of

QUESTIONS = {
    "document_number": "What is the invoice number?", "date": "What is the invoice date?", "due_date": "What is the due date?",
    "seller": "What is the name of the company that issued the invoice?", "buyer": "Who is the invoice billed to?",
    "total": "What is the total amount due?",
}


class LayoutLMReader:
    def __init__(self, folder: Path):
        import torch
        from transformers import AutoTokenizer, LayoutLMForQuestionAnswering
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, add_prefix_space=True)
        self.model = LayoutLMForQuestionAnswering.from_pretrained(folder, local_files_only=True).eval()

    def ask(self, question: str, lines: list[Line], size: tuple[int, int]) -> tuple[str, float, list[Line]] | None:
        words, boxes, owner = [], [], []
        w, h = size
        for l in (l for r in rows_of(lines) for l in r):
            x0, y0, x1, y1 = l.box
            step, pos = (x1 - x0) / max(1, len(l.text)), 0
            for word in l.text.split():
                pos = l.text.index(word, pos)
                b = (x0 + pos * step, y0, x0 + (pos + len(word)) * step, y1)
                pos += len(word)
                words.append(word)
                boxes.append([min(1000, max(0, int(1000 * v / s))) for v, s in zip(b, (w, h, w, h))])
                owner.append(l)
        if not words:
            return None
        enc = self.tok(question.split(), words, is_split_into_words=True, truncation="only_second", max_length=512, return_tensors="pt")
        ids, seq = enc.word_ids(0), enc.sequence_ids(0)
        bbox = [boxes[i] if s == 1 else [1000] * 4 if t == self.tok.sep_token_id else [0] * 4
                for i, s, t in zip(ids, seq, enc["input_ids"][0].tolist())]
        with self.torch.inference_mode():
            out = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], bbox=self.torch.tensor([bbox]),
                             token_type_ids=enc.get("token_type_ids", self.torch.zeros_like(enc["input_ids"])))
        ok = self.torch.tensor([s == 1 for s in seq])
        a = out.start_logits[0].masked_fill(~ok, -1e9).softmax(-1)
        b = out.end_logits[0].masked_fill(~ok, -1e9).softmax(-1)
        pair = self.torch.triu(a[:, None] * b[None, :]) - self.torch.triu(a[:, None] * b[None, :], diagonal=24)
        s, e = divmod(int(pair.argmax()), pair.shape[1])
        i, j = ids[s], ids[e]
        src = list({id(l): l for l in owner[i:j + 1]}.values())
        return " ".join(words[i:j + 1]), float(pair[s, e]), src

    def fill(self, found: dict[str, Field], lines: list[Line], size: tuple[int, int], min_score: float = 0.3) -> None:
        """Confirm fields that the labels found, and add the ones they missed."""
        for key, q in QUESTIONS.items():
            r = self.ask(q, lines, size)
            if not r or r[1] < min_score:
                continue
            value = clean_value(key, r[0])
            if value is None:
                continue
            if key in found:
                if found[key].value == value:
                    found[key].source = "labels + LayoutLM"
                    found[key].confidence = 1 - (1 - found[key].confidence) * (1 - r[1])
                continue
            conf = r[1] * min(l.confidence for l in r[2])
            found[key] = Field(key, value, r[0], conf, "LayoutLM", r[2][0].box)
