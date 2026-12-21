"""Helpers for ingest tests: deterministic minimal PDF builder (no binary fixtures)."""


def _escape(s: str) -> str:
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_pdf(page_texts: list[str]) -> bytes:
    n = len(page_texts)
    kids = [4 + 2 * i for i in range(n)]
    objs: dict[int, bytes] = {
        1: b"<</Type /Catalog /Pages 2 0 R>>",
        2: (
            "<</Type /Pages /Kids [" + " ".join(f"{k} 0 R" for k in kids) + f"] /Count {n}>>"
        ).encode(),
        3: b"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>",
    }
    for i, pt in enumerate(page_texts):
        page_num = 4 + 2 * i
        content_num = page_num + 1
        objs[page_num] = (
            f"<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_num} 0 R /Resources <</Font <</F1 3 0 R>>>>>>"
        ).encode()
        ops = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
        for line in pt.split("\n"):
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops)
        objs[content_num] = (f"<</Length {len(stream)}>>\nstream\n{stream}\nendstream").encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n".encode() + objs[num] + b"\nendobj\n"
    xref_pos = len(out)
    maxnum = max(objs)
    out += f"xref\n0 {maxnum + 1}\n".encode() + b"0000000000 65535 f \n"
    for num in range(1, maxnum + 1):
        out += f"{offsets[num]:010d} 00000 n \n".encode()
    out += (f"trailer\n<</Size {maxnum + 1} /Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF").encode()
    return bytes(out)
