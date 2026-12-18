import pymupdf

PATH = r"D:\My_python\RAG-Multi-Corpus\datasets\Aventro Motors\pdf\About Aventro Motors.pdf"

with pymupdf.open(PATH) as doc:
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:  # 0 — текст
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    bold = bool(span["flags"] & 16)  # & — проверка бита
                    print(
                        page.number + 1,
                        round(span["size"], 1),
                        bold,
                        span["font"],
                        repr(span["text"][:50]),
                    )
