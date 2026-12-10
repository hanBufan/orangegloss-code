"""Anonymous text-only download of Lacito/pangloss (config japh1234) from Hugging Face.

The parquet files carry ~4 GB of audio; DuckDB reads only the text columns by HTTP range requests.
No token and no user details are sent. Output: data/external/pangloss_japhug/{split}.parquet
Usage: python silver/japhug_download_pangloss.py
"""
import os
from pathlib import Path
import duckdb

OUT = (Path(os.environ.get("GLOSS_WORK", ".")).resolve() / "data") / "external" / "pangloss_japhug"
BASE = "https://huggingface.co/datasets/Lacito/pangloss/resolve/main/japh1234"
FILES = {"train": [f"train-{i:05d}-of-00007.parquet" for i in range(7)],
         "validation": ["validation-00000-of-00001.parquet"], "test": ["test-00000-of-00001.parquet"]}

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
OUT.mkdir(parents=True, exist_ok=True)
for split, files in FILES.items():
    dst = OUT / f"{split}.parquet"
    if dst.exists():
        continue
    urls = ", ".join(f"'{BASE}/{f}'" for f in files)
    con.execute(f"""COPY (SELECT path, sentence, doctype, speaker, "translation:fr" AS translation_fr,
                    "translation:zh" AS translation_zh, '{split}' AS split, filename AS hf_file,
                    file_row_number AS hf_row
                    FROM read_parquet([{urls}], filename=true, file_row_number=true))
                    TO '{dst}' (FORMAT parquet)""")
    print(split, con.execute(f"SELECT count(*) FROM '{dst}'").fetchone()[0], flush=True)
