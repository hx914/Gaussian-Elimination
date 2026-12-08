
import io
import tarfile
from pathlib import Path

import pandas as pd
import requests
from scipy.io import mmread

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "datasets/dataset_list.csv")

targets = ["pivtol", "TSOPF_RS_b9_c6"]

for name in targets:

    row = df[df["dataset_name"] == name].iloc[0]

    print("\n" + "=" * 60)
    print("Dataset:", name)
    print("Matrix Size:", row["matrix_size"])
    print("=" * 60)

    try:
        response = requests.get(
            row["source_url"], timeout=120
        )
        response.raise_for_status()

        with tarfile.open(
            fileobj=io.BytesIO(response.content),
            mode="r:gz"
        ) as archive:

            for member in archive.getmembers():

                if not member.isfile():
                    continue

                if not member.name.lower().endswith(".mtx"):
                    continue

                print("\nFile:", member.name)

                try:
                    with archive.extractfile(member) as file:
                        raw = file.read()

                    print(
                        "Header:",
                        raw.splitlines()[0].decode()
                    )

                    matrix = mmread(io.BytesIO(raw))

                    print("Shape:", matrix.shape)
                    print("Data Type:", matrix.dtype)

                except Exception as error:
                    print("Read Error:", error)

    except Exception as error:
        print("Download Error:", error)

print("\nINSPECTION COMPLETED")
