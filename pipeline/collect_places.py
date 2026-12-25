"""Step 1. Download shops, offices and other places around each city from Overture Maps.

Overture publishes a new open release every month. Only the parts of the file that
cover our cities are read, so this takes about a minute. Run it with:
    python pipeline/collect_places.py
"""

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

RELEASE = "2026-12-16.0"
BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
FOLDER = f"release/{RELEASE}/theme=places/type=place/"
HERE = Path(__file__).parent
CITIES = json.loads((HERE.parent / "data" / "cities.json").read_text())
REACH_KM = 21


class RemoteFile(io.RawIOBase):
    """Lets the parquet reader fetch only the bytes it needs."""

    def __init__(self, name, size):
        self.name, self.size, self.at = name, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + {0: 0, 1: self.at, 2: self.size}[whence]
        return self.at

    def read(self, count=-1):
        count = self.size - self.at if count < 0 else count
        if count == 0:
            return b""
        for attempt in range(4):
            try:
                reply = requests.get(BUCKET + self.name, timeout=60,
                                     headers={"Range": f"bytes={self.at}-{self.at + count - 1}"})
                reply.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
        self.at += len(reply.content)
        return reply.content


def city_boxes():
    boxes = []
    for city in CITIES.values():
        dx = REACH_KM / (111.32 * np.cos(np.radians(city["lat"])))
        dy = REACH_KM / 110.57
        boxes.append((city["lon"] - dx, city["lat"] - dy, city["lon"] + dx, city["lat"] + dy))
    return np.array(boxes)


BOXES = city_boxes()


def open_file(file):
    return pq.ParquetFile(pa.PythonFile(RemoteFile(*file), "r"))


def parts_to_read(file):
    """The row groups of one file that touch any of our cities."""
    info = open_file(file).metadata
    columns = {info.row_group(0).column(i).path_in_schema: i for i in range(info.num_columns)}
    parts = []
    for part in range(info.num_row_groups):
        edge = {side: info.row_group(part).column(columns[f"bbox.{side}"]).statistics
                for side in ("xmin", "ymin", "xmax", "ymax")}
        touches = ((BOXES[:, 0] <= edge["xmax"].max) & (BOXES[:, 2] >= edge["xmin"].min)
                   & (BOXES[:, 1] <= edge["ymax"].max) & (BOXES[:, 3] >= edge["ymin"].min))
        if touches.any():
            parts.append((file, part))
    return parts


def read_part(job):
    file, part = job
    table = open_file(file).read_row_group(part, columns=["bbox", "basic_category", "addresses"])
    box = table["bbox"].combine_chunks()
    lon = box.field("xmin").to_numpy(zero_copy_only=False)
    lat = box.field("ymin").to_numpy(zero_copy_only=False)
    inside = ((lon[:, None] >= BOXES[:, 0]) & (lon[:, None] <= BOXES[:, 2])
              & (lat[:, None] >= BOXES[:, 1]) & (lat[:, None] <= BOXES[:, 3])).any(1)
    rows = table.filter(pa.array(inside))
    address = [(a[0].get("freeform") or "") if a else "" for a in rows["addresses"].to_pylist()]
    return pd.DataFrame({"lat": lat[inside], "lon": lon[inside],
                         "category": rows["basic_category"].to_pylist(), "address": address})


def main():
    listing = requests.get(BUCKET, params={"list-type": "2", "prefix": FOLDER}, timeout=30).text
    files = list(zip(re.findall("<Key>([^<]+)", listing), map(int, re.findall(r"<Size>(\d+)", listing))))
    with ThreadPoolExecutor(12) as pool:
        jobs = [job for jobs in pool.map(parts_to_read, files) for job in jobs]
        places = pd.concat(pool.map(read_part, jobs), ignore_index=True)
    out = HERE.parent / "raw" / "places.parquet"
    out.parent.mkdir(exist_ok=True)
    places.to_parquet(out, index=False)
    print(f"{len(places):,} places saved to {out}")


if __name__ == "__main__":
    main()
