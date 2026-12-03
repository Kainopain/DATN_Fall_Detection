"""Tìm CSV FallVision trùng tên / trùng nội dung giữa các archive (rủi ro rò rỉ + nhiễu nhãn).

    python scripts/audit_fallvision_dupes.py  → reports/metrics/fallvision_duplicates.csv
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT  # noqa: E402
from src.dataset.fallvision import list_csvs, parse_archive  # noqa: E402


def main() -> None:
    rows = []
    for f in list_csvs():
        info = parse_archive(f)
        rows.append({"path": str(f.relative_to(ROOT)), "name": f.name, "archive": info["archive"],
                     "label": info["label"], "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                     "bytes": f.stat().st_size})
    df = pd.DataFrame(rows)
    by_name = df.groupby("name").agg(n=("path", "size"), archives=("archive", lambda s: " ".join(sorted(s))),
                                     labels=("label", lambda s: "".join(map(str, sorted(set(s))))),
                                     hashes=("sha256", "nunique"))
    dn = by_name[by_name.n > 1]
    by_hash = df[df.bytes > 0].groupby("sha256").agg(n=("path", "size"),
                                                     archives=("archive", lambda s: " ".join(sorted(s))),
                                                     labels=("label", lambda s: "".join(map(str, sorted(set(s))))),
                                                     names=("name", lambda s: " ".join(sorted(set(s)))))
    dh = by_hash[by_hash.n > 1]
    print(f"Tệp: {len(df)}")
    print(f"Tên trùng: {len(dn)} tên ({int(dn.n.sum())} tệp); trong đó khác nội dung: {int((dn.hashes > 1).sum())}; "
          f"trùng tên mà khác nhãn fall/no-fall: {int((dn.labels == '01').sum())}")
    print(f"Nội dung trùng y hệt: {len(dh)} nhóm ({int(dh.n.sum())} tệp); "
          f"trong đó cùng nội dung mà khác nhãn: {int((dh.labels == '01').sum())}")
    print("Ví dụ tên trùng:\n", dn.head(8).to_string())
    print("Ví dụ nội dung trùng:\n", dh.head(8).to_string())
    out = ROOT / "reports" / "metrics" / "fallvision_duplicates.csv"
    df.merge(by_hash[["n"]].rename(columns={"n": "n_same_content"}), left_on="sha256", right_index=True) \
      .merge(by_name[["n"]].rename(columns={"n": "n_same_name"}), left_on="name", right_index=True) \
      .to_csv(out, index=False, encoding="utf-8")
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
