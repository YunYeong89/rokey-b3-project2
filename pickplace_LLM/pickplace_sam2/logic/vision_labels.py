"""상품 id ↔ 팀원 잡기(인식) 코드 키워드 — 표는 data/vision_labels.json 한 곳

  to_keyword("cola")  → "coke"      (표에 없으면 None)
  to_id("coke")       → "cola"      (표에 없으면 None)
"""
import json
import os

import config

LABELS_FILE = os.path.join(config.DATA_DIR, "vision_labels.json")
_cache = {}


def load(path=None):
    """{상품 id: 키워드} — 키워드가 겹치면 ValueError (거꾸로 바꿀 수 없음)"""
    path = path or LABELS_FILE
    mtime = os.path.getmtime(path)
    if _cache.get(path, (None,))[0] != mtime:
        with open(path, encoding="utf-8") as f:
            labels = {str(k): str(v) for k, v in json.load(f)["labels"].items()}
        seen = {}
        for pid, kw in labels.items():
            if kw in seen:
                raise ValueError(f"{path}: 키워드 '{kw}' 가 {seen[kw]} · {pid} 두 상품에 있음")
            seen[kw] = pid
        _cache[path] = (mtime, labels)
    return dict(_cache[path][1])


def to_keyword(pid, path=None):
    return load(path).get(pid)


def to_id(keyword, path=None):
    return {kw: pid for pid, kw in load(path).items()}.get(keyword)
