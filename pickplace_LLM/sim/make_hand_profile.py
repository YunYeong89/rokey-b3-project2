"""RG2 · 손목 카메라 메시 → 실제 로봇 코드가 쓰는 손 크기 표 (pickplace_sam3/data/hand_profile.json). 메시는 이 PC 에서만 필요.
  python3 sim/make_hand_profile.py
벌린 폭마다, 도구 z 5mm 조각의 [z0, z1, x 최소, x 최대, y 최소, y 최대] (mm, TCP 기준 — x 가 손가락이 닫히는 방향)"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import photo_sim                                                    # noqa: E402,F401
import numpy as np                                                  # noqa: E402
import motion_plan as MP                                            # noqa: E402
from check_motion import FILE                                       # noqa: E402

pl = MP.Planner(json.load(open(FILE, encoding="utf-8")))
out = {}
for w in range(0, 111, 5):
    P, rows = pl.hand_cloud(float(w)), []
    for z in range(-270, 30, 5):
        Q = P[(P[:, 2] >= z) & (P[:, 2] < z + 5)]
        for part in (Q[Q[:, 1] < 45], Q[Q[:, 1] >= 45]):            # 손 · 카메라를 따로 (한 상자로 묶으면 너무 커짐)
            if len(part) >= 3:
                lo, hi = part.min(0), part.max(0)
                rows.append([z, z + 5] + [round(float(v), 1) for v in (lo[0] - 2, hi[0] + 2, lo[1] - 2, hi[1] + 2)])
    out[str(w)] = rows
path = os.path.join(photo_sim.PP_DIR, "data", "hand_profile.json")
json.dump({"_설명": "손(RG2 · 손목 카메라) 크기 표 — sim/make_hand_profile.py 로 만듦. TCP 기준 mm, 벌린 폭별 [z0, z1, x0, x1, y0, y1]", "widths": out},
          open(path, "w", encoding="utf-8"), ensure_ascii=False)
print(path, {k: len(v) for k, v in out.items()})
print([r for r in out["80"] if r[0] >= -60], [r for r in out["80"] if r[0] < -170][:6])
