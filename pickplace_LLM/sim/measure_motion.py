"""담는 동작이 얼마나 움직이는지 단계별로 잰다 (팔 끝 이동 mm · 관절 이동 ° · 실제 속도로 걸리는 초).
  python3 sim/measure_motion.py cola=1 cola=3 ..."""
import contextlib, io, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                                  # noqa: E402
import check_motion as C                                            # noqa: E402
import config                                                       # noqa: E402
from robot import sim_arm as SA                                     # noqa: E402


class M(C.Rec):
    """movej · movel 을 부를 때마다 [단계, 종류, 팔 끝 mm, 관절 합 °, 초] 를 적음"""

    def __init__(self):
        self.seg, self.stage = [], "그 밖"
        super().__init__()
        arm = self.arm
        for name in ("movej", "movel"):
            def wrap(fn, name=name):
                def f(p, slow=False):
                    q0, n0 = np.array(arm.q), len(self.log)
                    fn(p, slow)
                    qs = [q0] + [np.array(x[0]) for x in self.log[n0:]]
                    tcp = np.array([SA.fk(q)[:3, 3] for q in qs[::2] + qs[-1:]])
                    d = float(np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum())
                    j = float(sum(np.abs(b - a).sum() for a, b in zip(qs, qs[1:])))
                    sec = float(np.abs(qs[-1] - q0).max()) / config.VELOCITY if name == "movej" else d / config.VELOCITY
                    self.seg.append((self.stage, name, d, j, sec))
                return f
            setattr(arm, name, wrap(getattr(arm, name)))
        follow = self.follow

        def fo(pts):
            if len(pts) == 1:
                return follow(pts)
            q0, n0 = np.array(arm.q), len(self.log)
            P = [q0] + [np.array(p) for p in pts]
            follow(pts)
            qs = [q0] + [np.array(x[0]) for x in self.log[n0:]]
            tcp = np.array([SA.fk(q)[:3, 3] for q in qs[::2] + qs[-1:]])
            self.seg.append((self.stage, "이어서", float(np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum()),
                             float(sum(np.abs(b - a).sum() for a, b in zip(qs, qs[1:]))), sum(float(np.abs(b - a).max()) for a, b in zip(P, P[1:])) / config.VELOCITY))
        self.follow = fo


def run(order):
    b = M()
    items = {k: int(v) for k, v in (p.split("=") for p in order.split(","))}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        done, skipped = b.pack(items, lambda *a, **k: None)
    tot = np.array([[s[2], s[3], s[4]] for s in b.seg]).sum(0)
    by = {}
    for s in b.seg:
        by.setdefault(s[0], np.zeros(4))
        by[s[0]] += [s[2], s[3], s[4], 1]
    print(f"{order}: {sum(done.values())}/{sum(items.values())} | 팔 끝 {tot[0] / 1000:.2f}m · 관절 {tot[1]:.0f}° · {tot[2]:.0f}초 · {len(b.seg)}번 이동", flush=True)
    for k, v in by.items():
        print(f"     {k:<14} {v[0] / 1000:5.2f}m {v[1]:6.0f}° {v[2]:5.0f}초 ({v[3]:.0f}번)")
    if os.environ.get("VERBOSE"):
        for s in b.seg:
            print("        ", s[0], s[1], f"{s[2]:.0f}mm {s[3]:.0f}° {s[4]:.1f}초")
    return tot


if __name__ == "__main__":
    for o in sys.argv[1:] or ["cola=1", "cola=3", "cider=1", "cup_ramen=1", "spam_can=1", "cola=3,snack_bag=1"]:
        run(o)
