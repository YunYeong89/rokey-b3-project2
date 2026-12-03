"""봉투 '담긴 모습' 사진 (로봇 place 노드 /order_photo → 웹 → 손님 화면 QR 아래)

흐름: 로봇이 마지막 상품을 넣은 뒤 봉투를 찍어 /order_photo (sensor_msgs/CompressedImage, header.frame_id = 주문 번호)
      → RobotLink → PickupService.handle_photo → normalize(다시 인코딩) → done 전이면 pending, 수령 대기면 바로 저장
      → RUNTIME/bag_photos/{photo_token}.jpg, 손님은 /api/pickup/photo/{photo_token}.jpg (client_secret 으로 받은 주소)
      → 수령 · 만료 때 삭제
사진은 부가 기능: 없거나 깨져도 주문 완료 · QR 발급은 그대로 (여기 함수는 예외를 밖으로 내지 않게 service 가 감쌈)
"""
import io
import re
import secrets
import threading
import time
from pathlib import Path

from .config import (BAG_PHOTO_DIR, PHOTO_MAX_BYTES, PHOTO_MAX_PIXELS, PHOTO_MAX_SIDE, PHOTO_PENDING_SEC,
                     PHOTO_QUALITY, PHOTO_TARGET_BYTES, PRODUCT_IMG_DIR)

TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")   # secrets.token_urlsafe(16) = 22자


def new_token():
    return secrets.token_urlsafe(16)


def valid_token(token):
    return bool(token) and TOKEN_RE.fullmatch(token) is not None


def normalize(data):
    """로봇이 보낸 JPEG/PNG 바이트 → 긴 변 ≤ PHOTO_MAX_SIDE, EXIF 없는 JPEG 바이트. 이상하면 ValueError"""
    from PIL import Image, UnidentifiedImageError
    if not data:
        raise ValueError("빈 사진")
    if len(data) > PHOTO_MAX_BYTES:
        raise ValueError(f"사진이 너무 큼 ({len(data)} bytes)")
    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"이미지가 아님 ({e})") from None
    if img.format not in ("JPEG", "PNG"):
        raise ValueError(f"지원하지 않는 형식 {img.format}")
    w, h = img.size
    if w < 16 or h < 16 or w * h > PHOTO_MAX_PIXELS:
        raise ValueError(f"사진 크기 이상 {w}x{h}")
    try:
        img.load()
    except Exception as e:
        raise ValueError(f"사진을 읽지 못함 ({e})") from None
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    img.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE), Image.LANCZOS)   # 비율 유지, 작으면 그대로
    out = b""
    for quality in (PHOTO_QUALITY, 70, 60):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)  # exif 를 넘기지 않으므로 메타데이터 없음
        out = buf.getvalue()
        if len(out) <= PHOTO_TARGET_BYTES:
            break
    return out


class BagPhotos:
    """사진 파일과 'done 전에 온 사진' 대기열. 주문 기록의 photo_token 은 PickupService 가 관리 (store.lock 안에서)"""

    def __init__(self, folder=BAG_PHOTO_DIR, pending_sec=PHOTO_PENDING_SEC):
        self.folder = Path(folder)
        self.pending_sec = pending_sec
        self.pending = {}            # order_id -> (받은 시각, jpeg)
        self.lock = threading.Lock()

    def _prune(self, now):
        for oid in [k for k, (t, _) in self.pending.items() if now - t > self.pending_sec]:
            del self.pending[oid]

    def hold(self, oid, jpeg, now=None):
        now = time.time() if now is None else now
        with self.lock:
            self._prune(now)
            self.pending[oid] = (now, jpeg)

    def take(self, oid, now=None):
        """기다리던 사진을 꺼냄 (없거나 오래됐으면 None)"""
        now = time.time() if now is None else now
        with self.lock:
            self._prune(now)
            got = self.pending.pop(oid, None)
        return got[1] if got else None

    def drop(self, oid):
        with self.lock:
            self.pending.pop(oid, None)

    def path(self, token):
        """token → 파일 경로 (형식이 틀리면 None — 경로 조작 막기)"""
        return self.folder / f"{token}.jpg" if valid_token(token) else None

    def write(self, token, jpeg):
        path = self.path(token)
        if path is None:
            raise ValueError("잘못된 사진 token")
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(jpeg)
        tmp.replace(path)          # 쓰는 도중 꺼져도 반쪽 파일이 보이지 않게

    def read(self, token):
        path = self.path(token)
        try:
            return path.read_bytes() if path else None
        except OSError:
            return None

    def delete(self, token):
        path = self.path(token)
        if path is not None:
            path.unlink(missing_ok=True)

    def purge(self, keep):
        """keep(살릴 token 집합)에 없는 사진 파일 · 쓰다 만 .tmp 를 지움 (서버 시작 때). 지운 개수"""
        if not self.folder.exists():
            return 0
        n = 0
        for p in self.folder.iterdir():
            if p.suffix in (".jpg", ".tmp") and not (p.suffix == ".jpg" and p.stem in keep):
                p.unlink(missing_ok=True)
                n += 1
        return n


# ---------------------------------------------------------------- --mock / --demo 샘플 사진
_FONTS = ("/System/Library/Fonts/AppleSDGothicNeo.ttc",
          "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc")


def _font(size):
    from PIL import ImageFont
    for f in _FONTS:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size), True
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size), False
    except TypeError:                      # Pillow < 10.1
        return ImageFont.load_default(), False


def sample_bag_photo(picked, names=None):
    """로봇 없이 화면을 확인하는 가짜 '담긴 모습' (봉투를 위에서 본 그림).
    상품 사진(static/img/products/{id}.png)이 있으면 붙이고, 없으면 이름 카드. 'SAMPLE' 표시를 넣어 실제 사진과 구분
    (로봇처럼 JPEG 바이트를 돌려줌 — 웹은 실제 사진과 똑같이 normalize 를 거침)"""
    from PIL import Image, ImageDraw
    names = names or {}
    W, H = 960, 720
    img = Image.new("RGB", (W, H), (196, 190, 178))                  # 테이블
    d = ImageDraw.Draw(img)
    bag = (90, 70, W - 90, H - 70)
    d.rounded_rectangle(bag, 28, fill=(246, 244, 238), outline=(214, 208, 196), width=10)   # 봉투 (위에서 봄)
    ids = [pid for pid, n in (picked or {}).items() for _ in range(int(n))][:12]
    cols = 4 if len(ids) > 6 else 3 if len(ids) > 2 else max(len(ids), 1)
    rows = max((len(ids) + cols - 1) // cols, 1)
    cw, ch = (bag[2] - bag[0] - 60) // cols, (bag[3] - bag[1] - 60) // rows
    font, korean = _font(26)
    palette = [(236, 112, 99), (93, 173, 226), (88, 214, 141), (245, 176, 65), (175, 122, 197), (72, 201, 176)]
    for i, pid in enumerate(ids):
        x0 = bag[0] + 30 + (i % cols) * cw
        y0 = bag[1] + 30 + (i // cols) * ch
        box = (x0 + 8, y0 + 8, x0 + cw - 8, y0 + ch - 8)
        pic = PRODUCT_IMG_DIR / f"{pid}.png"
        try:
            thumb = Image.open(pic).convert("RGBA")
            thumb.thumbnail((box[2] - box[0], box[3] - box[1]))
            img.paste(thumb, (box[0] + (box[2] - box[0] - thumb.width) // 2,
                              box[1] + (box[3] - box[1] - thumb.height) // 2), thumb)
        except (OSError, ValueError):
            d.rounded_rectangle(box, 18, fill=palette[i % len(palette)])
            label = names.get(pid, pid) if korean else pid
            d.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label, fill="white", font=font, anchor="mm")
    small, _ = _font(22)
    d.rounded_rectangle((18, 16, 196, 52), 10, fill=(40, 40, 40))
    d.text((107, 34), "SAMPLE (mock)", fill="white", font=small, anchor="mm")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()
