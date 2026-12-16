"""
Reactions - efek webcam yang dipicu gestur tangan.

Gestur:
  Dua tangan membentuk hati  -> Love        (hati melayang naik)
  Jempol ke atas             -> Fireworks   (kembang api)
  Tanda "rock" (jari 2 & 5)  -> Laser Show  (sinar laser neon)
  Telapak tangan terbuka     -> Starry Rain (hujan bintang)

Orang di depan kamera tetap tampil di depan efek (segmentasi) dan diberi
glow outline sesuai warna efek yang aktif.

Tombol:  q / ESC keluar | 1-4 paksa efek | 0 kembali otomatis
         m mirror on/off | d overlay debug | i balik mask | s simpan screenshot

Install:  pip install opencv-python mediapipe numpy
(Memakai MediaPipe Tasks API: jalan di mediapipe versi baru & Python 3.13.
 Model .task/.tflite diunduh otomatis ke folder 'models' saat pertama jalan.)
Jalankan: python reactions.py [--camera 0] [--width 960] [--height 540]
"""
import argparse
import math
import os
import random
import time
import urllib.request

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # biar efek tetap bisa dites tanpa mediapipe
    mp = None

# ----------------------------------------------------------------------------
# Gestur
# ----------------------------------------------------------------------------
WRIST, THUMB_TIP, THUMB_IP, THUMB_MCP = 0, 4, 3, 2
INDEX_TIP, INDEX_PIP = 8, 6
MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP = 12, 10, 9
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP, PINKY_MCP = 20, 18, 17


def _d(p, a, b):
    return float(np.linalg.norm(p[a] - p[b]))


def hand_size(p):
    return max(_d(p, WRIST, MIDDLE_MCP), 1e-6)


def finger_states(p):
    """Kembalikan (thumb, index, middle, ring, pinky) -> True jika terentang."""
    def ext(tip, pip):
        return _d(p, WRIST, tip) > _d(p, WRIST, pip) * 1.08

    thumb = _d(p, THUMB_TIP, PINKY_MCP) > _d(p, THUMB_IP, PINKY_MCP) * 1.04
    return (thumb, ext(INDEX_TIP, INDEX_PIP), ext(MIDDLE_TIP, MIDDLE_PIP),
            ext(RING_TIP, RING_PIP), ext(PINKY_TIP, PINKY_PIP))


def classify_single(p):
    """p: array (21, 2) koordinat ternormalisasi. Return nama gestur / None."""
    th, ix, mi, ri, pi = finger_states(p)
    size = hand_size(p)
    if th and not (ix or mi or ri or pi):
        # jempol harus mengarah ke atas
        if p[THUMB_TIP][1] < p[THUMB_MCP][1] - 0.6 * size:
            return "thumbs_up"
    if ix and pi and not mi and not ri:
        return "rock"
    if th and ix and mi and ri and pi:
        return "open"
    return None


def is_heart_pair(a, b):
    """Dua tangan membentuk hati: ujung jempol & ujung telunjuk saling dekat."""
    s = (hand_size(a) + hand_size(b)) / 2
    thumbs = float(np.linalg.norm(a[THUMB_TIP] - b[THUMB_TIP]))
    index = float(np.linalg.norm(a[INDEX_TIP] - b[INDEX_TIP]))
    return thumbs < 0.9 * s and index < 1.1 * s


def detect_gesture(hands):
    """hands: list array (21,2). Return efek yang diminta atau None."""
    for i in range(len(hands)):
        for j in range(i + 1, len(hands)):
            if is_heart_pair(hands[i], hands[j]):
                return "love"
    votes = {}
    for h in hands:
        g = classify_single(h)
        if g:
            votes[g] = votes.get(g, 0) + 1
    for g, effect in (("thumbs_up", "fireworks"), ("rock", "laser"), ("open", "rain")):
        if g in votes:
            return effect
    return None


# ----------------------------------------------------------------------------
# Efek
# ----------------------------------------------------------------------------
def _heart_poly():
    t = np.linspace(0, 2 * math.pi, 40)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x, y], 1) / 17.0


HEART = _heart_poly()


class Effect:
    name = "?"
    glow = (255, 255, 255)      # warna BGR glow outline
    tint = (0, 0, 0)            # warna BGR tint background
    tint_strength = 0.0
    fade_in, fade_out = 4.0, 2.0
    additive = True             # False -> digambar solid (alpha-blend), bukan ditambahkan

    def __init__(self):
        self.k = 0.0            # 0..1, seberapa terlihat

    def step(self, dt, active):
        rate = self.fade_in if active else self.fade_out
        self.k = min(1.0, self.k + rate * dt) if active else max(0.0, self.k - rate * dt)

    def update(self, dt, w, h, active):
        raise NotImplementedError

    def draw(self, layer):
        raise NotImplementedError


class Love(Effect):
    name = "Love"
    additive = False
    glow = (200, 120, 255)
    tint = (200, 170, 255)
    tint_strength = 0.28

    def __init__(self):
        super().__init__()
        self.hearts = []
        self.acc = 0.0

    def update(self, dt, w, h, active):
        if active:
            self.acc += dt * 22
            while self.acc >= 1:
                self.acc -= 1
                size = random.uniform(14, 46)
                self.hearts.append({
                    "x": random.uniform(0, w), "y": h + size,
                    "vy": random.uniform(80, 220), "size": size,
                    "ph": random.uniform(0, 6.28), "sw": random.uniform(10, 40),
                    "col": random.choice([(60, 60, 235), (140, 90, 255), (200, 120, 255), (120, 80, 230)]),
                })
        for hh in self.hearts:
            hh["y"] -= hh["vy"] * dt
            hh["ph"] += dt * 3
        self.hearts = [x for x in self.hearts if x["y"] > -60]

    def draw(self, layer):
        for hh in self.hearts:
            cx = hh["x"] + math.sin(hh["ph"]) * hh["sw"]
            pts = (HEART * hh["size"] + (cx, hh["y"])).astype(np.int32)
            cv2.fillPoly(layer, [pts], hh["col"], cv2.LINE_AA)
            hi = (HEART[:12] * hh["size"] * 0.35 + (cx - hh["size"] * 0.25, hh["y"] - hh["size"] * 0.3))
            cv2.polylines(layer, [hi.astype(np.int32)], False,
                          tuple(min(255, c + 90) for c in hh["col"]), 1, cv2.LINE_AA)


class Fireworks(Effect):
    name = "Fireworks"
    glow = (80, 200, 255)
    tint = (40, 20, 25)
    tint_strength = 0.55

    PALETTE = [(60, 60, 255), (60, 200, 255), (80, 255, 120), (255, 160, 60),
               (255, 80, 220), (255, 255, 255), (60, 120, 255)]

    def __init__(self):
        super().__init__()
        self.rockets, self.sparks = [], []
        self.acc = 0.0
        self.w = self.h = 1

    def update(self, dt, w, h, active):
        self.w, self.h = w, h
        if active:
            self.acc += dt * 2.2
            while self.acc >= 1:
                self.acc -= 1
                self.rockets.append({
                    "x": random.uniform(0.1, 0.9) * w, "y": float(h),
                    "vx": random.uniform(-30, 30), "vy": -random.uniform(0.9, 1.25) * h * 0.95,
                    "ty": random.uniform(0.15, 0.5) * h, "col": random.choice(self.PALETTE),
                })
        for r in self.rockets:
            r["px"], r["py"] = r["x"], r["y"]
            r["x"] += r["vx"] * dt
            r["y"] += r["vy"] * dt
        alive = []
        for r in self.rockets:
            if r["y"] <= r["ty"]:
                self._burst(r)
            else:
                alive.append(r)
        self.rockets = alive
        for s in self.sparks:
            s["px"], s["py"] = s["x"], s["y"]
            s["vy"] += 160 * dt
            s["vx"] *= 1 - 0.8 * dt
            s["vy"] *= 1 - 0.5 * dt
            s["x"] += s["vx"] * dt
            s["y"] += s["vy"] * dt
            s["life"] -= dt
        self.sparks = [s for s in self.sparks if s["life"] > 0]

    def _burst(self, r):
        n = random.randint(50, 80)
        base = r["col"]
        alt = random.choice(self.PALETTE)
        speed = random.uniform(120, 260)
        for i in range(n):
            a = 2 * math.pi * i / n + random.uniform(-0.05, 0.05)
            v = speed * random.uniform(0.6, 1.0)
            self.sparks.append({
                "x": r["x"], "y": r["y"], "px": r["x"], "py": r["y"],
                "vx": math.cos(a) * v, "vy": math.sin(a) * v,
                "life": random.uniform(0.9, 1.6), "max": 1.6,
                "col": base if i % 2 else alt,
            })

    def draw(self, layer):
        for r in self.rockets:
            cv2.line(layer, (int(r["px"]), int(r["py"])), (int(r["x"]), int(r["y"])),
                     (200, 230, 255), 2, cv2.LINE_AA)
        for s in self.sparks:
            f = max(0.0, min(1.0, s["life"] / 1.0)) * self.k
            col = tuple(int(c * f) for c in s["col"])
            cv2.line(layer, (int(s["px"]), int(s["py"])), (int(s["x"]), int(s["y"])), col, 2, cv2.LINE_AA)


class LaserShow(Effect):
    name = "Laser Show"
    glow = (255, 255, 120)
    tint = (30, 15, 20)
    tint_strength = 0.6
    fade_in, fade_out = 5.0, 3.0

    def __init__(self):
        super().__init__()
        self.t = 0.0
        self.w = self.h = 1

    def update(self, dt, w, h, active):
        self.t += dt
        self.w, self.h = w, h

    def draw(self, layer):
        w, h, t = self.w, self.h, self.t
        emitters = [(0, 0), (w * 0.5, 0), (w, 0), (0, h * 0.5), (w, h * 0.5), (w * 0.25, h), (w * 0.75, h)]
        L = int(math.hypot(w, h)) * 2
        for i, (ex, ey) in enumerate(emitters):
            for j in range(2):
                ang = math.sin(t * (0.9 + 0.17 * i) + i * 1.3 + j * 2.1) * 1.1
                base = math.atan2(h * 0.5 - ey, w * 0.5 - ex)
                a = base + ang
                hue = int(((t * 40 + i * 25 + j * 70) % 180))
                bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
                col = tuple(int(c * self.k) for c in bgr)
                p2 = (int(ex + math.cos(a) * L), int(ey + math.sin(a) * L))
                cv2.line(layer, (int(ex), int(ey)), p2, col, 2, cv2.LINE_AA)
        # glow: blur di resolusi kecil lalu ditambahkan
        small = cv2.resize(layer, (w // 4, h // 4))
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h))
        cv2.add(layer, glow, layer)


class StarryRain(Effect):
    name = "Starry Rain"
    glow = (255, 190, 120)
    tint = (120, 60, 30)
    tint_strength = 0.45

    def __init__(self):
        super().__init__()
        self.stars = []
        self.acc = 0.0
        self.t = 0.0

    def update(self, dt, w, h, active):
        self.t += dt
        if active:
            self.acc += dt * 60
            while self.acc >= 1:
                self.acc -= 1
                big = random.random() < 0.18
                self.stars.append({
                    "x": random.uniform(-0.2 * h, w), "y": -10.0,
                    "v": random.uniform(260, 620) * (0.8 if big else 1.0),
                    "len": random.uniform(14, 40), "big": big,
                    "size": random.uniform(6, 13) if big else 0,
                    "ph": random.uniform(0, 6.28),
                    "col": random.choice([(255, 255, 255), (255, 220, 170), (255, 170, 120), (255, 240, 200)]),
                })
        for s in self.stars:
            s["x"] += s["v"] * 0.28 * dt
            s["y"] += s["v"] * dt
        self.stars = [s for s in self.stars if s["y"] < h + 40]

    def draw(self, layer):
        for s in self.stars:
            col = tuple(int(c * self.k) for c in s["col"])
            x, y = s["x"], s["y"]
            dx, dy = -0.27 * s["len"], -s["len"]
            cv2.line(layer, (int(x + dx), int(y + dy)), (int(x), int(y)), col, 1, cv2.LINE_AA)
            if s["big"]:
                r = s["size"] * (0.75 + 0.25 * math.sin(self.t * 8 + s["ph"]))
                pts = []
                for i in range(8):
                    rr = r if i % 2 == 0 else r * 0.35
                    a = math.pi / 4 * i - math.pi / 2
                    pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
                cv2.fillPoly(layer, [np.array(pts, np.int32)], col, cv2.LINE_AA)
            else:
                cv2.circle(layer, (int(x), int(y)), 1, col, -1, cv2.LINE_AA)


EFFECTS = {"love": Love, "fireworks": Fireworks, "laser": LaserShow, "rain": StarryRain}
ORDER = ["love", "fireworks", "laser", "rain"]


# ----------------------------------------------------------------------------
# Komposisi
# ----------------------------------------------------------------------------
def compose(frame, mask, effects, dt, active_key):
    h, w = frame.shape[:2]
    for key, fx in effects.items():
        fx.step(dt, key == active_key)
        fx.update(dt, w, h, key == active_key)
    visible = [fx for fx in effects.values() if fx.k > 0.01]

    bg = frame.astype(np.float32)
    layer = np.zeros_like(frame)
    for fx in visible:
        s = fx.tint_strength * fx.k
        bg = bg * (1 - s) + np.array(fx.tint, np.float32) * s
        if fx.additive:
            fx.draw(layer)
    bg = np.clip(bg + layer.astype(np.float32), 0, 255)
    for fx in visible:          # efek solid (mis. hati) digambar di atas, di-blend dengan k
        if not fx.additive:
            solid = bg.astype(np.uint8)
            fx.draw(solid)
            bg = bg * (1 - 0.92 * fx.k) + solid.astype(np.float32) * 0.92 * fx.k

    if mask is None:
        return bg.astype(np.uint8)

    # orang di depan efek (segmentasi) + glow outline
    mask = cv2.GaussianBlur((mask > 0.5).astype(np.float32), (0, 0), 2)
    if visible:
        top = max(visible, key=lambda l: l.k)
        halo = cv2.GaussianBlur(mask, (0, 0), 9)[..., None] * (1 - mask[..., None])
        bg = np.clip(bg + halo * np.array(top.glow, np.float32) * 0.9 * top.k, 0, 255)
    a = mask[..., None]
    return (frame.astype(np.float32) * a + bg * (1 - a)).astype(np.uint8)


def put_label(img, text, y=32, scale=0.8):
    for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Deteksi tangan + segmentasi (MediaPipe Tasks API)
# ----------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}


def ensure_model(name):
    """Pastikan file model ada; unduh otomatis kalau belum."""
    path = os.path.join(MODEL_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Mengunduh model {name} ...")
    try:
        urllib.request.urlretrieve(MODELS[name], path)
    except Exception as e:  # noqa: BLE001
        if os.path.exists(path):
            os.remove(path)
        raise SystemExit(
            f"Gagal mengunduh {name}: {e}\n"
            f"Unduh manual dari:\n  {MODELS[name]}\n"
            f"lalu simpan ke folder:\n  {MODEL_DIR}")
    return path


class Tracker:
    """Pembungkus MediaPipe Tasks: landmark tangan + mask orang."""

    def __init__(self, invert_mask=False):
        from mediapipe.tasks.python import BaseOptions, vision

        def opts(name):
            with open(ensure_model(name), "rb") as f:   # buffer -> aman untuk path berspasi
                return BaseOptions(model_asset_buffer=f.read())

        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=opts("hand_landmarker.task"),
            running_mode=vision.RunningMode.VIDEO, num_hands=10,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5))
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=opts("selfie_segmenter.tflite"),
            running_mode=vision.RunningMode.VIDEO,
            output_category_mask=True))
        self.invert = invert_mask
        self._last_ts = 0
        self.raw = []

    def process(self, rgb):
        ts = max(int(time.time() * 1000), self._last_ts + 1)   # harus naik terus
        self._last_ts = ts
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        hr = self.hands.detect_for_video(img, ts)
        self.raw = [np.array([[l.x, l.y] for l in hl], np.float32) for hl in hr.hand_landmarks]
        # koreksi aspek (x dikali lebar/tinggi) supaya jarak & sudut jari akurat
        ar = rgb.shape[1] / rgb.shape[0]
        pts = [r * np.array([ar, 1.0], np.float32) for r in self.raw]

        sr = self.seg.segment_for_video(img, ts)
        m = np.squeeze(sr.category_mask.numpy_view())
        mask = (m > 0).astype(np.float32)
        if mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        if self.invert:
            mask = 1.0 - mask
        return pts, mask


def open_camera(index, w, h):
    """Buka kamera; di Windows coba beberapa backend (DSHOW sering paling stabil)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        for _ in range(40):                     # kamera butuh beberapa frame untuk siap
            ok, _frame = cap.read()
            if ok:
                return cap
            time.sleep(0.05)
        cap.release()
    return None


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--hold", type=float, default=1.0, help="detik efek bertahan setelah gestur hilang")
    ap.add_argument("--confirm", type=int, default=3, help="jumlah frame berturut-turut agar gestur sah")
    ap.add_argument("--flip-mask", action="store_true",
                    help="balik mask orang dari bawaan (pakai kalau efek salah tempat)")
    args = ap.parse_args()

    if mp is None:
        raise SystemExit("mediapipe belum terpasang: pip install mediapipe")

    tracker = Tracker(invert_mask=not args.flip_mask)

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        raise SystemExit(
            "Kamera tidak bisa dibuka / tidak mengirim gambar.\n"
            "- Tutup aplikasi lain yang memakai kamera (Zoom, Meet, Teams, Camera).\n"
            "- Windows: Settings > Privacy & security > Camera, aktifkan 'Let desktop apps access your camera'.\n"
            "- Coba kamera lain: python reactions.py --camera 1")

    effects = {k: cls() for k, cls in EFFECTS.items()}
    mirror, forced, debug = True, None, True
    cand, cand_n, active, last_seen = None, 0, None, 0.0
    fps, prev = 0.0, time.time()
    fails = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 60:
                print("Kamera berhenti mengirim gambar.")
                break
            time.sleep(0.02)
            continue
        fails = 0
        if mirror:
            frame = cv2.flip(frame, 1)
        now = time.time()
        dt = max(1e-3, min(0.1, now - prev))
        prev = now
        fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pts, mask = tracker.process(rgb)
        g = detect_gesture(pts)

        # debounce: gestur harus stabil beberapa frame, lalu bertahan sebentar
        if g and g == cand:
            cand_n += 1
        else:
            cand, cand_n = g, 1 if g else 0
        if g and cand_n >= args.confirm:
            active, last_seen = g, now
        elif active and now - last_seen > args.hold:
            active = None
        shown = forced or active

        out = compose(frame, mask, effects, dt, shown)
        label = effects[shown].name if shown else "-"
        put_label(out, f"FPS {fps:4.1f}   active: {label}")
        if debug:
            hh, ww = out.shape[:2]
            for hand in tracker.raw:
                for x, y in hand:
                    cv2.circle(out, (int(x * ww), int(y * hh)), 3, (0, 255, 0), -1, cv2.LINE_AA)
            info = f"tangan: {len(pts)}   gestur: {g or '-'}"
            if forced:
                info += "   [MANUAL - tekan 0 untuk gestur]"
            put_label(out, info, y=62, scale=0.6)
        cv2.imshow("Reactions", out)

        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord("m"):
            mirror = not mirror
        elif k == ord("d"):
            debug = not debug
        elif k == ord("i"):
            tracker.invert = not tracker.invert
        elif k == ord("0"):
            forced = None
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            forced = ORDER[k - ord("1")]
        elif k == ord("s"):
            cv2.imwrite(f"reactions_{int(now)}.png", out)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()