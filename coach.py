import cv2, json, time, subprocess, threading, numpy as np
from collections import Counter, deque
from ultralytics import YOLO

def ang(a, b, c):
    va, vc = a - b, c - b
    return np.degrees(np.arccos(np.clip(np.dot(va, vc) / (np.linalg.norm(va)*np.linalg.norm(vc) + 1e-6), -1, 1)))

last_voice_t, speaking = 0.0, False
def say(msg, force=False):
    global last_voice_t, speaking
    now = time.time()
    if not force and (speaking or now - last_voice_t < 2.8):
        return
    last_voice_t, speaking = now, True
    def _run():
        global speaking
        try:
            cmd = f"Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate=3; $s.Speak('{msg}')"
            subprocess.run(["powershell", "-NoProfile", "-Command", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            speaking = False
    threading.Thread(target=_run, daemon=True).start()

def calibrate(cap, model, win):
    say("Hold your guard for 5 seconds to calibrate.", force=True)
    samples = {"nose_y": [], "guard_y": [], "flare": [], "stance": []}
    t0 = time.time()
    while time.time() - t0 < 5.0 and cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        res = model(frame, verbose=False)[0]
        vis = res.plot()
        rem = max(0.0, 5.0 - (time.time() - t0))
        cv2.putText(vis, f"HOLD YOUR GUARD TO CALIBRATE: {rem:.1f}s", (15, 40), 0, 0.85, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        cv2.waitKey(1)
        if res.keypoints is not None and len(res.keypoints.data) > 0:
            kp = res.keypoints.data[0].cpu().numpy()
            nose, ls, rs, le, re, lw, rw, la, ra = kp[0], kp[5], kp[6], kp[7], kp[8], kp[9], kp[10], kp[15], kp[16]
            if ls[2] > 0.5 and rs[2] > 0.5:
                sw = float(np.linalg.norm(ls[:2] - rs[:2])) + 1e-6
                sy = float((ls[1] + rs[1]) / 2)
                if nose[2] > 0.5: samples["nose_y"].append((nose[1] - sy) / sw)
                if lw[2] > 0.5 and rw[2] > 0.5:
                    samples["guard_y"].append((max(lw[1], rw[1]) - sy) / sw)
                    samples["flare"].append(max(abs(le[0] - ls[0]), abs(re[0] - rs[0])) / sw)
                if la[2] > 0.45 and ra[2] > 0.45:
                    samples["stance"].append(abs(la[0] - ra[0]) / sw)
                    samples.setdefault("lead_dx", []).append((la[0] - ra[0]) / sw)

    prof = {
        "nose_y": float(np.median(samples["nose_y"])) if samples["nose_y"] else -0.55,
        "guard_y": float(np.median(samples["guard_y"])) if samples["guard_y"] else 0.05,
        "flare": float(np.median(samples["flare"])) if samples["flare"] else 0.35,
        "stance": float(np.median(samples["stance"])) if samples["stance"] else 1.15,
        "lead_sign": float(np.sign(np.median(samples["lead_dx"]))) if samples.get("lead_dx") else 1.0,
    }
    with open("my_profile.json", "w") as f:
        json.dump({k: round(v, 3) for k, v in prof.items()}, f, indent=2)
    print("[CALIBRATED]", {k: round(v, 3) for k, v in prof.items()})
    say("Calibrated. Fight!", force=True)
    return prof

import os
if os.path.exists("models/best.onnx"):
    model = YOLO("models/best.onnx", task="pose")
else:
    if not os.path.exists("yolo11n-pose.onnx"):
        YOLO("yolo11n-pose.pt").export(format="onnx")
    model = YOLO("yolo11n-pose.onnx", task="pose")

idx = int(input("Camera [0=Laptop, 1=Phone Link]: ") or 0)
cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if idx == 0 else cv2.VideoCapture(idx)
cap.set(3, 640); cap.set(4, 480)

win = "ToTF2 Coach (q=quit, c=recalibrate)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, 960, 540)

prof = calibrate(cap, model, win)

nose_h, nose_x_h, lw_h, rw_h, sh_w_h = deque(maxlen=45), deque(maxlen=45), deque(maxlen=4), deque(maxlen=4), deque(maxlen=30)
stats, leaks, combos = Counter(), Counter(), Counter()
combo_chain, frames, low_g, low_g_streak, narrow_streak, flare_streak = [], 0, 0, 0, 0, 0
last_m, last_t, last_head_move_t, cand_m, cand_n = "Guard", 0, time.time(), "Guard", 0
sticky_alert, sticky_until = "", 0.0
recent_leaks = deque(maxlen=3)
ankle_h = deque(maxlen=30)
last_foot_move_t = time.time()

while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break
    res = model(frame, verbose=False)[0]
    vis = res.plot()
    move, alert = "Guard", ""
    now = time.time()

    if res.keypoints is not None and len(res.keypoints.data) > 0:
        kp = res.keypoints.data[0].cpu().numpy()
        nose, ls, rs, le, re, lw, rw, la_k, ra_k = kp[0], kp[5], kp[6], kp[7], kp[8], kp[9], kp[10], kp[15], kp[16]
        if ls[2] > 0.5 and rs[2] > 0.5:
            frames += 1
            sw = np.linalg.norm(ls[:2] - rs[:2]) + 1e-6
            sy = (ls[1] + rs[1]) / 2
            sx = (ls[0] + rs[0]) / 2
            sh_w_h.append(sw)
            base_sw = np.median(sh_w_h)

            rel_y = (nose[1] - sy) / base_sw
            rel_x = (nose[0] - sx) / base_sw
            duck = (rel_y - prof["nose_y"]) > 0.28
            chin_up = (prof["nose_y"] - rel_y) > 0.16
            if not duck and nose[2] > 0.55:
                nose_h.append(rel_y)
                nose_x_h.append(rel_x)

            if len(nose_x_h) > 10 and (max(nose_x_h) - min(nose_x_h)) > 0.35:
                last_head_move_t = now

            l_ok = le[2] > 0.55 and lw[2] > 0.55
            r_ok = re[2] > 0.55 and rw[2] > 0.55
            if l_ok: lw_h.append(lw[:2].copy())
            else: lw_h.clear()
            if r_ok: rw_h.append(rw[:2].copy())
            else: rw_h.clear()

            l_spd = np.linalg.norm(lw_h[-1] - lw_h[0]) / base_sw if len(lw_h) >= 3 else 0
            r_spd = np.linalg.norm(rw_h[-1] - rw_h[0]) / base_sw if len(rw_h) >= 3 else 0
            l_vy = (lw_h[0][1] - lw_h[-1][1]) / base_sw if len(lw_h) >= 3 else 0
            r_vy = (rw_h[0][1] - rw_h[-1][1]) / base_sw if len(rw_h) >= 3 else 0

            la = ang(ls[:2], le[:2], lw[:2]) if l_ok else 90
            ra = ang(rs[:2], re[:2], rw[:2]) if r_ok else 90
            lext = np.linalg.norm(lw[:2] - ls[:2]) / base_sw if l_ok else 0
            rext = np.linalg.norm(rw[:2] - rs[:2]) / base_sw if r_ok else 0

            pivoting = len(sh_w_h) > 15 and (sw / base_sw) < 0.68 and l_spd < 0.25 and r_spd < 0.25

            raw = "Guard"
            if duck: raw = "Duck / Slip"
            elif l_ok and l_spd > 0.22 and la > 145 and lext > 1.2: raw = "Left Jab"
            elif r_ok and r_spd > 0.22 and ra > 145 and rext > 1.2: raw = "Right Cross"
            elif l_ok and l_vy > 0.42 and la < 105 and lw[1] < sy + 0.2*base_sw: raw = "Left Uppercut"
            elif r_ok and r_vy > 0.42 and ra < 105 and rw[1] < sy + 0.2*base_sw: raw = "Right Uppercut"
            elif l_ok and l_spd > 0.25 and 65 <= la <= 125 and lw[1] < sy + 0.15*base_sw and lext > 0.9: raw = "Left Hook"
            elif r_ok and r_spd > 0.25 and 65 <= ra <= 125 and rw[1] < sy + 0.15*base_sw and rext > 0.9: raw = "Right Hook"
            elif pivoting: raw = "Pivot"

            cand_n = cand_n + 1 if raw == cand_m else 1
            cand_m = raw
            move = cand_m if cand_n >= 2 else last_m

            if move != "Guard" and move != last_m:
                if now - last_t <= 0.75 and len(combo_chain) < 5: combo_chain.append(move)
                else:
                    if len(combo_chain) >= 2: combos[" -> ".join(combo_chain)] += 1
                    combo_chain = [move]
                last_m, last_t = move, now
                if move in ("Duck / Slip", "Pivot"): last_head_move_t = now
                stats[move] += 1
                c_str = " -> ".join(combo_chain)
                print(f"[MOVE] {move}" + (f"  - COMBO: {c_str}" if len(combo_chain) >= 2 else ""))
            elif move == "Guard":
                last_m = "Guard"

            # Personalized Guard, Stance, Chin, Elbow, and Head-Movement Checks
            guard_limit = sy + (prof["guard_y"] + 0.22) * base_sw
            if move == "Guard" and l_ok and r_ok and lw[1] > guard_limit and rw[1] > guard_limit:
                low_g += 1; low_g_streak += 1
                alert = "HANDS UP!"
                if low_g_streak == 4: say("Hands up!")
            else:
                low_g_streak = 0

            if "Left" in move and r_ok and rw[1] > guard_limit + 0.05*base_sw:
                leaks["Dropped right hand on left punch"] += 1
                alert = "KEEP RIGHT HAND UP!"; say("Keep your right hand up!")
            elif "Right" in move and l_ok and lw[1] > guard_limit + 0.05*base_sw:
                leaks["Dropped left hand on right punch"] += 1
                alert = "KEEP LEFT HAND UP!"; say("Keep your left hand up!")

            if la_k[2] > 0.45 and ra_k[2] > 0.45 and not pivoting:
                stance_w = abs(la_k[0] - ra_k[0]) / base_sw
                ankle_mid = (la_k[:2] + ra_k[:2]) / 2.0
                ankle_h.append(ankle_mid)

                # Track active footwork / bouncing (only when ankles are visible)
                if len(ankle_h) >= 10:
                    foot_travel = max(np.linalg.norm(p - ankle_h[0]) for p in ankle_h) / base_sw
                    if foot_travel > 0.18:
                        last_foot_move_t = now

                # 1. Crossed / Narrow Base
                if stance_w < prof["stance"] * 0.68:
                    narrow_streak += 1
                    if narrow_streak == 4:
                        leaks["Narrow / crossed feet"] += 1
                        alert = "WIDEN YOUR BASE!"; say("Widen your base!")
                # 2. Over-striding
                elif stance_w > prof["stance"] * 1.85:
                    leaks["Over-striding / wide stance"] += 1
                    alert = "RESET YOUR STANCE!"; say("Reset your stance!")
                else:
                    narrow_streak = 0

                # 3. Wrong-Foot-First / Rear Foot Crossing Lead Foot
                cur_sign = np.sign(la_k[0] - ra_k[0])
                if prof.get("lead_sign", 0) != 0 and cur_sign != 0 and cur_sign != prof["lead_sign"]:
                    leaks["Crossed stance / wrong foot first"] += 1
                    if not alert: alert = "STEP LEAD FOOT FIRST!"
                    say("Step lead foot first!")

                # 4. Flat-Footed / Static Base (only when ankles stay visible & planted > 4.5s)
                if len(stats) > 0 and (now - last_foot_move_t) > 4.5:
                    leaks["Flat-footed / static feet"] += 1
                    last_foot_move_t = now
                    if not alert: alert = "MOVE YOUR FEET!"
                    say("Move your feet!")
            else:
                ankle_h.clear()
                last_foot_move_t = now

            if chin_up and move != "Guard":
                leaks["Chin lifted while punching"] += 1
                if not alert: alert = "TUCK YOUR CHIN!"
                say("Tuck your chin!")

            if move == "Guard" and l_ok and r_ok:
                flare_now = max(abs(le[0] - ls[0]), abs(re[0] - rs[0])) / base_sw
                if flare_now > prof["flare"] + 0.20:
                    flare_streak += 1
                    if flare_streak == 5:
                        leaks["Flared elbows in guard"] += 1
                        if not alert: alert = "TUCK YOUR ELBOWS!"
                        say("Tuck your elbows!")
                else:
                    flare_streak = 0

            if len(stats) > 0 and (now - last_head_move_t) > 3.8:
                leaks["Static head on centerline"] += 1
                last_head_move_t = now
                if not alert: alert = "MOVE YOUR HEAD!"
                say("Move your head!")

    if len(combo_chain) >= 2 and now - last_t > 0.75:
        combos[" -> ".join(combo_chain)] += 1
        combo_chain = []

    if alert:
        sticky_alert, sticky_until = alert, now + 2.5
        if not recent_leaks or recent_leaks[-1] != alert:
            recent_leaks.append(alert)

    # Top-left HUD: Current Move, Combo, and Persistent 2.5s Red Alert Banner
    cv2.rectangle(vis, (8, 8), (430, 120), (0, 0, 0), -1)
    cv2.putText(vis, f"MOVE: {move}", (15, 35), 0, 0.85, (0, 255, 0), 2)
    if len(combo_chain) >= 2:
        cv2.putText(vis, "COMBO: " + " -> ".join(combo_chain), (15, 68), 0, 0.65, (255, 220, 0), 2)
    if now < sticky_until and sticky_alert:
        cv2.rectangle(vis, (8, 80), (430, 120), (0, 0, 200), -1)
        cv2.putText(vis, f"! {sticky_alert} !", (15, 108), 0, 0.85, (255, 255, 255), 2)

    # Bottom-left Live Stats & Recent Leaks Feed
    lg_pct = low_g / max(frames, 1) * 100
    cv2.rectangle(vis, (8, 375), (430, 472), (0, 0, 0), -1)
    cv2.putText(vis, f"Punches/Moves: {sum(stats.values())} | Low Guard: {lg_pct:.0f}%", (15, 400), 0, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, "Recent Leaks: " + (", ".join(recent_leaks) if recent_leaks else "None"), (15, 430), 0, 0.55, (100, 180, 255), 1)
    cv2.putText(vis, "[q] Quit & Summary  [c] Recalibrate", (15, 460), 0, 0.52, (180, 180, 180), 1)

    cv2.imshow(win, vis)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("c"):
        prof = calibrate(cap, model, win)

if len(combo_chain) >= 2:
    combos[" -> ".join(combo_chain)] += 1
cap.release()
cv2.destroyAllWindows()
print(f"\nMoves: {dict(stats)}\nTop Combos: {dict(combos.most_common(5))}\nLow Guard: {low_g/max(frames,1)*100:.1f}%\nForm Leaks: {dict(leaks)}")
