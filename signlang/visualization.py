import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_COLOR = (20, 20, 20)


def draw_panel(image, x, y, w, h, alpha=0.55):
    """Blend a dark translucent rectangle onto the image (in place)."""
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), PANEL_COLOR, -1)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, dst=image)


def draw_text(image, text, org, scale=0.6, color=(255, 255, 255), thickness=1):
    cv2.putText(image, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_progress(image, x, y, w, h, fraction, color=(80, 220, 120)):
    fraction = float(np.clip(fraction, 0.0, 1.0))
    cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), -1)
    cv2.rectangle(image, (x, y), (x + int(w * fraction), y + h), color, -1)


def draw_hint_bar(image, text):
    h, w = image.shape[:2]
    draw_panel(image, 0, h - 32, w, 32)
    draw_text(image, text, (10, h - 10), 0.5, (230, 230, 230), 1)


def draw_status(image, label, ok):
    """Small dot and label in the top-right corner (e.g. hands detected)."""
    h, w = image.shape[:2]
    color = (80, 220, 120) if ok else (60, 60, 230)
    cv2.circle(image, (w - 190, 66), 7, color, -1)
    draw_text(image, label, (w - 176, 72), 0.5, (255, 255, 255), 1)


def draw_fps(image, fps):
    h, w = image.shape[:2]
    draw_text(image, f"{fps:4.1f} FPS", (w - 110, h - 42), 0.5, (200, 200, 200), 1)


def prob_viz(res, signs, input_frame, colors):
    """Probability bars for each sign: label, bar and percentage."""
    output_frame = input_frame.copy()
    h, w = output_frame.shape[:2]
    bar_max = min(260, w // 3)
    panel_h = 20 + 40 * len(signs)
    draw_panel(output_frame, 0, h - 40 - panel_h, bar_max + 150, panel_h)
    for num, (prob, sign) in enumerate(zip(res, signs, strict=False)):
        color = colors[num] if num < len(colors) else (200, 200, 200)
        y = h - 40 - panel_h + 30 + num * 40
        draw_text(output_frame, str(sign), (12, y + 4), 0.6, (255, 255, 255), 1)
        x0 = 120
        cv2.rectangle(output_frame, (x0, y - 16), (x0 + bar_max, y + 4), (70, 70, 70), -1)
        cv2.rectangle(output_frame, (x0, y - 16), (x0 + int(bar_max * float(prob)), y + 4), color, -1)
        draw_text(output_frame, f"{float(prob) * 100:4.0f}%", (x0 + bar_max + 8, y + 2), 0.55, (255, 255, 255), 1)
    return output_frame


def draw_sentence(image, sentence):
    h, w = image.shape[:2]
    draw_panel(image, 0, 0, w, 44)
    draw_text(image, " ".join(sentence) if sentence else "...", (12, 31), 0.9, (255, 255, 255), 2)
