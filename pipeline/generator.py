"""Pluggable image-generation adapters and deterministic offline renderer."""

import base64
import os
import random
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont


class StudioSampleRenderer:
    """Always-available deterministic reference packshot and storyboard renderer."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _font(self, size, bold=False):
        candidates = [
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    def render_reference_packshot(self, product_name):
        width, height = 1080, 1920
        rng = np.random.default_rng(884)
        y = np.linspace(0, 1, height)[:, None]
        x = np.linspace(0, 1, width)[None, :]
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :, 0] = 12 + 22 * y[:, :] + 18 * x
        image[:, :, 1] = 20 + 26 * y[:, :] + 12 * x
        image[:, :, 2] = 45 + 30 * y[:, :] + 20 * x
        noise = rng.normal(0, 2.5, (height, width, 1))
        image = np.clip(image + noise, 0, 255).astype(np.uint8)

        pil = Image.fromarray(image)
        draw = ImageDraw.Draw(pil)
        cx = width // 2
        bottle_w, bottle_h = 370, 1120
        left, top = cx - bottle_w // 2, 350
        draw.rounded_rectangle((left - 34, top - 30, left + bottle_w + 34,
                                top + bottle_h + 40), 58, fill=(9, 16, 30))
        draw.rounded_rectangle((left, top, left + bottle_w, top + bottle_h),
                               40, fill=(48, 65, 72), outline=(170, 190, 190),
                               width=8)
        draw.rounded_rectangle((cx - 100, top - 150, cx + 100, top),
                               18, fill=(20, 24, 30))
        draw.rectangle((left + 20, top + 720, left + bottle_w - 20,
                        top + 940), fill=(236, 233, 220))

        title = product_name.split("—")[0].strip()
        headline = "KAVERI" if title else "ADGATE"
        draw.text((cx, top + 755), headline, anchor="ma",
                  fill=(16, 24, 35), font=self._font(76, True))
        draw.text((cx, top + 845), "COLD BREW", anchor="ma",
                  fill=(38, 48, 58), font=self._font(42, True))
        draw.text((cx, top + 960), "ZERO SUGAR", anchor="ma",
                  fill=(198, 92, 54), font=self._font(34, True))

        for i in range(8):
            px = cx - 480 + i * 135
            draw.ellipse((px, 1450 + (i % 3) * 28, px + 34,
                          1484 + (i % 3) * 28), fill=(172, 215, 225))

        path = self.output_dir / "reference_packshot.png"
        pil.save(path)
        return str(path)

    def generate_keyframe(self, shot, shot_index, cuts, reference_path,
                          pass_number=1):
        ref = Image.open(reference_path).convert("RGB")
        canvas = ref.copy()
        draw = ImageDraw.Draw(canvas)
        width, height = canvas.size

        title = shot.get("title", "PRODUCT HERO")
        visual = shot.get("visual", "")
        cta = shot.get("cta", "SHOP NOW")
        accent = [(238, 177, 94), (72, 190, 174), (223, 99, 72)][shot_index % 3]

        if shot_index == cuts - 1:
            draw.rounded_rectangle((120, 1410, width - 120, 1560), 24,
                                   fill=(238, 236, 224), outline=accent, width=6)
            draw.text((width // 2, 1485), cta, anchor="mm",
                      fill=(20, 28, 38), font=self._font(58, True))

        overlay = Image.new("RGBA", canvas.size, (8, 12, 20, 0))
        od = ImageDraw.Draw(overlay)
        od.rectangle((0, 0, width, 270), fill=(8, 12, 20, 190))
        od.rectangle((0, height - 330, width, height), fill=(8, 12, 20, 190))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.text((70, 72), f"{shot_index + 1:02d} / {cuts:02d}", fill=(225, 231, 240),
                  font=self._font(38, True))
        draw.text((70, 150), title.upper(), fill=(255, 255, 255),
                  font=self._font(42, True))
        draw.text((70, height - 210), visual[:45], fill=(226, 232, 240),
                  font=self._font(34))
        draw.text((70, height - 145), f"PASS {pass_number} • REFERENCE LOCKED",
                  fill=accent, font=self._font(30, True))

        path = self.output_dir / f"shot_{shot_index + 1}_pass_{pass_number}.png"
        canvas.save(path)
        return str(path)


class OpenAIImageAdapter:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

    def generate(self, prompt, reference_path, output_path):
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        response = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json={"model": "gpt-image-1", "prompt": prompt, "size": "1024x1536",
                  "n": 1},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()["data"][0]
        raw = base64.b64decode(data["b64_json"]) if data.get("b64_json") else \
            requests.get(data["url"], timeout=120).content
        Path(output_path).write_bytes(raw)
        return output_path


class HuggingFaceAdapter:
    def __init__(self, api_key=None, model_id="black-forest-labs/FLUX.1-schnell"):
        self.api_key = api_key or os.getenv("HF_TOKEN")
        self.model_id = os.getenv("HF_IMAGE_MODEL", model_id)

    def generate(self, prompt, reference_path, output_path):
        if not self.api_key:
            raise RuntimeError("HF_TOKEN is not configured")
        response = requests.post(
            f"https://router.huggingface.co/hf-inference/models/{self.model_id}",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"inputs": prompt},
            timeout=180,
        )
        response.raise_for_status()
        Path(output_path).write_bytes(response.content)
        return output_path

