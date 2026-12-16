# ЛР 15–16 (итоговая). Конвейер «спецификация → запрос → генерация → стилизация → постобработка → оценка → паспорт».
# Библиотека собирает звенья семестра: SD Turbo (ЛР 5, 9), перенос стиля lab14_lib.py (ЛР 14), нерезкое маскирование (ЛР 4),
# CLIP-сходство (ЛР 9), проверка JSON-запросов lab09_llm.py (ЛР 9), разнообразие серии (идея ЛР 11), κ Коэна (лекция 8).
# Требуются в той же папке: lab14_lib.py, lab09_llm.py, файлы картин style_*.jpg (prep14.py из ЛР 14).
import hashlib, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import lab14_lib as S
import lab09_llm as Q

MODEL_ID, REVISION = "stabilityai/sd-turbo", "b261bac6fd2cf515557d5d0707481eafa0485ec2"
CLIP_ID, CLIP_REV = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
SEEDS = (101, 102, 103, 104, 105, 106)          # по одному seed на изображение серии

# Пять заказчиков: бриф (как в ЛР 5), картина-стиль (ЛР 14) и шесть тем серии (для каждого изображения — своя тема).
CLIENTS = {
    1: dict(brief="editorial poster concept for a robotics festival, glowing mechanical arm silhouette, deep blue and amber palette, clean composition, no text, no logo, no people",
            style="style_hokusai.jpg",
            themes=["industrial robotic arms on an assembly line", "a walking legged robot", "an underwater exploration drone",
                    "a robot rover on the surface of Mars", "a robotic arm sorting parcels", "two small soccer robots competing"]),
    2: dict(brief="square podcast cover about the city environment, abstract layered skyline of geometric shapes, teal and orange palette, minimal flat style, no text, no people",
            style="style_kandinsky.jpg",
            themes=["bicycle lanes and trams", "green rooftops and courtyards", "a night city with lit windows",
                    "an old district with brick facades", "a river embankment with bridges", "a public park with fountains"]),
    3: dict(brief="poster concept for a science exhibition, abstract constellation of connected nodes, dark background with white and cyan lines, balanced composition, no text, no logo",
            style="style_vangogh.jpg",
            themes=["a DNA double helix", "a nebula with a lone space probe", "crystals under a microscope",
                    "solar panels and wind turbines", "a neural network of glowing nodes", "a globe with ocean currents"]),
    4: dict(brief="visual for an ecology lecture series, stylized forest canopy seen from above, layered green shapes, soft morning light, no text, no people",
            style="style_monet.jpg",
            themes=["a clean river through a forest", "a bee on a meadow flower", "a melting glacier",
                    "a wetland with reeds and birds", "sorted recycling materials", "a young tree growing from soil"]),
    5: dict(brief="cover art for an electronic music release, brushed metal surface with iridescent reflections, macro photography style, strong contrast, no text, no logo, no people",
            style="style_seurat.jpg",
            themes=["chrome waves frozen in motion", "a neon grid on a dark horizon", "fog over a dark lake with one light",
                    "black and white geometric stripes", "glass spheres over pastel clouds", "liquid mercury droplets"]),
}


def json_to_prompt(o):
    """JSON-объект схемы ЛР 9 (subject, setting, style, lighting, palette, composition, avoid) -> текстовый запрос для SD Turbo."""
    p = f"{o['subject']}, {o['setting']}, {o['style']}, {o['lighting']}, {' and '.join(o['palette'])} colors, {o['composition']} composition"
    if o.get("avoid"):
        p += ", " + ", ".join("no " + a for a in o["avoid"])
    return p


def check_prompts(objs):
    """Проверка схемы для каждого объекта (lab09_llm.check_object). Возвращает список списков нарушений."""
    return [Q.check_object(o) for o in objs]


# ---------- генерация ----------
def load_pipe(threads=4):
    from diffusers import AutoPipelineForText2Image
    torch.set_num_threads(threads)
    pipe = AutoPipelineForText2Image.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, prompt, seed, size=512):
    g = torch.Generator("cpu").manual_seed(seed)
    return pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0, height=size, width=size, generator=g).images[0]


# ---------- преобразования изображений (тензоры [1,3,H,W] в [0,1]) ----------
def to_tensor(img, size=S.BASE["size"]):
    img = img.convert("RGB").resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()


def to_pil(x):
    return Image.fromarray((x.detach().clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def sha(x):
    return hashlib.sha256(np.asarray(to_pil(x)).tobytes()).hexdigest()


def unsharp(x, amount=1.0, sigma=1.0):
    """Нерезкое маскирование: x + amount·(x − размытие Гаусса); то же, что в ЛР 4 и лекции 8."""
    r = int(3 * sigma) * 2 + 1
    g = torch.exp(-((torch.arange(r) - r // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    k = (g[:, None] @ g[None, :]).view(1, 1, r, r).repeat(3, 1, 1, 1)
    blur = F.conv2d(F.pad(x, (r // 2,) * 4, mode="reflect"), k, groups=3)
    return (x + amount * (x - blur)).clamp(0, 1)


def edge(x):
    """Резкость: средняя длина градиента яркости (Собель, нормировка 1/8)."""
    y = S.rgb_to_yiq(x)[:, :1]
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    return float(torch.sqrt(F.conv2d(y, kx) ** 2 + F.conv2d(y, kx.transpose(2, 3)) ** 2).mean() / 8)


# ---------- автоматическая оценка ----------
_CLIP = None


def clip():
    global _CLIP
    if _CLIP is None:
        from transformers import CLIPModel, CLIPProcessor
        _CLIP = (CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV, use_safetensors=True).eval(), CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV))
    return _CLIP


@torch.no_grad()
def clip_embed(images=None, texts=None):
    model, proc = clip()
    out = {}
    if images is not None:
        e = model.get_image_features(**proc(images=images, return_tensors="pt"))
        out["img"] = e / e.norm(dim=-1, keepdim=True)
    if texts is not None:
        e = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True, truncation=True))
        out["txt"] = e / e.norm(dim=-1, keepdim=True)
    return out


def clip_sim(images, text):
    """CLIP-сходство (косинус × 100) каждого изображения с текстом — как в ЛР 6, 9, 10 (не CLIPScore с множителем 2,5)."""
    e = clip_embed(images=images, texts=[text])
    return [round(float(v) * 100, 2) for v in (e["img"] @ e["txt"].T)[:, 0]]


def series_diversity(images):
    """Разнообразие серии: среднее попарное (1 − косинус) векторов CLIP изображений. 0 — изображения одинаковы по признакам."""
    e = clip_embed(images=images)["img"]
    sim = e @ e.T
    n = len(images)
    return round(float((1 - sim)[~torch.eye(n, dtype=torch.bool)].mean()), 4)


# ---------- экспертная оценка ----------
def blind_sheet(images, path, seed=2026, tile=192):
    """Лист для слепой оценки: изображения в случайном порядке с номерами 1..N без подписей. Возвращает ключ: номер на листе -> индекс."""
    order = list(range(len(images)))
    random.Random(seed).shuffle(order)
    cols = 4
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), "white")
    d = ImageDraw.Draw(sheet)
    for pos, idx in enumerate(order):
        x, y = (pos % cols) * tile, (pos // cols) * (tile + 22)
        sheet.paste(images[idx].resize((tile, tile)), (x, y + 22))
        d.text((x + 4, y + 4), f"{pos + 1}", fill="black")
    sheet.save(path)
    return {pos + 1: idx for pos, idx in enumerate(order)}


def cohen_kappa(a, b):
    """κ Коэна для двух оценщиков (категории — любые сравнимые значения)."""
    assert len(a) == len(b) and a
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else float("nan")


def sheet(images, labels, path, tile=192):
    """Обычный лист с подписями (для отчёта)."""
    cols = len(images) if len(images) <= 6 else 6
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cols * tile, rows * (tile + 22)), "white")
    d = ImageDraw.Draw(out)
    for i, (im, lab) in enumerate(zip(images, labels)):
        x, y = (i % cols) * tile, (i // cols) * (tile + 22)
        out.paste(im.resize((tile, tile)), (x, y + 22))
        d.text((x + 4, y + 4), lab[:30], fill="black")
    out.save(path)


def passport(path, **kw):
    kw.setdefault("date", time.strftime("%Y-%m-%d %H:%M"))
    kw.setdefault("torch", torch.__version__)
    json.dump(kw, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def series_prompt(client):
    """Запрос к ИИ-ассистенту: по брифу заказчика и шести темам — шесть JSON-объектов по схеме ЛР 9 (поля и списки — из lab09_llm)."""
    c = CLIENTS[client]
    themes = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(c["themes"]))
    return ("Ты помощник дизайнера. Заказчику нужна серия из шести изображений в едином стиле. Общий бриф серии (на английском): "
            f"«{c['brief']}». Для каждой из шести тем ниже составь один JSON-объект для генератора изображений так, чтобы тема была предметом, "
            "а общий бриф задавал стиль, свет, палитру и ограничения всей серии. Не используй поиск в интернете и не добавляй ссылки. "
            "Ответ: один JSON-массив из шести объектов в одном блоке кода, в порядке тем. Поля каждого объекта — ровно эти семь, значения на английском языке: "
            "subject — предмет, 3–12 слов; setting — место или фон, 2–12 слов; style — одно из: " + ", ".join(Q.STYLES)
            + "; lighting — освещение, 1–6 слов; palette — массив из 1–3 цветов ТОЛЬКО из списка: " + ", ".join(Q.PALETTE)
            + "; composition — одно из: " + ", ".join(Q.COMPOSITIONS) + "; avoid — массив, элементы ТОЛЬКО из списка: " + ", ".join(Q.AVOID)
            + "; перечисли все запреты брифа.\n\nТемы:\n" + themes)


def parse_answer(text):
    """JSON-массив из ответа ассистента (последний блок кода или массив в тексте), как в ЛР 9."""
    arr, fenced = Q.extract_array(text)
    return arr
