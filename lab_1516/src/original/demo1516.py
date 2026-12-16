# Демонстрационный вариант ЛР 15–16: заказчик 1 × вопрос 1 (запрос ИИ-ассистента против запроса студента).
# Запуск в Engee (папка с lab1516_lib.py, lab14_lib.py, lab09_llm.py, style_hokusai.jpg, demo_journal/assistant_answer_c1.txt):
#   python demo1516.py gen     — генерация 12 изображений SD Turbo (две серии по 6, seed 101–106), ≈ 5 мин
#   python demo1516.py style   — стилизация (база ЛР 14) и нерезкое маскирование, ≈ 30–40 мин на 4 потоках
#   python demo1516.py eval    — CLIP-сходство, метрики ЛР 14, разнообразие серии, листы, повтор по паспорту
import json, os, sys, time
import torch
import lab1516_lib as L
import lab14_lib as S
from PIL import Image

C = 1
cl = L.CLIENTS[C]
os.makedirs("demo1516", exist_ok=True)
step = sys.argv[1]
A = L.parse_answer(open("demo_journal/assistant_answer_c1.txt", encoding="utf-8").read())
PROMPTS = {"A": [L.json_to_prompt(o) for o in A],                       # серия A: запросы ассистента
           "B": [f"{t}, {cl['brief']}" for t in cl["themes"]]}          # серия B: запрос студента = тема + бриф целиком

if step == "gen":
    pipe = L.load_pipe(int(os.environ.get("LAB_THREADS", "4")))
    for s in "AB":
        for i, (p, seed) in enumerate(zip(PROMPTS[s], L.SEEDS)):
            f = f"demo1516/{s}{i + 1}_raw.png"
            if not os.path.exists(f):
                t0 = time.time(); L.generate(pipe, p, seed).save(f); print(f, round(time.time() - t0, 1), flush=True)
    json.dump(PROMPTS, open("demo1516/prompts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
elif step == "style":
    st = S.load(cl["style"], S.BASE["size"])
    for s in "AB":
        for i in range(6):
            f = f"demo1516/{s}{i + 1}_final.png"
            if os.path.exists(f):
                continue
            c = L.to_tensor(Image.open(f"demo1516/{s}{i + 1}_raw.png"))
            t0 = time.time()
            y, _ = S.stylize(c, st, S.BASE)
            S.save(y, f"demo1516/{s}{i + 1}_styled.png")
            L.to_pil(L.unsharp(y)).save(f)
            print(f, round(time.time() - t0, 1), flush=True)
elif step == "eval":
    st = S.load(cl["style"], S.BASE["size"])
    res = {}
    for s in "AB":
        raw = [Image.open(f"demo1516/{s}{i + 1}_raw.png").convert("RGB") for i in range(6)]
        fin = [Image.open(f"demo1516/{s}{i + 1}_final.png").convert("RGB") for i in range(6)]
        m = [S.metrics(L.to_tensor(f), L.to_tensor(r), st) for f, r in zip(fin, raw)]
        res[s] = dict(clip_brief_raw=L.clip_sim(raw, cl["brief"]), clip_brief_final=L.clip_sim(fin, cl["brief"]),
                      clip_theme_final=[L.clip_sim([f], t)[0] for f, t in zip(fin, cl["themes"])],
                      diversity_raw=L.series_diversity(raw), diversity_final=L.series_diversity(fin),
                      content_dist=[x["content_dist"] for x in m], style_dist=[x["style_dist"] for x in m],
                      edge_final=[round(L.edge(L.to_tensor(f)), 4) for f in fin])
        L.sheet(raw + fin, [f"{s}{i + 1} raw" for i in range(6)] + [f"{s}{i + 1} final" for i in range(6)], f"demo1516/sheet_{s}.png")
        print(s, json.dumps(res[s], ensure_ascii=False), flush=True)
    finals = [Image.open(f"demo1516/{s}{i + 1}_final.png").convert("RGB") for s in "AB" for i in range(6)]
    res["blind_key"] = {k: ("AB"[v // 6] + str(v % 6 + 1)) for k, v in L.blind_sheet(finals, "demo1516/blind_sheet.png").items()}
    # повтор по паспорту: изображение A1 заново (генерация + стилизация + резкость) и сверка SHA-256 с сохранённым
    pipe = L.load_pipe(int(os.environ.get("LAB_THREADS", "4")))
    r = L.generate(pipe, PROMPTS["A"][0], L.SEEDS[0])
    y, _ = S.stylize(L.to_tensor(r), st, S.BASE)
    rep = L.sha(L.unsharp(y))
    import hashlib, numpy as np
    saved = hashlib.sha256(np.asarray(Image.open("demo1516/A1_final.png").convert("RGB")).tobytes()).hexdigest()
    res["repeat_A1"] = dict(sha_repeat=rep[:16], sha_saved=saved[:16], equal=rep == saved)
    L.passport("demo1516/passport.json", client=C, question="запрос ассистента (A) против запроса студента (B)", model=L.MODEL_ID, revision=L.REVISION,
               seeds=list(L.SEEDS), size_gen=512, stylize=dict(S.BASE, style_layers=list(S.BASE["style_layers"])), style_image=cl["style"],
               unsharp=dict(amount=1.0, sigma=1.0), clip=L.CLIP_ID + "@" + L.CLIP_REV, prompts=PROMPTS, results=res)
    print(json.dumps(res["repeat_A1"]), flush=True)
