# ЛР 14. Перенос художественного стиля

Вариант 13, контекст 3, фактор 1. Постер научной выставки × «Звёздная ночь» Винсента Ван Гога. Между A и B меняется только α/β (0,01 → 0,001). Стилизация рассчитана по методу Гатиса с VGG19.

- [Отчёт PDF](reports/Рясной_Вариант_13_Лаб14.pdf) и [отчёт Word](reports/Рясной_Вариант_13_Лаб14.docx). Изображения, метрики, паспорт, предпусковая запись, полные хеши, реестр и сравнение с материалами преподавателя включены в приложения.
- [Методичка](docs/ЛР14_Перенос_художественного_стиля.pdf), [карта требований](docs/REVIEW.md), [проверка комплекта](docs/VERIFICATION.md) и [журнал](experiment_journal.md).
- [Входные данные](artifacts/inputs/), [первичный паспорт и история потерь](artifacts/engee/passport.json), [проверка метрик по PNG](artifacts/engee/verification.log).
- [Справочные данные преподавателя](artifacts/teacher/) и [учебные скрипты в исходных байтах](src/original/).

Основные измерения выполнены в Engee 26.11.2-H2 на CPU. style_dist снизилось с 0,5411 до 0,3401, content_dist выросло с 0,5441 до 0,9429, SSIM снизился с 0,8348 до 0,7676. Повтор A совпал по SHA-256 пикселей и по истории потерь. [Результаты на Apple M2](artifacts/local/) подтверждают направления и превышение трёх допусков.

![Содержание, A, B и стиль](artifacts/engee/comparison.png)

## Воспроизведение

Команды выполняются из папки работы. На Linux используются CPU-сборки PyTorch 2.4.1 и torchvision 0.19.1. При первом переносе torchvision загружает веса VGG19 IMAGENET1K_V1 (≈ 550 МБ). Для сравнения применяется сохранённая пара входов. В Engee 26.11.2-H2 использованы Python 3.11.11, torch 2.4.1+cpu, torchvision 0.19.1+cpu, NumPy 2.1.3 и Pillow 11.1.0, четыре CPU-потока.

```sh
python -m pip install -r requirements.txt
LAB_THREADS=4 python src/experiment14.py run --out out14
# В системном терминале Engee добавьте --platform-version 'Engee 26.11.2-H2'.
LAB_THREADS=4 python tools/verify14.py out14 --metrics
shasum -a 256 -c MANIFEST.sha256
```

Команда ниже генерирует постер заново в другой каталог и сохраняет паспорт его источника. SD Turbo и зависимости скачиваются при первом запуске. Для точного повтора переноса используются пиксели сохранённой пары и зафиксированная среда.

```sh
LAB_THREADS=4 python src/experiment14.py generate --inputs new_inputs
```

SD Turbo используется в учебном режиме. [Stability AI Community License](docs/LICENSE_model.md). Powered by Stability AI.
