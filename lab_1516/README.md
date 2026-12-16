# ЛР 15–16. Постеры для научной выставки

Вариант 13, заказчик 3, вопрос 1. Две серии по шесть залов с одинаковыми seed 101–106. Изменён способ составления текста. Создано с применением ИИ. Powered by Stability AI.

**Обе серии требуют доработки.** На финалах B выиграла у A 1,54 пункта CLIP при пороге 2. Повтор A1 совпал на всех трёх этапах. В одном слепом туре двух людей κ = −2/7. В отдельном опыте двух ИИ-агентов κ = 2/5. Повторный опрос людей по § 2.3 не проводился. [Отклонение от протокола](docs/PROTOCOL_CHANGE.md) ограничивает выводы о К1.

## Отчёт и материалы

- [Отчёт в PDF](reports/Рясной_Вариант_13_Лаб15-16.pdf) и [редактируемый Word](reports/Рясной_Вариант_13_Лаб15-16.docx). Основная часть и приложения с первичными измерениями, полными запросами, визуальными сравнениями и проверками.
- [Пять слайдов для защиты](reports/Защита.pdf). Это последние пять страниц отчёта.
- [Протокол](spec.md), [паспорт](passport.json), [журнал ИИ](ai_journal.md), [журнал опыта](experiment_journal.md), [происхождение и права](docs/RIGHTS.md).
- [Методические указания](docs/Методические_указания.pdf), [требования](docs/REVIEW.md), [проверка](docs/VERIFICATION.md), [контрольные суммы](MANIFEST.sha256).
- [Данные Engee](artifacts/engee), [запросы к генератору](artifacts/engee/prompts.json), [параметры](artifacts/engee/pipeline.json), [метрики](artifacts/engee/metrics.json), [повтор](artifacts/engee/repeat.json), [лист A](artifacts/engee/sheet_A.png), [лист B](artifacts/engee/sheet_B.png).

## Проверка без загрузки весов

Рабочий каталог во всех примерах — папка этой работы. Для проверки нужны Python 3.11 или 3.12 с NumPy и Pillow. Команды рассчитаны на Linux или macOS.

```bash
python3 -m pip install -r requirements-verify.txt
python3 -B tools/test_kappa.py
python3 -B tools/verify.py --auto
shasum -a 256 -c MANIFEST.sha256
```

Сценарий повторяет расчёт сходств и разнообразия по векторам CLIP, а также резкости, SSIM и расстояния цвета по изображениям. Он сверяет исходный код, протокол, хеши файлов и пикселей с паспортом прогона. Расстояния по признакам VGG19 взяты из журнала вычислений Engee.

## Новый опыт в Engee

Для повтора использовано окружение Linux x86-64, Python 3.11.11 и CPU. Установить пакеты из requirements.txt в отдельное окружение. В исходном запуске torch 2.4.1+cpu и torchvision 0.19.1+cpu. Веса VGG19, SD Turbo и CLIP загружаются при первом обращении. Нужны доступ к источникам моделей, место под кэш и соблюдение условий лицензий. В Engee открывается терминал Bash в папке проекта.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B src/experiment.py gen artifacts/new
python -B src/experiment.py style artifacts/new
python -B src/experiment.py repeat artifacts/new
python -B src/experiment.py eval artifacts/new
```

Для отдельного повтора A1 на той же платформе достаточно следующих команд. Целевая папка должна быть новой.

```bash
mkdir artifacts/control
cp artifacts/engee/pipeline.json artifacts/control/
python -B src/experiment.py repeat artifacts/control
```

Программа проверяет версии и параметры среды. Несовпадение останавливает повтор. Сохранённый PNG после переноса служит иллюстрацией. Финальный фильтр применяется к тензору до округления.

## Согласие

[Человеческие оценки](artifacts/blind/round1/ratings.json) и [оценки двух агентов](artifacts/blind/ai/ratings.json) хранятся отдельно. Формат каждого файла — два массива r1 и r2 по 12 троек К1, К2, К3 в порядке [слепого листа](artifacts/blind/blind_sheet.png). [Первоначальный бланк](artifacts/blind/Бланк.pdf) и [уточнённые шкалы](artifacts/blind/round2.md) показывают разницу в инструкциях. Сопоставление после раскрытия ключа приведено только для описания. Для нового слепого опыта потребуется новая перестановка.

```bash
python3 -B src/assessment.py artifacts/blind/round1/ratings.json
python3 -B src/assessment.py artifacts/blind/ai/ratings.json
python3 -B tools/passport.py
python3 -B tools/verify.py
```

Первые две команды не читают ключ. Следующие две пересобирают и проверяют паспорт завершённого опыта из первичных данных, включая ключ. Для проверки исходного архива перед выполнением команд сверяют контрольные суммы.
