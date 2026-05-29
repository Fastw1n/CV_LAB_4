# Лабораторная 4: CelebA, WGAN-GP и cWGAN-GP

Проект рассчитан на датасет CelebA, который уже лежит в этой папке:

- `img_align_celeba/img_align_celeba/*.jpg`
- `list_attr_celeba.csv`
- `list_eval_partition.csv`
- `list_landmarks_align_celeba.csv`

Сделаны две стадии:

1. Безусловная генерация лиц: WGAN-GP.
2. Условная генерация по признаку `Male`: та же архитектура, но с условием, подмешанным в генератор и критик. Условная модель может инициализироваться из чекпоинта безусловной.

## Установка под RTX 3050 Ti

В текущем Python окружении установлен CPU-only PyTorch, поэтому для обучения на видеокарте нужен CUDA wheel. Официальный установщик PyTorch находится здесь: [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

Пример для CUDA 12.8:

```powershell
python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Проверка:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Быстрая проверка

```powershell
.\scripts\run_smoke_test.ps1
```

Если PowerShell пишет, что запуск скриптов запрещен:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_smoke_test.ps1
```

Скрипт прогоняет крошечный subset на CPU/GPU и проверяет, что препроцессинг, обучение и сохранение samples работают.

## Полный запуск до 4 часов

```powershell
.\scripts\run_gpu_training.ps1
```

Или при заблокированной политике запуска:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_training.ps1
```

В скрипте стоят лимиты:

- unconditional: `6600` секунд;
- conditional: `6600` секунд;
- метрики считаются отдельно на умеренном числе изображений.

Если на RTX 3050 Ti будет не хватать VRAM, снизь `--batch-size 64` до `32` в `scripts/run_gpu_training.ps1`.

## Ручные команды

Подготовка лиц в `64x64`:

```powershell
python -m celeba_lab.prepare_faces --data-root . --output-dir data\celeba_faces_64 --image-size 64 --method landmark
```

Безусловная WGAN-GP:

```powershell
python -m celeba_lab.train --data-root . --prepared-dir data\celeba_faces_64 --mode unconditional --out-dir outputs\unconditional --device cuda --batch-size 64 --feature-maps 64 --latent-dim 128 --critic-steps 5 --max-train-seconds 6600 --amp
```

Условная cWGAN-GP по `Male`, с инициализацией из безусловной модели:

```powershell
python -m celeba_lab.train --data-root . --prepared-dir data\celeba_faces_64 --mode conditional --out-dir outputs\conditional --device cuda --batch-size 64 --feature-maps 64 --latent-dim 128 --critic-steps 5 --max-train-seconds 6600 --amp --init-from-unconditional outputs\unconditional\checkpoints\last.pt
```

FID и IS:

```powershell
python -m celeba_lab.evaluate --data-root . --prepared-dir data\celeba_faces_64 --checkpoint outputs\conditional\checkpoints\last.pt --device cuda --num-real 5000 --num-fake 5000 --batch-size 64
```

Графики обучения:

```powershell
python -m celeba_lab.plot_logs --log outputs\unconditional\logs\train_unconditional.csv --out outputs\unconditional\curves.png
python -m celeba_lab.plot_logs --log outputs\conditional\logs\train_conditional.csv --out outputs\conditional\curves.png
```

Если `matplotlib` не установлен, `plot_logs.py` автоматически строит PNG через Pillow.

## Что сдавать

В `outputs/.../samples` будут сетки сгенерированных лиц, в `outputs/.../logs` CSV-логи для learning curves, а `evaluate.py` сохранит `metrics.json` с FID и IS.
