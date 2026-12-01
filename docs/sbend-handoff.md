# Как передать готовый расчёт R150 коллеге

Для передачи нужны ветка `codex/sbend-r150-handoff` репозитория и отдельный файл `LNOI-sbend-R150-handoff.zip` объёмом около 2,34 ГБ. Архив передаётся по доступному команде каналу. Он содержит комплексные 2D- и 3D-поля, шесть решённых MPH с манифестами SHA‑256, исходный 3D-шаблон и точную версию подготовленного 2D-шаблона. PNG, CSV и небольшие комплексные матрицы находятся в самой ветке.

## Установка полей

Откройте PowerShell в корне клона репозитория. Сохраните локальные незакоммиченные правки перед переключением ветки.

```powershell
git fetch origin
git switch --track origin/codex/sbend-r150-handoff
python -m pip install -e .
$package = 'C:\Downloads\LNOI-sbend-R150-handoff.zip'
python -m studies.sbend_handoff $package
python -m studies.sbend_handoff $package --install
```

Файл `LNOI-sbend-R150-handoff.zip.sha256` содержит хеш полного архива. Его можно сверить командой `Get-FileHash -LiteralPath $package -Algorithm SHA256`. Установщик проверяет SHA‑256 каждого вложенного файла перед записью. Повторный запуск оставляет совпадающие файлы на месте. Если в проекте уже есть файл с другим SHA‑256, установка останавливается и сообщает его путь. Сохраните свою версию отдельно или используйте чистый клон.

2D-профили устанавливаются в `field_maps/sbend-section-*/`, поля и метаданные 3D — в `results/comsol/sbend/r150-*/`, решённые MPH с метаданными — в `results/comsol/sbend/exports/recovery/`. Распаковывать архив вручную для стандартной установки не требуется.

## Построение графиков из готовых полей

```powershell
python -m studies.sbend_chain --dry-run
python -m studies.sbend_chain --inspect out-te
python -m studies.sbend_chain --inspect out-tm
python -m studies.sbend_chain --report-output
python -m studies.sbend_chain --report
python -m studies.sbend_chain --report-bs
```

В `--dry-run` готовы четыре основных случая `in-te`, `in-tm`, `out-te`, `out-tm`, правый TE `mirror-te` и контрольная более мелкая сетка `pilot-te`. Чистые возбуждения отдельных чётностей остаются дополнительными задачами. Графики появятся в `results/studies/sbend-chain-r150*`. Для графиков достаточно Python и локального кэша. Для запуска новых 2D- и 3D-задач установите `python -m pip install -e ".[comsol]"` и используйте COMSOL 6.4 с подходящей лицензией. [Настройки сетки, решателя и команды запуска](sbend-comsol-run.md)

Для ручного просмотра решения откройте нужную MPH из `exports/recovery/` в COMSOL Desktop 6.4. Для новой геометрии или возбуждения используйте адаптеры Python. Идентификатор задачи зависит от параметров и шаблонов, поэтому новые расчёты получают отдельные каталоги. [Физическая модель и опорные плоскости](sbend-chain.md)

В архиве сохранены исходные численные результаты на рабочей сетке 0,29/0,70 мкм. Расчёт даёт предварительное распределение по плечам и фазу. Суммарная мощность в части графиков превышает входные 1 Вт, поэтому потери по этой сборке пока не подтверждены. [Отчёт по передаче всего BS](../results/studies/sbend-chain-r150-bs/README.md)
