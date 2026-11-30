# Сохранённые отчёты

## SPDC

Источник — [завершённый прогон COMSOL](comsol/w0.4-0.7um_6widths__58b445c501cca79a/config.json) для ширин 0,4, 0,45, 0,5, 0,55, 0,6 и 0,7 мкм. Отчёты получены из готовых карт полей. Численные случаи и превью доступны в [общем кэше](cases/).

- [Полиномы 1–6 для серии ширин](studies/fit-effect-w04-w07/k_by_width.png) и [численная сводка](studies/fit-effect-w04-w07/summary.csv).
- [Общий сценарий сравнения полиномов](studies/fit-effect/k_by_width.png) и [численная сводка](studies/fit-effect/summary.csv).
- [Полином шестой степени без пространственной классификации](studies/unclassified/k_by_width.png) и [численная сводка](studies/unclassified/summary.csv).
- [Пространственно классифицированные моды при 2000 фс](studies/spatial-single/schmidt_number_vs_width.png) и [численная сводка](studies/spatial-single/summary.csv).
- [Серия импульсов 250–2000 фс](studies/pulse-series/K_vs_duration.png) и [численная сводка](studies/pulse-series/summary.csv).

Ширина 0,4 мкм исключена из сводок SPDC, поскольку ветвь IS не прошла проверку на 1,61 мкм. При общем отборе PUMP на 0,45 мкм число допустимых решений уменьшается на 0,82 мкм, поэтому эту ширину пропускают сравнение фитов и сценарий без классификации. Пространственные сценарии отслеживают выбранные ветви отдельно, и на 0,45 мкм в сводки вошли подтверждённые моды. Подробности записаны в [диагностике ветвей](studies/fit-effect-w04-w07/pairs.csv) и [пространственной диагностике](studies/spatial-single/spatial_diagnostics.csv).

Отчёты и компактные случаи достаточны для просмотра. Для повторного отслеживания ветвей понадобятся локальные карты COMSOL. Настройки текущего ноутбука источника описаны в [руководстве](../docs/workflow.md).

## Отчёты по ответвителям

- S-ответвитель · [базовая сводка](studies/sbend/summary.csv) · [серия радиусов](studies/sbend-radii/) · [разбор графиков](../docs/sbend-radius-study.md)
- 2D-пара · [графики и таблицы](studies/coupled-modes/) · [руководство](../docs/coupled-2d.md)
- Прямой 3D-ответвитель · [сравнение TE и TM](studies/coupler-3d-compare-g0p8-16layers/) · [пилот](studies/coupler-3d-pilot/) · [точка quasi-TE](studies/coupler-3d-single-g0p8-quasi-te-16layers/) · [точка quasi-TM](studies/coupler-3d-single-g0p8-quasi-tm-16layers/)

Графики и таблицы открываются после клонирования. Для загрузки исходных полей по ссылкам из таблиц нужен локальный расчётный кэш.
