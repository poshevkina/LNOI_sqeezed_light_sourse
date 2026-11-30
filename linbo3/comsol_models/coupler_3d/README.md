# Прямой 3D-каплер

`StraightCoupler3D` в `model.py` настраивает четыре Numeric-порта и BMA, затем Frequency Domain, g=0,8 мкм, TE/TM.
`ports.py` задаёт порядок портов, `inputs.py` сверяет материалы, `solver.py` выгружает поля и потоки.
Исходник — `lnoi_coupler_3d_numeric_source.mph`; результаты — в `results/comsol/coupler-3d-numeric/`.
Прежний UserDefined-код находится только в `legacy/coupler_3d/`.
[Инструкция](../../../docs/coupler-3d.md)
