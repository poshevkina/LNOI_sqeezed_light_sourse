"""Read-only data adapters for the source notebook; plotting stays in its cells."""
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import read_json
from .case_cache import validate_compact
from .dispersion import Mode
from .frequency import um_to_omega
from .interpolation import fit_dispersion
from .interpolation_study import source_signature
from .polynomial import DispersionStudy
from .spatial_workflow import SpatialStudy


def load_report(folder):
    folder = Path(folder).resolve()
    settings = read_json(folder / 'settings.json')
    if settings.get('state') != 'complete':
        raise ValueError(f'Исследование не завершено: {folder}')
    source = (folder / settings['comsol_path']).resolve()
    identity = settings.get('identity', {})
    settings = dict(settings, source_current=identity.get('source_signature') == source_signature(source))
    manifest = read_json(source / 'config.json')
    if settings['model_sha256'] != manifest['model_sha256']:
        raise ValueError('Различаются модели источника и отчёта.')
    return source, manifest, settings, pd.read_csv(folder / 'summary.csv', float_precision='round_trip')


def field_inventory(source, roots=()):
    records = []
    for reference in sorted(Path(source).glob('w_*/*_field.json')):
        metadata = read_json(reference)
        original = (reference.parent / metadata['npz']).resolve()
        candidates = [original]
        for root in roots:
            root = Path(root)
            candidates += [root / original.parent.name / original.name,
                           root / 'field_maps' / original.parent.name / original.name]
        actual = next((p for p in candidates if p.is_file()), None)
        records.append(dict(width_um=float(reference.parent.name[2:]), band=reference.stem.split('_')[0],
                            reference=str(reference), path=str(actual or original),
                            available=actual is not None, sha256=metadata.get('field_sha256')))
    return pd.DataFrame(records)


def restore_spatial(folder, source, manifest, settings, degree=6):
    """Re-fit already tracked branches; never infer/retrack branches from neff alone."""
    if not isinstance(degree, int) or degree not in range(1, 7):
        raise ValueError('Степень должна быть целым числом от 1 до 6.')
    folder = Path(folder)
    branches = pd.read_csv(folder / 'branches.csv', float_precision='round_trip')
    classification = pd.read_csv(folder / 'classification/classification.csv', float_precision='round_trip')
    metadata = pd.DataFrame(settings['identity']['modes'])
    raw, fits, errors, mapping = {}, {}, [], {}
    for width, modes in metadata.groupby('width_um', sort=True):
        mapping[width] = dict(zip(modes.pump_label, modes.pump_mode.astype(int)))
        raw[width] = {}; fits[width] = {degree: {}}
        for band in ('IS', 'PUMP'):
            raw[width][band] = {}; fits[width][degree][band] = {}
            csv = pd.read_csv(Path(source) / f'w_{width:g}' / f'{band}_raw.csv', float_precision='round_trip')
            b = branches[(branches.width_um == width) & (branches.band == band)]
            if b.empty:
                raise ValueError('В отчёте отсутствуют отслеженные ветви.')
            for index, part in b.groupby('mode'):
                part = part.sort_values('wavelength_um')
                joined = part.merge(csv, on=['wavelength_um', 'outer_solnum', 'solnum'],
                                    validate='one_to_one', suffixes=('_branch', '_raw'))
                if len(joined) != len(part) or any(not np.allclose(joined[f'{key}_branch'], joined[f'{key}_raw'],
                              rtol=0, atol=1e-12) for key in ('neff_real', 'neff_imag')):
                    raise ValueError('Сохранённая ветвь не соответствует исходным CSV.')
                mode = Mode(part.wavelength_um.to_numpy(), part.neff_real.to_numpy())
                poly = fit_dispersion(f'poly{degree}', mode.wavelength_um, mode.neff)
                raw[width][band][int(index)] = mode; fits[width][degree][band][int(index)] = poly
                residual = poly(um_to_omega(mode.wavelength_um)) - mode.neff
                errors.append(dict(width_um=width, degree=degree, branch=band, mode=int(index),
                                   RMSE=float(np.sqrt(np.mean(residual**2)))))
    study = DispersionStudy(raw, fits, pd.DataFrame(errors), metadata, mapping, (degree,), 0, 1,
                            manifest['pump_wavelength_um'])
    issues = pd.read_csv(folder / 'spatial_diagnostics.csv')
    identity = settings['identity']
    return SpatialStudy(study, metadata, issues, classification, identity['tracking'],
                        identity['signal_label'], identity['idler_label'], branches)


def read_case(folder, row):
    path = (Path(folder) / row['npz']).resolve()
    metadata = read_json(path.with_name('case.json'))
    if metadata.get('case_key') != row['case_key']:
        raise ValueError(f'Ключ случая не совпадает: {path}')
    with np.load(path, allow_pickle=False) as saved:
        case = {k: saved[k] for k in saved.files}
    points = int(metadata['points'])
    validate_compact(case, points)
    checks = {'K': float(case['K']), 'N_POINTS': points,
              't_fs': metadata['pulse_fwhm_fs'], 'DW': metadata['half_window_rad_per_fs'],
              'degree': int(str(metadata['method']).removeprefix('poly')), 'width_um': metadata['width_um']}
    for key, value in checks.items():
        if key in row and not np.isclose(float(row[key]), value, rtol=1e-10, atol=1e-12):
            raise ValueError(f'Строка отчёта и случай расходятся: {key}')
    return case


def matching_degree(table, degree, signal, idler):
    return bool((table.degree == degree).all() and (table.signal_label == signal).all()
                and (table.idler_label == idler).all())


ANALYSIS_VERSION = 1

def prepare_source_analysis(source, output, *, classification, tracking, degree=6,
                            signal_label='TM0', idler_label='TE0', force=False):
    """Reuse verified tracking/classification; cheap fits remain editable in the notebook."""
    from .artifacts import file_hash, file_lock, write_json
    from .mode_classification import classify_run, ClassificationReport
    from .spatial_workflow import prepare_spatial_study
    source, output = Path(source).resolve(), Path(output).resolve()
    inventory = field_inventory(source)
    if inventory.empty or not inventory.available.all():
        raise FileNotFoundError('Для классификации и отслеживания нужны все поля COMSOL.')
    for item in inventory.itertuples():
        if not item.sha256 or file_hash(item.path) != item.sha256:
            raise ValueError(f'Изменился файл поля: {item.path}')
    package = Path(__file__).parent
    recipe = dict(version=ANALYSIS_VERSION, source_signature=source_signature(source),
                  classification=classification, tracking=tracking,
                  signal_label=signal_label, idler_label=idler_label,
                  code={name:file_hash(package/name) for name in
                        ('mode_classification.py','modes.py','spatial_workflow.py')})
    output.mkdir(parents=True, exist_ok=True)
    marker = output/'analysis-cache.json'
    with file_lock(output/'.analysis.lock'):
        try:
            cached = read_json(marker)
            ready = cached['recipe'] == recipe and all(file_hash(output/name)==value
                         for name,value in cached['files'].items())
        except (OSError, ValueError, KeyError):
            ready = False
        if ready and not force:
            settings = read_json(output/'settings.json')
            spatial = restore_spatial(output, source, read_json(source/'config.json'), settings, degree)
            classified = ClassificationReport(output/'classification', spatial.classification, ())
            return classified, spatial, True
        classified = classify_run(source, output_dir=output/'classification', **classification)
        spatial = prepare_spatial_study(source, classified.table, degree=degree, tracking=tracking,
                                       signal_label=signal_label, idler_label=idler_label)
        spatial.branches.to_csv(output/'branches.csv', index=False)
        spatial.diagnostics.to_csv(output/'spatial_diagnostics.csv', index=False)
        write_json(output/'settings.json', dict(identity=dict(tracking=tracking,
             signal_label=signal_label,idler_label=idler_label,modes=spatial.modes.to_dict(orient='records'))))
        names=('classification/classification.csv','branches.csv','spatial_diagnostics.csv','settings.json')
        write_json(marker, dict(recipe=recipe, files={name:file_hash(output/name) for name in names}))
        return classified, spatial, False
