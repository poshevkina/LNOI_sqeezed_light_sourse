"""Four native Boundary Mode Analyses and Frequency Domain at g=0.8 um."""
import argparse
import os
import tempfile
from pathlib import Path
from time import monotonic
import numpy as np
import pandas as pd
from ...artifacts import file_hash, read_json, write_json, save_arrays, digest_json, relative_path, file_lock, atomic_path
from ...comsol_session import open_model, solve_study
from ...mode_classification import read_cross_section
from ..coupled import CoupledWaveguides2D
from ..coupled.model import MODEL_PATH as MODEL_2D, SOURCE_PATH as SOURCE_2D
from ..coupled.template import build_template as build_2d
from ..coupled.analysis import load_mode_field
from ..coupled.plots import component_parity
from .inputs import validate_materials
from .solver import _extract, _planes, SILICA
from .ports import PORTS

ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path(__file__).with_name('lnoi_coupler_3d_numeric_source.mph')
FAMILIES=('quasi-TE','quasi-TM')
BMA=('bma','bma1','bma2','bma3')
GAP=.8
WORKFLOW_VERSION=1

def load_pair(report, family):
    """Use a confirmed 2D pair, checking actual component symmetry and field SHA."""
    report=Path(report)
    config=read_json(report/'config.json')
    if not np.isclose(config['width_um'],.5) or not np.isclose(config['wavelength_um'],1.55):
        raise ValueError('2D report must use w=0.5 um and wavelength=1.55 um')
    pairs=pd.read_csv(report/'pairs.csv')
    selected=pairs[(np.isclose(pairs.gap_um,GAP)) & (pairs.family==family) & (pairs.status=='paired')]
    if len(selected)!=1:raise ValueError(f'No confirmed 2D pair for {family} at g=0.8')
    candidates=pd.read_csv(report/'candidates.csv'); result={}
    for identifier in selected.iloc[0][['first_id','second_id']]:
        shift,outer,sol=identifier.split(':')
        rows=candidates[np.isclose(candidates.gap_um,GAP)&np.isclose(candidates['shift'],float(shift))
                        &(candidates.outer_solnum==int(outer))&(candidates.solnum==int(sol))]
        if len(rows)!=1:raise ValueError('Ambiguous 2D solution identifier')
        row=rows.iloc[0];ref=(report/row.field_reference).resolve()
        field=load_mode_field(ref,outer_solnum=int(outer),solnum=int(sol))
        parity=component_parity(field,0 if family=='quasi-TE' else 1)
        if abs(parity)<.9 or abs(row.neff_imag)>1e-6:raise ValueError('Unconfirmed 2D mode symmetry or loss')
        label='symmetric' if parity>0 else 'antisymmetric'
        if label in result:raise ValueError('2D modes have the same component symmetry')
        result[label]=dict(neff=float(row.neff_real),solution_id=identifier,
                           field_sha256=read_json(ref)['field_sha256'])
    if set(result)!={'symmetric','antisymmetric'}:raise ValueError('Incomplete 2D pair')
    model=(report/config['model']).resolve()
    validate_materials(SOURCE,model)
    if read_cross_section(model.parent,dict(model=str(model))) != read_cross_section(SOURCE.parent,dict(model=str(SOURCE))):
        raise ValueError('2D and 3D core cross sections differ')
    return result

def ensure_2d(results, families, *, solve=False):
    from studies.coupled_modes import _runs, build_report, FIELD_GRID, DENSE_GRID, MESH_SCALE
    reports=[results/'studies'/'coupled-modes',results/'studies'/'coupled-modes-pilot']
    for report in reports:
        try:return report,{family:load_pair(report,family) for family in families}
        except (OSError,ValueError,KeyError):pass
    if not solve:
        raise FileNotFoundError('No verified 2D pair at g=0.8. Use --solve to calculate missing 2D data first.')
    if not MODEL_2D.is_file():build_2d(SOURCE_2D,MODEL_2D)
    model=CoupledWaveguides2D(MODEL_2D,results_root=results)
    base=_runs(model,[GAP],solve=True,dry_run=False)
    dense=_runs(model,[GAP],solve=True,dry_run=False,grid=DENSE_GRID)
    fine=_runs(model,[GAP],solve=True,dry_run=False,scale=MESH_SCALE)
    build_report(model,base,base,[('dense_sampling',GAP,dense),('finer_mesh',GAP,fine)],
                 [GAP],name='coupled-modes-pilot')
    report=reports[1]
    return report,{family:load_pair(report,family) for family in families}

def shifts_for_ports(pair):
    # Preserve the supplied model's mapping: ports 1/3 antisymmetric, 2/4 symmetric.
    return [pair['antisymmetric']['neff'],pair['symmetric']['neff']]*2

def configure(model, pair, family):
    """Preserve geometry, port phases/powers, mesh, waves and the native five-step study."""
    java=model.java;study=java.study('std4');physics=java.component('comp2').physics('ewbe')
    if list(study.feature().tags())!=list(BMA)+['freq']:raise ValueError('Expected four BMA steps followed by Frequency Domain')
    model.parameter('g','0.8[um]')
    model.parameter('w','0.5[um]');model.parameter('lbd0','1.55[um]')
    shifts=shifts_for_ports(pair)
    for i,(step,port,shift) in enumerate(zip(BMA,PORTS,shifts,strict=True),1):
        feature=physics.feature(port)
        if str(feature.getString('PortType'))!='Numeric':raise ValueError(f'{port} must stay Numeric')
        if str(feature.getString('PortName'))!=str(i):raise ValueError('Port numbering differs from supplied model')
        bma=study.feature(step);bma.set('PortName',str(i))
        bma.set('shiftactive','on');bma.set('shift',f'{shift:.16g}')
        bma.set('neigsactive','on');bma.set('neigs','1')
        bma.label(f'{family} / port {i} / '+('antisymmetric' if i%2 else 'symmetric'))
    active=[str(tag) for tag in java.sol().tags() if java.sol(tag).isAttached() and java.sol(tag).study()=='std4']
    if len(active)!=1:raise ValueError(f'Expected one native solver sequence, found {active}')
    sequence=java.sol(active[0])
    eig=[tag for tag in sequence.feature().tags() if sequence.feature(tag).getType()=='Eigenvalue']
    if len(eig)!=4:raise ValueError('Expected four native eigenvalue solvers')
    for tag,shift in zip(eig,shifts,strict=True):
        sequence.feature(tag).set('shift',f'{shift:.16g}');sequence.feature(tag).set('neigs','1')
    return active[0],shifts

def prepare(path,pair,family):
    with atomic_path(path) as temporary:
        with open_model(SOURCE,cores=4,label=f'Prepare numeric ports: {family}') as (_,model):
            configure(model,pair,family)
            # Rebind only external material files. Preserve the supplied physical workflow.
            model.java.func('int4').set('sourcetype','user')
            model.java.func('int4').set('filename',str(SILICA))
            model.save(temporary)

def read_bma_neff(java, solution):
    # Native BMA uses lambda = -i*beta. Each StoreSolution retains its own eigenvalue.
    # Reading all beta_i from the last BMA dataset is invalid: that dataset is only mode 4.
    sequence=java.sol(solution); actual=[]
    for tag in ('su1','su2','su3','su4'):
        stored_tag=str(sequence.feature(tag).getString('sol'))
        if stored_tag=='none':raise ValueError('Boundary mode solution was not stored')
        stored=java.sol(stored_tag)
        if stored.isEmpty():raise ValueError('Boundary mode solution is empty')
        value=np.asarray(stored.getPValsImag(),dtype=float)
        if value.size!=1 or not np.isfinite(value).all() or value[0]>=0:
            raise ValueError('Expected one forward BMA eigenvalue lambda=-i*beta per port')
        actual.append(float(-value[0]*1.55e-6/(2*np.pi)))
    return actual


def execute(path, folder, pair, family):
    with open_model(path,cores=4,label=f'Numeric BMA + Frequency: {family}') as (client,model):
        solution,shifts=configure(model,pair,family)
        component=model.java.component('comp2');geometry=component.geom('geom2');geometry.run()
        inlet,outlet=_planes(geometry,component.physics('ewbe'));direction=int(np.sign(outlet-inlet))
        start=monotonic()
        solve_study(client,model,str(model.java.study('std4').label()),log=folder/'comsol.log',label=family)
        bounds=np.asarray(geometry.getBoundingBox()).reshape(3,2)
        arrays=_extract(model.java,solution,bounds,inlet,direction)
        # The native BMA beta values must be compared with the requested shifts, not assumed equal.
        actual=read_bma_neff(model.java,solution)
        if any(abs(a-b)>2e-3 for a,b in zip(actual,shifts,strict=True)):
            raise ValueError(f'BMA selected modes too far from 2D references: {actual}')
        return dict(arrays,bma_neff=np.asarray(actual),bma_search_neff=np.asarray(shifts),
                    elements=np.array(int(component.mesh('mesh2').getNumElem())),
                    dof=np.array(int(model.java.sol(solution).getSize()[0])),elapsed_s=np.array(monotonic()-start))

def run(results, *, families=FAMILIES, solve=False, prepare_only=False, dry_run=False):
    import matplotlib
    matplotlib.use('Agg')
    report,pairs=ensure_2d(results,families,solve=solve or prepare_only)
    rows=[];target=results/'studies'/'coupler-3d'
    for family in families:
        pair=pairs[family]
        recipe=dict(workflow='numeric-bma',version=WORKFLOW_VERSION,gap_um=GAP,family=family,
                    source_sha256=file_hash(SOURCE),silica_sha256=file_hash(SILICA),modes=pair)
        key=digest_json(recipe)[:16]
        folder=results/'comsol'/'coupler-3d-numeric'/f'{family.lower()}-{key}'
        path=folder/'model.mph';field=folder/'sections.npz';manifest=folder/'complete.json'
        ready=False
        try:ready=read_json(manifest)==dict(recipe,sha256=file_hash(field),prepared_sha256=file_hash(path))
        except (OSError,ValueError):pass
        print(f'{family}: g=0.8; ports [asym,sym,asym,sym] n_eff={shifts_for_ports(pair)}; '+('cached' if ready else 'missing'),flush=True)
        row=dict(family=family,gap_um=GAP,status='solved' if ready else 'missing',model=str(path),
                 npz=str(field),source_2d=str(report),**{f'port_{i}_search_neff':v for i,v in enumerate(shifts_for_ports(pair),1)})
        if not dry_run and (solve or prepare_only):
            folder.mkdir(parents=True,exist_ok=True)
            with file_lock(folder/'.case.lock'):
                if not path.is_file():prepare(path,pair,family)
                if prepare_only:row['status']='prepared' if not ready else 'solved'
                elif not ready:
                    try:
                        arrays=execute(path,folder,pair,family)
                        save_arrays(field,arrays);write_json(manifest,dict(recipe,sha256=file_hash(field),prepared_sha256=file_hash(path)))
                        row['status']='solved'
                    except Exception as error:
                        row.update(status='error',diagnostic=str(error));write_json(folder/'error.json',dict(error=str(error)))
        if row['status']=='solved' and not dry_run:
            from studies.coupler_3d import case_metrics
            from types import SimpleNamespace
            from studies.coupler_3d import plot_case, plot_volume
            with np.load(field,allow_pickle=False) as data:
                arrays={key:data[key] for key in data.files}
            row.update(case_metrics(arrays))
            row['input_localized_left']=row['left_in']>=.95
            row['prediction_cross_200um']=float(np.sin(np.pi*(pair['symmetric']['neff']-pair['antisymmetric']['neff'])*200/1.55)**2)
            geometry=read_cross_section(SOURCE.parent,dict(model=str(SOURCE)))
            case=SimpleNamespace(layers=7,excitation=SimpleNamespace(gap_um=GAP,family=family,width_um=.5,input_left=row['input_localized_left'],
                                 beta=np.array(shifts_for_ports(pair)[:2])*2*np.pi/1.55e-6))
            target.mkdir(parents=True,exist_ok=True)
            plot_case(target,case,arrays,geometry)
            plot_volume(target/f'{family}_diagnostics.png',case,arrays,arrays)
        rows.append(row)
        if not dry_run:
            target.mkdir(parents=True,exist_ok=True)
            write_csv=pd.DataFrame(rows)
            # Preserve the other polarization when running a single requested family.
            old=target/'summary.csv'
            if old.is_file():
                previous=pd.read_csv(old)
                if 'workflow' in previous:write_csv=pd.concat([previous[~previous.family.isin([r['family'] for r in rows])],write_csv],ignore_index=True)
            write_csv['workflow']='numeric-bma';write_csv.to_csv(old,index=False)
            write_json(target/'config.json',dict(workflow='numeric-bma',gap_um=GAP,families=list(families),source_2d=str(report),source=str(SOURCE)))
    return rows

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=ROOT/'results')
    parser.add_argument('--family',choices=FAMILIES)
    parser.add_argument('--scratch-dir',type=Path,help='COMSOL temporary directory; choose a disk with enough free space')
    parser.add_argument('--gap',type=float,choices=[GAP],default=GAP)
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--solve',action='store_true')
    actions.add_argument('--prepare-mph',action='store_true')
    actions.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.scratch_dir:
        scratch=args.scratch_dir.resolve();scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=scratch) as check:
            check.write(b'write-check')
        for key in ('COMSOL_TMPDIR','TEMP','TMP'):
            os.environ[key]=str(scratch)
        tempfile.tempdir=str(scratch)
    try:
        rows=run(args.results_root.resolve(),families=(args.family,) if args.family else FAMILIES,
                 solve=args.solve,prepare_only=args.prepare_mph,dry_run=args.dry_run)
    except (OSError,ValueError,RuntimeError) as error:parser.exit(1,f'Error: {error}\n')
    if args.solve and any(r['status']!='solved' for r in rows):parser.exit(1,'Unsolved cases: see results/studies/coupler-3d/summary.csv\n')
