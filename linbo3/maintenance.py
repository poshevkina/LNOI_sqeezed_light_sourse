"""Audit data and quarantine unreferenced SPDC cases; default operation is read-only."""
import argparse
import csv
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from .artifacts import file_hash, file_lock, read_json, write_json, utc_now

_local = threading.local()

@contextmanager
def maintenance_guard(results, *, wait=True):
    root = Path(results).resolve()
    held = getattr(_local, 'held', set())
    if str(root) in held:
        yield
        return
    with file_lock(root/'.maintenance.lock', wait=wait):
        _local.held = held | {str(root)}
        try: yield
        finally: _local.held = held


def checked(path, owner):
    path, owner = Path(path), Path(owner).resolve()
    if not path.resolve().is_relative_to(owner) or path.resolve()==owner:
        raise ValueError(f'Путь вне разрешённого каталога: {path}')
    for item in (path, *path.parents):
        if item==owner: break
        if item.is_symlink() or getattr(item,'is_junction',lambda:False)():
            raise ValueError(f'Ссылка/junction не допускается: {item}')
    return path.resolve()


def references(project):
    project = Path(project).resolve(); refs = set()
    def collect(value, base):
        if isinstance(value,str) and value.lower().endswith('.npz'):
            for anchor in (base, project): refs.add((anchor/value).resolve())
        elif isinstance(value,dict):
            for x in value.values(): collect(x,base)
        elif isinstance(value,list):
            for x in value: collect(x,base)
    for path in (project/'results').rglob('*'):
        if not path.is_file() or '.quarantine' in path.parts or path.suffix not in ('.json','.csv'):continue
        # Fail closed: an unreadable report must never make its cases appear unused.
        if path.suffix=='.json': collect(read_json(path),path.parent)
        else:
            with path.open(encoding='utf-8-sig',newline='') as stream:
                for row in csv.DictReader(stream):collect(row,path.parent)
    return refs


def snapshot(folder):
    return {p.name: file_hash(p) for p in sorted(folder.iterdir()) if p.is_file()}


def plan(project):
    project=Path(project).resolve(); refs=references(project); candidates=[]
    root=project/'results/cases'
    for folder in sorted(root.glob('*')):
        checked(folder,root)
        if not folder.is_dir() or (folder/'.keep').exists():continue
        files=list(folder.iterdir())
        if {f.name for f in files}!={'case.json','case.npz'} or any(not f.is_file() or f.is_symlink() for f in files):continue
        if (folder/'case.npz').resolve() in refs:continue
        if not read_json(folder/'case.json').get('case_key'):continue
        candidates.append(dict(path=folder.relative_to(project).as_posix(),bytes=sum(f.stat().st_size for f in files),files=snapshot(folder)))
    return dict(version=1, project=str(project),created_at=utc_now(),
                meaning='not referenced by current CSV/JSON; potentially useful history, not proven waste',candidates=candidates)


def quarantine(project, saved_plan):
    project=Path(project).resolve()
    if saved_plan.get('version')!=1 or Path(saved_plan['project']).resolve()!=project:raise ValueError('План относится к другому проекту.')
    with maintenance_guard(project/'results',wait=False):
        current={x['path']:x for x in plan(project)['candidates']}
        selected=saved_plan['candidates']
        if any(current.get(x['path'])!=x for x in selected):raise ValueError('План устарел: появились ссылки, изменились файлы или .keep.')
        from datetime import datetime
        name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        target=project/'results/.quarantine'/name;target.mkdir(parents=True)
        write_json(target/'manifest.json',saved_plan)
        moved=[]
        try:
            for item in selected:
                src=checked(project/item['path'],project/'results/cases')
                dest=checked(target/src.name,project/'results/.quarantine')
                src.rename(dest);moved.append((src,dest))
        except OSError:
            for src,dest in reversed(moved):dest.rename(src)
            (target/'manifest.json').unlink();target.rmdir()
            raise
        return target


def manage_quarantine(project, name, *, purge=False):
    project=Path(project).resolve();base=project/'results/.quarantine'
    if Path(name).name!=name:raise ValueError('Ожидается ID карантина, не путь.')
    target=checked(base/name,base);meta=read_json(target/'manifest.json')
    if Path(meta['project']).resolve()!=project:raise ValueError('Другой проект.')
    if any(set(item.get('files',{}))!={'case.json','case.npz'} for item in meta['candidates']):raise ValueError('Некорректный состав карантина.')
    with maintenance_guard(project/'results',wait=False):
        pending=[]
        for item in meta['candidates']:
            original=checked(project/item['path'],project/'results/cases')
            folder=checked(target/original.name,base)
            if not folder.exists():continue
            if snapshot(folder)!=item['files'] or len(list(folder.iterdir()))!=2:
                raise ValueError('Содержимое карантина изменилось.')
            if not purge and original.exists():raise ValueError('Случай уже существует; перезапись запрещена.')
            pending.append((item,original,folder))
        for item,original,folder in pending:
            if purge:
                for filename in item['files']:checked(folder/filename,base).unlink()
                folder.rmdir()
            else:folder.rename(original)
        (target/'manifest.json').unlink();target.rmdir()


def audit(project, *, repair=False):
    project=Path(project).resolve();rows=[]
    for status_path in sorted((project/'results/comsol').glob('*/status.json')):
        status=read_json(status_path); missing=[]
        for ref in status_path.parent.glob('w_*/*_field.json'):
            value=read_json(ref)
            if not (ref.parent/value['npz']).resolve().is_file():missing.append(str(ref.relative_to(project)))
        active=None;lock=status_path.parent/'.run.lock'
        if lock.exists():
            try:
                with file_lock(lock,wait=False):
                    active=False
                    if repair and read_json(status_path).get('state')=='running':
                        status=read_json(status_path)
                        status.update(state='interrupted',error='No active run lock; repaired by maintenance audit',checked_at=utc_now())
                        for bands in status.get('pairs',{}).values():
                            for pair in bands.values():
                                if pair.get('state')=='running':pair['state']='interrupted'
                        write_json(status_path,status)
            except BlockingIOError:active=True
        rows.append(dict(run=status_path.parent.name,state=status.get('state'),active_lock=active,missing_fields=len(missing)))
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--plan',type=Path,help='Save a reviewable candidate list; does not remove data')
    action.add_argument('--quarantine',type=Path,help='Apply a saved plan by moving cases into quarantine')
    action.add_argument('--restore',help='Restore quarantine ID')
    action.add_argument('--purge',help='Permanently delete quarantine ID')
    action.add_argument('--repair-status',action='store_true')
    args=parser.parse_args(argv)
    try:
        if args.quarantine:print(quarantine(args.project,read_json(args.quarantine)))
        elif args.restore or args.purge:manage_quarantine(args.project,args.restore or args.purge,purge=bool(args.purge))
        else:
            result=plan(args.project)
            if args.plan:write_json(args.plan,result)
            print(json.dumps(dict(runs=audit(args.project,repair=args.repair_status),
                 candidate_cases=len(result['candidates']),candidate_MiB=round(sum(x['bytes'] for x in result['candidates'])/2**20,2)),ensure_ascii=False,indent=2))
    except (OSError,ValueError,KeyError) as error:parser.exit(1,f'Error: {error}\n')

if __name__=='__main__':main()
