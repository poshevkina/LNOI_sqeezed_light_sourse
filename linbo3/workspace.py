"""Paths, stores and compute permission for one research workflow."""

from pathlib import Path

from .case_cache import SpectrumCache
from .comsol_models.cache import ComsolRunStore, FieldCache
from .comsol_models.result_cache import ComsolResultCache
from .storage import AnalysisCache, ReportStore, analysis_root


class Workspace:
    def __init__(self, project_dir, *, results_root=None, field_root=None,
                 analysis_profile="main", allow_compute=False):
        self.project_dir = Path(project_dir).resolve()
        self.results_root = (self.project_dir / "results" if results_root is None
                             else Path(results_root).resolve())
        self.field_root = (self.results_root.parent / "field_maps" if field_root is None
                           else Path(field_root).resolve())
        analysis_root(self.results_root, profile=analysis_profile)
        self.analysis_profile = analysis_profile
        self.allow_compute = allow_compute
        self.fields = FieldCache(self.field_root)
        self.comsol_runs = ComsolRunStore()
        self.comsol_results = ComsolResultCache(self.results_root / "comsol")
        self.spectra = SpectrumCache(self.results_root)
        self.analysis = AnalysisCache(analysis_profile)
        self.reports = ReportStore(self.results_root)
