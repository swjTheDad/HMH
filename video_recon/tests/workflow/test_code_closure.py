"""A cache key follows the code its result depends on: change a module the solve uses and the key changes."""
import shutil
from pathlib import Path

import pytest

from obj_retarget import code_closure as C

ROOT = Path(__file__).resolve().parents[2]


def test_handseq_operation_closure_has_semantic_and_numerical_dependencies():
    closure = C.files('obj_retarget.video_task.operations:run', select=('op', 'handseq_solve'))
    files = {p.relative_to(ROOT).as_posix() for p in closure}
    assert {f'obj_retarget/humanfit/handseq/{name}.py' for name in ('plans', 'portfolio', 'reuse', 'solver')} <= files
    assert 'obj_retarget/contact_audit/compare.py' in files


def package(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / 'pkg' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def names(tmp_path, *entries):
    return {p.relative_to(tmp_path / 'pkg').as_posix() for p in C.files(*entries, root=tmp_path, package='pkg')}


def test_the_closure_follows_what_a_function_references_not_what_its_module_imports(tmp_path):
    root = package(tmp_path, {
        '__init__.py': '',
        'a.py': 'from .b import helper, CONSTANT\nfrom . import c as other\nfrom .unused import nothing\n\n'
                'def used():\n    return helper() + CONSTANT\n\n'
                'def lazy():\n    from .d import late\n    return late() + other.one()\n\n'
                'def alone():\n    return 1\n',
        'b.py': 'from .e import deep\nCONSTANT = 2\n\ndef helper():\n    return deep()\n\ndef spare():\n    from .f import far\n    return far()\n',
        'c.py': 'def one():\n    return 1\n\ndef two():\n    from .f import far\n    return far()\n',
        'd.py': 'def late():\n    return 3\n',
        'e.py': 'def deep():\n    return 4\n',
        'f.py': 'def far():\n    return 5\n',
        'unused.py': 'def nothing():\n    return 0\n',
        'sub/__init__.py': 'SETTING = 1\n',
        'sub/g.py': 'from .. import b\n\nclass Thing:\n    def run(self):\n        return b.helper()\n\ndef whole(module=b):\n    return module\n',
    })
    assert names(root, 'pkg.a:alone') == {'__init__.py', 'a.py'}
    assert names(root, 'pkg.a:used') == {'__init__.py', 'a.py', 'b.py', 'e.py'}             # not f.py: spare() is not used
    assert names(root, 'pkg.a:lazy') == {'__init__.py', 'a.py', 'c.py', 'd.py'}             # an import inside the function
    assert names(root, 'pkg.sub.g:Thing') == {'__init__.py', 'sub/__init__.py', 'sub/g.py', 'b.py', 'e.py'}   # a class: its methods
    assert 'f.py' in names(root, 'pkg.sub.g:whole')                                         # a module handed around: all of it
    assert names(root, 'pkg.a') >= {'a.py', 'b.py', 'c.py', 'd.py', 'e.py', 'unused.py'}    # a whole module
    with pytest.raises(ValueError):
        C.files('pkg.a:missing', root=root, package='pkg')
    with pytest.raises(ValueError):
        C.files('other.a', root=root, package='pkg')


def test_a_change_in_a_used_module_changes_the_identity_and_only_such_a_change(tmp_path):
    root = package(tmp_path, {
        '__init__.py': '', 'a.py': 'from .b import helper\n\ndef used():\n    return helper()\n',
        'b.py': 'def helper():\n    return 1\n', 'c.py': 'def other():\n    return 2\n'})
    key = lambda: C.identity('pkg.a:used', root=root, package='pkg')
    before = key()
    (root / 'pkg' / 'c.py').write_text('def other():\n    return 3\n')
    assert key() == before                                               # not used: the cached result is still this code's
    (root / 'pkg' / 'b.py').write_text('def helper():\n    return 2\n')
    assert key() != before


def test_finite_support_and_size_evidence_are_in_the_calibration_closure():
    used = {p.relative_to(ROOT / 'obj_retarget').as_posix() for p in C.files('obj_retarget.asset_fit.scene_fit:run')}
    assert {'asset_fit/size_basis.py', 'asset_fit/stability.py', 'support_surface.py'} <= used


def test_the_solve_key_covers_the_modules_the_solve_uses():
    """The modules a key kept by hand had left out (how the object stands, what the video shows of its print, its
    symmetries, its distance field), and every other module the solve reaches."""
    used = {p.relative_to(ROOT / 'obj_retarget').as_posix() for p in C.files('obj_retarget.object_refinement.session:solve')}
    assert {'object_refinement/session.py', 'object_refinement/solver.py', 'object_refinement/source.py',
            'object_refinement/support.py', 'object_refinement/observations.py', 'object_refinement/audit.py',
            'object_refinement/flow.py', 'object_refinement/window.py', 'object_refinement/branches.py',
            'object_refinement/physics.py', 'fields.py', 'render.py', 'scene.py', 'object_units.py',
            'workflow/object_environment.py', 'workflow/object_continuity.py'} <= used
    assert not any(name.startswith('humanfit/') for name in used)        # by what is referenced, not by what is imported
    audited = {p.relative_to(ROOT / 'obj_retarget').as_posix() for p in C.files('obj_retarget.object_refinement.audit:audit')}
    assert {'object_refinement/support.py', 'shared_object_scale/statics.py', 'asset_fit/static_poses.py'} <= audited


@pytest.mark.parametrize('changed', ['object_refinement/support.py', 'fields.py', 'workflow/object_environment.py',
                                     'object_refinement/observations.py'])
def test_editing_a_module_the_solve_uses_changes_the_solve_key(tmp_path, changed):
    """On a copy of the package: the key of the solve before and after one used module is edited."""
    for file in (ROOT / 'obj_retarget').rglob('*.py'):
        target = tmp_path / file.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, target)
    from obj_retarget.object_refinement.storage import SOLVE
    key = lambda: C.identity(SOLVE, root=tmp_path, package='obj_retarget')
    before = key()
    assert before == C.identity(SOLVE)                                   # the copy is the code
    with (tmp_path / 'obj_retarget' / 'humanfit' / 'fit.py').open('a') as f:
        f.write('\n# an edit of a module the solve does not use\n')
    assert key() == before
    with (tmp_path / 'obj_retarget' / changed).open('a') as f:
        f.write('\n# an edit of a module the solve uses\n')
    assert key() != before
