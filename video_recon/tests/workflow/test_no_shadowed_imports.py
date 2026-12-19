"""A function that assigns a name the module imports makes that name local in the whole function: every call of the
imported function there then fails (UnboundLocalError) on the branches that did not assign it. One such local silently
broke the automatic registration of two operations in every video session; agents could only work around it."""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / 'obj_retarget'
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def imported(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            names |= {a.asname or a.name for a in node.names}
        elif isinstance(node, ast.Import):
            names |= {(a.asname or a.name).split('.')[0] for a in node.names}
    return names


def own_nodes(fn):
    """The nodes of fn's own scope (not of the functions, lambdas or classes inside it)."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def shadowed(path):
    tree = ast.parse(path.read_text())
    names = imported(tree)
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(own_nodes(fn))
        stores = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        declared = {name for n in nodes if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
        calls = {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for name in sorted((stores & names & calls) - declared):
            yield f'{path.relative_to(PACKAGE.parent)}:{fn.lineno} {fn.name} assigns and calls the imported {name}'


def test_no_function_assigns_a_name_it_also_calls_as_the_modules_import():
    found = [line for path in sorted(PACKAGE.rglob('*.py')) for line in shadowed(path)]
    assert not found, '\n'.join(found)


def test_the_check_finds_a_local_that_hides_an_imported_function(tmp_path):
    sample = tmp_path / 'sample.py'
    sample.write_text('from os.path import join\n\ndef run(op):\n    if op == "a":\n        join = 1\n'
                      '        return join\n    return join("x", "y")\n')
    global PACKAGE
    keep, PACKAGE = PACKAGE, tmp_path
    try:
        assert len(list(shadowed(sample))) == 1
    finally:
        PACKAGE = keep
