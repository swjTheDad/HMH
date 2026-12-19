"""Which source files a function's result depends on, read from the code itself.

A cache key that lists its modules by hand goes stale the day the function starts to use another module: the cache then
serves a result of the old code under the new. `files` follows what an entry function references instead, statically:
the functions, classes and constants it names, the imports inside it, and so on through every definition reached, in
this package only. A file is in the closure when any of its definitions is reached; its module-level statements and
its packages' `__init__` files count too, since importing it runs them.

Granularity is the definition, not the module: a module imported for one helper does not bring in the other modules its
unused functions import (followed module by module, one entry reaches most of the package and every key changes with
any edit). Where the code cannot be followed by name it is taken whole: a module handed around as a value brings all
its definitions, a class brings all its methods, a name both imported and defined brings both. What a string names at
run time (importlib, getattr on a module) is not seen.

A dispatcher (one function that runs one of many operations by a name it is given) reaches every operation's code,
so its closure would change with any of them. `select=(variable, value)` follows only what the entry function runs
when that variable has that value: the branches its `if variable == ...` and `if variable in (...)` tests rule out
are left aside (a test it cannot read keeps both sides).

    files('obj_retarget.object_refinement.session:solve')  ->  sorted paths
    identity(entry, ...)                                    ->  one digest of their contents
    identity(dispatcher, select=('op', 'baseline'))         ->  of what that one operation depends on
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the folder that holds this package
PACKAGE = Path(__file__).resolve().parent.name


class References(ast.NodeVisitor):
    """The names a piece of code reads, each with the attributes taken from it (`a.b.c` is ('a', ('b', 'c'))), and the
    import statements inside it."""

    def __init__(self):
        self.names, self.imports = [], []

    def visit_Attribute(self, node):
        chain, value = [], node
        while isinstance(value, ast.Attribute):
            chain.append(value.attr); value = value.value
        if isinstance(value, ast.Name):
            self.names.append((value.id, tuple(reversed(chain))))
        else:
            self.visit(value)

    def visit_Name(self, node):
        self.names.append((node.id, ()))

    def visit_Import(self, node):
        self.imports.append(node)

    def visit_ImportFrom(self, node):
        self.imports.append(node)


def bindings(node, package):
    """{bound name: (module, symbol or None)} of one import statement inside `package` (a list of name parts)."""
    out = {}
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.asname:
                out[a.asname] = (a.name, None)
            else:                                           # `import a.b` binds `a`; the chain names the rest
                out[a.name.split('.')[0]] = (a.name.split('.')[0], None)
    else:
        base = package[:len(package) - node.level + 1] if node.level else []
        module = '.'.join(base + ([node.module] if node.module else []))
        for a in node.names:
            out[a.asname or a.name] = (module, a.name)
    return out


class Module:
    def __init__(self, name, file):
        self.name, self.file = name, file
        self.package = name.split('.') if file.name == '__init__.py' else name.split('.')[:-1]
        self.defs, self.imports, self.body = {}, {}, []
        for node in ast.parse(file.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defs.setdefault(node.name, []).append(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports.update(bindings(node, self.package))
            else:
                self.body.append(node)


def constants(module):
    """{name: value} of the module-level names assigned a literal (a tuple of operation names a test refers to)."""
    out = {}
    for node in module.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                pass
    return out


def chosen(test, name, value, known):
    """Whether a test of the variable `name` holds for `value`: True, False, or None when it is no such test."""
    if isinstance(test, ast.BoolOp):
        parts = [chosen(v, name, value, known) for v in test.values]
        if None in parts:
            return None
        return all(parts) if isinstance(test.op, ast.And) else any(parts)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = chosen(test.operand, name, value, known)
        return None if inner is None else not inner
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name) and test.left.id == name):
        return None
    other = test.comparators[0]
    if isinstance(other, ast.Name) and other.id in known:
        against = known[other.id]
    else:
        try:
            against = ast.literal_eval(other)
        except (ValueError, TypeError, SyntaxError):
            return None
    op = test.ops[0]
    try:
        if isinstance(op, (ast.Eq, ast.NotEq)):
            return (value == against) == isinstance(op, ast.Eq)
        if isinstance(op, (ast.In, ast.NotIn)):
            return (value in against) == isinstance(op, ast.In)
    except TypeError:
        pass
    return None


def selected(statements, name, value, known):
    """The statements that can run when `name` is `value`: an `if` on it gives its body or its else, others stay whole."""
    out = []
    for node in statements:
        holds = chosen(node.test, name, value, known) if isinstance(node, ast.If) else None
        if holds is None:
            out.append(node)
        else:
            out += selected(node.body if holds else node.orelse, name, value, known)
    return out


class Closure:
    def __init__(self, root=ROOT, package=PACKAGE):
        self.root, self.package = Path(root), package
        self.modules, self.done, self.todo = {}, set(), []

    def path(self, name):
        if name != self.package and not name.startswith(self.package + '.'):
            return None
        base = self.root.joinpath(*name.split('.'))
        for file in (base / '__init__.py', base.with_suffix('.py')):
            if file.is_file():
                return file
        return None

    def module(self, name):
        """The parsed module (its packages' __init__ and its own module-level statements queued), or None outside."""
        if name not in self.modules:
            file = self.path(name)
            self.modules[name] = Module(name, file) if file else None
            if file:
                parts = name.split('.')
                for k in range(1, len(parts)):
                    self.module('.'.join(parts[:k]))
                self.todo += [(name, node) for node in self.modules[name].body]
        return self.modules[name]

    def symbol(self, name, symbol):
        """Queue what `symbol` of module `name` is: a submodule (whole), its definitions, or what it re-exports."""
        if self.path(f'{name}.{symbol}'):
            return self.whole(f'{name}.{symbol}')
        module = self.module(name)
        if module is None or (name, symbol) in self.done:
            return
        self.done.add((name, symbol))
        self.todo += [(name, node) for node in module.defs.get(symbol, [])]
        if symbol in module.imports:
            self.bound(module.imports[symbol], ())

    def whole(self, name):
        module = self.module(name)
        if module is not None:
            for symbol in list(module.defs) + list(module.imports):
                self.symbol(name, symbol)

    def bound(self, binding, chain):
        """Follow an imported name used with the attribute chain `chain`."""
        name, symbol = binding
        if symbol is not None:
            if not self.path(f'{name}.{symbol}'):
                return self.symbol(name, symbol)           # an object: its attributes are its own
            name = f'{name}.{symbol}'
        chain = list(chain)
        while chain and self.path(f'{name}.{chain[0]}'):  # `import a.b` used as a.b.c
            name = f'{name}.{chain.pop(0)}'
        if chain:
            self.symbol(name, chain[0])
        else:
            self.whole(name)                               # the module itself, as a value

    def run(self, entries, select=None):
        for entry in entries:
            name, _, symbol = entry.partition(':')
            if self.module(name) is None:
                raise ValueError(f'{name} is not a module of {self.package}')
            if symbol and symbol not in self.modules[name].defs:
                raise ValueError(f'{name} defines no {symbol}')
            if select and symbol:               # only what the function runs for this value of its variable
                module = self.modules[name]
                self.done.add((name, symbol))
                for node in module.defs[symbol]:
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.todo.append((name, node))
                        continue
                    # one piece of code, as the function is: an import in one statement binds a name for the next
                    kept = selected(node.body, *select, constants(module))
                    self.todo.append((name, ast.Module(body=[*node.decorator_list, node.args, *kept], type_ignores=[])))
                continue
            self.symbol(name, symbol) if symbol else self.whole(name)
        while self.todo:
            name, node = self.todo.pop()
            module = self.modules[name]
            found = References(); found.visit(node)
            local = {}
            for statement in found.imports:
                local.update(bindings(statement, module.package))
            for source, symbol in local.values():          # an import inside the code runs when the code does
                submodule = symbol is not None and self.path(f'{source}.{symbol}')
                self.module(f'{source}.{symbol}' if submodule else source)
            for used, chain in found.names:
                if used in local:
                    self.bound(local[used], chain)
                if used in module.imports:
                    self.bound(module.imports[used], chain)
                if used in module.defs:
                    self.symbol(name, used)
        sources = {m.file for m in self.modules.values() if m is not None}
        companions = {p.with_suffix('.cpp') for p in sources}
        return sorted(sources | {p for p in companions if p.is_file()})


def files(*entries, root=ROOT, package=PACKAGE, select=None):
    """The package's source files that the entries ('package.module:function', or 'package.module' for all of it)
    depend on, sorted. select: (variable, value): of each entry function, only what runs when its variable has that
    value (a dispatcher's one operation)."""
    return Closure(root, package).run(entries, select)


_IDENTITIES = {}


def identity(*entries, root=ROOT, package=PACKAGE, select=None):
    """One digest of the contents of every file the entries depend on (relative path and SHA-256 of each). Computed
    once per process for the installed package: its code does not change under a running process."""
    key = (str(root), package, entries, select)
    if key in _IDENTITIES and Path(root) == ROOT:
        return _IDENTITIES[key]
    rows = {file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in files(*entries, root=root, package=package, select=select)}
    value = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    _IDENTITIES[key] = value
    return value
