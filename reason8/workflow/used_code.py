"""Which top-level definitions of the package an edit changed, and which of them some code
reaches, read from the source without running it.

A definition is a module's function, class, assigned name or name bound by an import, the
unit an edit changes; the rest of a module's statements is one more definition,
``<module>``, reached whenever anything of the module is, since it runs on import. A
definition reaches the ones it names: of its own module, imported from another module of
the package, or as an attribute of an imported module of it. A class is one definition with
its methods.

What it cannot see: a definition reached only through ``getattr``, a string, or a module
imported in another way than by name; nor which method of an object of another module's
class is called, beyond the class itself being named on the way there.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

#: The definition that stands for a module's statements other than its definitions.
MODULE = "<module>"

type Definition = tuple[str, str]


def changed_definitions(before: Path, now: Path, files: Iterable[str]) -> set[Definition]:
    """The definitions of `files` (paths below the package folders `before` and `now`) that
    differ, were added or were removed; a file only one side has changes all of its
    definitions."""
    changed: set[Definition] = set()
    for name in files:
        earlier, later = _definitions(before / name), _definitions(now / name)
        changed |= {
            (name, definition)
            for definition in earlier.keys() | later.keys()
            if earlier.get(definition) != later.get(definition)
        }
    return changed


def reached(package: Path, roots: Iterable[Definition]) -> set[Definition]:
    """Every definition of the package folder `package` that the definitions `roots` reach,
    theirs included."""
    graph = _Graph(package)
    found: set[Definition] = set()
    todo = list(roots)
    while todo:
        current = todo.pop()
        if current in found:
            continue
        found.add(current)
        todo.extend(graph.named_by(*current))
        todo.append((current[0], MODULE))
    return found


class _Graph:
    """The definitions of the package's modules and what each names, read as needed."""

    def __init__(self, package: Path) -> None:
        self.package = package
        self._modules: dict[str, _Module | None] = {}

    def named_by(self, name: str, definition: str) -> list[Definition]:
        module = self._module(name)
        if module is None or definition not in module.nodes:
            return []
        targets = []
        for node in module.nodes[definition]:
            for part in ast.walk(node):
                match part:
                    case ast.Attribute(value=ast.Name(id=alias), attr=attribute) if (
                        alias in module.modules
                    ):
                        targets.extend([(name, alias), (module.modules[alias], attribute)])
                    case ast.Name(id=used) if used in module.imported:
                        targets.extend([(name, used), module.imported[used]])
                    case ast.Name(id=used) if used in module.modules:
                        targets.extend([(name, used), (module.modules[used], MODULE)])
                    case ast.Name(id=used) if used in module.nodes:
                        targets.append((name, used))
        return targets

    def _module(self, name: str) -> _Module | None:
        if name not in self._modules:
            path = self.package / name
            self._modules[name] = _Module(self, name, path) if path.is_file() else None
        return self._modules[name]

    def file_of(self, dotted: str) -> str | None:
        """The file of the package's module `dotted` (``reason8.context.table``)."""
        parts = dotted.split(".")
        if parts[0] != self.package.name:
            return None
        relative = "/".join(parts[1:])
        for candidate in (f"{relative}.py", f"{relative}/__init__.py"):
            if relative and (self.package / candidate).is_file():
                return candidate
        return None


class _Module:
    """One module's definitions and what its imports name: modules of the package by
    alias, and names imported from them."""

    def __init__(self, graph: _Graph, name: str, path: Path) -> None:
        tree = ast.parse(path.read_text())
        self.nodes = _nodes(tree)
        self.modules: dict[str, str] = {}
        self.imported: dict[str, Definition] = {}
        package = ".".join([graph.package.name, *Path(name).parent.parts])
        for node in ast.walk(tree):
            match node:
                case ast.Import(names=aliases):
                    for alias in aliases:
                        if (file := graph.file_of(alias.name)) and alias.asname:
                            self.modules[alias.asname] = file
                case ast.ImportFrom(module=source, names=aliases, level=level):
                    origin = _absolute(source, level, package)
                    for alias in aliases:
                        bound = alias.asname or alias.name
                        if file := graph.file_of(f"{origin}.{alias.name}"):
                            self.modules[bound] = file
                        elif file := graph.file_of(origin):
                            self.imported[bound] = (file, alias.name)


def _absolute(source: str | None, level: int, package: str) -> str:
    if not level:
        return source or ""
    parts = package.split(".")
    base = parts[: len(parts) - level + 1]
    return ".".join([*base, source] if source else base)


def _definitions(path: Path) -> dict[str, str]:
    """Each definition of the file, as the text of its syntax tree, which leaves out
    comments, docstrings, blank lines and where it stands."""
    if not path.is_file():
        return {}
    tree = _without_docstrings(ast.parse(path.read_text()))
    return {
        name: "\n".join(ast.dump(node) for node in nodes) for name, nodes in _nodes(tree).items()
    }


def _without_docstrings(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        match node.body:
            case [ast.Expr(value=ast.Constant(value=str())), *rest]:
                node.body = rest or [ast.Pass()]
    return tree


def _nodes(tree: ast.Module) -> dict[str, list[ast.stmt]]:
    nodes: dict[str, list[ast.stmt]] = {MODULE: []}
    for statement in tree.body:
        match statement:
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                nodes.setdefault(name, []).append(statement)
            case ast.Import(names=aliases):
                # one definition per name bound, so that an import added beside it leaves
                # it as it was
                for alias in aliases:
                    bound = alias.asname or alias.name.split(".")[0]
                    nodes.setdefault(bound, []).append(ast.Import(names=[alias]))
            case ast.ImportFrom(module=source, names=aliases, level=level):
                for alias in aliases:
                    bound = alias.asname or alias.name
                    nodes.setdefault(bound, []).append(
                        ast.ImportFrom(module=source, names=[alias], level=level)
                    )
            case (
                ast.Assign(targets=[ast.Name(id=name)])
                | ast.AnnAssign(target=ast.Name(id=name))
                | ast.TypeAlias(name=ast.Name(id=name))
            ):
                nodes.setdefault(name, []).append(statement)
            case _:
                nodes[MODULE].append(statement)
    return nodes
