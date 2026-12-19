"""Make generated MuJoCo scene archives self-contained and portable."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path

import mujoco


def _resolve_asset(reference: str, search: Sequence[Path]) -> Path:
    local = Path(reference)
    candidates = [local] if local.is_absolute() else []
    if not local.is_absolute():
        for directory in search:
            candidates += [directory / local, directory / local.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Scene asset missing from archive and filesystem: {reference}")


def load_scene_spec(
    path: Path, archive_copy: Path | None = None, asset_dirs: Sequence[str | Path] = ()
):
    """Normalize embedded paths and bundle local assets omitted by MjSpec.to_zip."""
    path = Path(path)
    search = [path.parent, *(Path(d) for d in asset_dirs)]
    with zipfile.ZipFile(path) as archive:
        xml_names = [n for n in archive.namelist() if n.endswith(".xml")]
        if len(xml_names) != 1:
            raise ValueError("Expected exactly one scene XML")
        root = ET.fromstring(archive.read(xml_names[0]))
        for parent in root.iter("default"):
            for child in list(parent):
                if child.tag == "default" and not child.attrib and not len(child):
                    parent.remove(child)
        assets = {
            n: archive.read(n) for n in archive.namelist() if n not in xml_names and not n.endswith("/")
        }
    for element in root.iter():
        reference = element.get("file")
        if reference is not None and reference not in assets:
            assets[reference] = _resolve_asset(reference, search).read_bytes()
    member_names = {n: f"assets/{i:04d}_{Path(n).name}" for i, n in enumerate(assets)}
    for element in root.iter():
        if "file" in element.attrib:
            element.set("file", member_names[element.attrib["file"]])
    assets = {member_names[n]: value for n, value in assets.items()}
    xml = ET.tostring(root, encoding="unicode")
    if archive_copy is not None:
        with zipfile.ZipFile(archive_copy, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(xml_names[0], xml)
            for name, value in assets.items():
                archive.writestr(name, value)
    return mujoco.MjSpec.from_string(xml, assets=assets)
