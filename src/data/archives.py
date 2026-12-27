"""Unpack downloaded archives."""

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


class ArchiveError(RuntimeError):
    """Raised when an archive cannot be unpacked, for example if it is incomplete."""


def unpack_file(archive: Path, name: str, target: Path) -> None:
    """Take one file out of a ZIP or 7z archive, whatever folder it is in there.

    7z needs the ``tar`` command of Windows 10 or newer, which can read this format.
    """
    # On the same drive as the target, so that moving the file takes no time
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        if archive.suffix == ".zip":
            _unzip(archive, name, Path(folder))
        else:
            _run_tar(archive, Path(folder))
        found = [path for path in Path(folder).rglob(name) if path.is_file()]
        if len(found) != 1:
            raise ArchiveError(f"{archive} contains {len(found)} files named {name}")
        shutil.move(found[0], target)


def _unzip(archive: Path, name: str, folder: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as file:
            for member in file.infolist():
                if Path(member.filename).name == name:
                    file.extract(member, folder)
    except (zipfile.BadZipFile, OSError) as error:
        raise ArchiveError(f"Cannot unpack {archive}: {error}") from error


def _run_tar(archive: Path, folder: Path) -> None:
    windows_tar = Path(r"C:\Windows\System32\tar.exe")
    command = str(windows_tar) if windows_tar.is_file() else "bsdtar"
    try:
        subprocess.run(
            [command, "-xf", str(archive), "-C", str(folder)],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as error:
        raise ArchiveError(f"{command} is needed to unpack {archive}") from error
    except subprocess.CalledProcessError as error:
        raise ArchiveError(f"Cannot unpack {archive}: {error.stderr}") from error
