# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Stage, crawl and load image inputs for the FLAME image-QC analyses.

Shared by the out-of-distribution, duplicate-detection and body-part-regression analyses.

DICOM is the default input. NIfTI/NRRD are opt-in (``file_endings``), for projects
that agreed on an exception.

Two layers:
- Crawling (``crawl_payload``) needs only pydicom. It stages the S3 payload safely,
  finds DICOM by content, keeps only CT/MR/PET image objects, drops localizers, groups
  by (StudyInstanceUID, SeriesInstanceUID) and assigns opaque case IDs.
- Loading (``load_case``) reads one case. DICOM goes through pyMITK (``mitk_python``),
  which splits a series into proper 3D blocks (localizers, gaps, mixed geometry),
  handles 3D+t and corrects gantry tilt. Each resulting volume is returned as a
  SimpleITK image with its own source files. NIfTI/NRRD go through SimpleITK.

Privacy contract:
- Results that leave the node may only contain case/volume IDs, ``summary()``
  counts, ``Volume.info`` and the messages of :class:`InputError` / problem texts.
  None of these contain file names, paths, UIDs or patient attributes.
- ``local_mapping()`` and ``Volume.files`` link IDs to their sources. Keep them on the
  node (``save_local_mapping``); never log them or put them into a result.
- The crawler never reads patient-level DICOM tags. pyMITK reads all tags into image
  properties; those properties are never passed on.
"""

from __future__ import annotations

__version__ = "1.0.0"

import contextlib
import logging
import multiprocessing
import os
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, Sequence, Union

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.misc import is_dicom

LOGGER = logging.getLogger(__name__)

DEFAULT_FILE_ENDINGS = (".dcm",)  # DICOM only; add ".nii.gz", ".nii", ".nrrd" to opt in
SUPPORTED_VOLUME_SUFFIXES = (".nii.gz", ".nii", ".nrrd")

# Files that are never images; skipped without opening them.
SKIPPED_SUFFIXES = (".json", ".txt", ".csv", ".tsv", ".md", ".bval", ".bvec", ".xml", ".log", ".pdf")
SKIPPED_NAMES = ("DICOMDIR", ".DS_Store", "Thumbs.db")

# Image storage SOP classes that hold CT/MR/PET volumes (PS3.4 B.5).
IMAGE_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.2": "CT Image",
    "1.2.840.10008.5.1.4.1.1.2.1": "Enhanced CT Image",
    "1.2.840.10008.5.1.4.1.1.2.2": "Legacy Converted Enhanced CT Image",
    "1.2.840.10008.5.1.4.1.1.4": "MR Image",
    "1.2.840.10008.5.1.4.1.1.4.1": "Enhanced MR Image",
    "1.2.840.10008.5.1.4.1.1.4.4": "Legacy Converted Enhanced MR Image",
    "1.2.840.10008.5.1.4.1.1.128": "PET Image",
    "1.2.840.10008.5.1.4.1.1.130": "Enhanced PET Image",
    "1.2.840.10008.5.1.4.1.1.128.1": "Legacy Converted Enhanced PET Image",
}
IMAGE_MODALITIES = {"CT", "MR", "PT"}  # fallback when SOPClassUID is missing

# Transfer syntaxes the readers can decode (uncompressed, deflate, JPEG family,
# JPEG-LS, JPEG 2000, RLE). Notably not HTJ2K (1.2.840.10008.1.2.4.201-203).
SUPPORTED_TRANSFER_SYNTAXES = {
    "1.2.840.10008.1.2",
    "1.2.840.10008.1.2.1",
    "1.2.840.10008.1.2.1.99",
    "1.2.840.10008.1.2.2",
    "1.2.840.10008.1.2.4.50",
    "1.2.840.10008.1.2.4.51",
    "1.2.840.10008.1.2.4.57",
    "1.2.840.10008.1.2.4.70",
    "1.2.840.10008.1.2.4.80",
    "1.2.840.10008.1.2.4.81",
    "1.2.840.10008.1.2.4.90",
    "1.2.840.10008.1.2.4.91",
    "1.2.840.10008.1.2.5",
}

# Header attributes the crawler reads. No patient-level attributes.
DICOM_TAGS = [
    "SOPClassUID",
    "SOPInstanceUID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Modality",
    "ImageType",
    "NumberOfFrames",
    # Geometry / acquisition parameters used to split a series into single volumes.
    "ImagePositionPatient",
    "EchoNumbers",
    "TemporalPositionIdentifier",
    "DiffusionBValue",
    "AcquisitionNumber",
]


class InputError(Exception):
    """An input problem whose message is safe to report outside the node."""


# --------------------------------------------------------------------------- data classes


@dataclass
class InputCase:
    """One input: a DICOM series, a volume file, or a group of unusable files."""

    case_id: str
    kind: str  # "dicom", "volume" or "invalid"
    path: str = ""  # staged series directory or volume file (node-local)
    source: str = ""  # location relative to the staging root (node-local)
    series_uid: str | None = None
    study_uid: str | None = None
    modality: str | None = None  # DICOM Modality (CT, MR, PT); None for volume files
    subseries: str | None = None  # echo / temporal position / b-value / acquisition split (node-local)
    files: list[str] = field(default_factory=list)  # original source files (node-local)
    staged: dict[str, str] = field(default_factory=dict)  # staged link → original file
    reason: str | None = None  # path-free reason for invalid cases


@dataclass
class CrawlResult:
    cases: list[InputCase]
    invalid: list[InputCase]
    skipped: Counter
    staging_root: Path | None = None
    series_root: Path | None = None

    @property
    def n_ignored(self) -> int:
        return sum(self.skipped.values())

    def invalid_reasons(self) -> dict[str, str]:
        """Path-free reasons per invalid case, safe for results."""
        return {case.case_id: case.reason or "invalid input" for case in self.invalid}

    def summary(self) -> dict[str, Any]:
        """Counts only, safe for results and logs."""
        return {
            "n_cases": len(self.cases),
            "n_dicom_series": sum(case.kind == "dicom" for case in self.cases),
            "n_volume_files": sum(case.kind == "volume" for case in self.cases),
            "n_invalid": len(self.invalid),
            "skipped_files": dict(sorted(self.skipped.items())),
        }

    def local_mapping(self) -> dict[str, dict[str, Any]]:
        """Case ID → source. Node-local only: contains paths and DICOM UIDs."""
        mapping = {}
        for case in [*self.cases, *self.invalid]:
            mapping[case.case_id] = {
                "kind": case.kind,
                "source": case.source,
                "study_uid": case.study_uid,
                "series_uid": case.series_uid,
                "modality": case.modality,
                "subseries": case.subseries,
                "n_files": len(case.files) if case.files else (1 if case.kind == "volume" else 0),
                "reason": case.reason,
            }
        return mapping

    def cleanup(self) -> None:
        """Remove the temporary directories created for this run and stop the DICOM loader process."""
        _stop_loader()
        for directory in (self.series_root, self.staging_root):
            if directory is not None and directory.exists():
                shutil.rmtree(directory, ignore_errors=True)


@dataclass
class Volume:
    """One 3D image produced from a case."""

    volume_id: str  # case ID, or case ID + "-<n>" if a case yields several volumes
    case_id: str
    image: sitk.Image
    files: list[str] = field(default_factory=list)  # source files (node-local)
    info: dict[str, Any] = field(default_factory=dict)  # numbers/flags only, safe for results

    def array(self, dtype: Any = np.float32) -> np.ndarray:
        """Voxel array in SimpleITK order (z, y, x)."""
        return sitk.GetArrayFromImage(self.image).astype(dtype)


@dataclass
class LoadResult:
    case_id: str
    volumes: list[Volume]
    problems: dict[str, str]  # case/volume ID → path-free reason, safe for results
    unused_files: list[str] = field(default_factory=list)  # node-local

    def summary(self) -> dict[str, Any]:
        """Counts only, safe for results."""
        return {
            "n_volumes": len(self.volumes),
            "n_problems": len(self.problems),
            "n_unused_files": len(self.unused_files),
        }

    def local_mapping(self) -> dict[str, dict[str, Any]]:
        """Volume ID → source files. Node-local only."""
        return {volume.volume_id: {"case_id": self.case_id, "files": volume.files} for volume in self.volumes}


# --------------------------------------------------------------------------- staging


def _inside(root: Path, name: str) -> Path:
    """Resolve ``name`` below ``root``; refuse anything that would leave it."""
    root = root.resolve()
    candidate = (root / name).resolve()
    if candidate != root and root not in candidate.parents:
        raise InputError("An archive member or data key points outside the staging directory.")
    return candidate


def _extract_tar(content: bytes, target: Path, max_total_bytes: int | None) -> None:
    with tarfile.open(fileobj=BytesIO(content), mode="r:*") as tar:
        members = tar.getmembers()
        total = 0
        for member in members:
            _inside(target, member.name)
            if not (member.isfile() or member.isdir()):
                raise InputError("Archives with links or special files are not supported.")
            total += member.size
        if max_total_bytes is not None and total > max_total_bytes:
            raise InputError("The unpacked archive exceeds the configured size limit.")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(target, filter="data")
        else:  # Python without the extraction-filter backport; members were checked above.
            tar.extractall(target)


def _is_tar(content: bytes) -> bool:
    try:
        with tarfile.open(fileobj=BytesIO(content), mode="r:*") as tar:
            return tar.next() is not None
    except (tarfile.TarError, EOFError, OSError):
        return False


Payload = Union[Mapping[str, bytes], Sequence[Mapping[str, bytes]]]


def _data_stores(payload: Payload) -> list[Mapping[str, bytes]]:
    """One mapping per data store: StarModel's ``data`` is a list with one entry per store."""
    if isinstance(payload, Mapping):
        return [payload]
    if isinstance(payload, (str, bytes, bytearray)) or not isinstance(payload, Sequence):
        raise InputError("Payload must be a mapping or a list of mappings (one per data store).")
    return [store for store in payload if isinstance(store, Mapping)]


def stage_payload(
    payload: Payload,
    keys: Iterable[str] | None = None,
    workdir: str | os.PathLike | None = None,
    max_total_bytes: int | None = None,
) -> Path:
    """Write S3 payload objects to a fresh temporary directory.

    Each key gets its own subdirectory (``input-00``, ``input-01`` … in key order; with
    several data stores ``input-00-01``, ``input-00-02`` … per store), so equal paths in
    two archives cannot overwrite each other. Tar archives (also compressed) are unpacked
    after checking every member; other objects are written as files under their key path.

    :param payload: S3 data, key → bytes, of one data store or a list with one mapping per
        data store (StarModel's ``data``). A key may be missing in some of the stores.
    :param keys: Keys to stage, in this order. Default: all keys, sorted.
    :param workdir: Parent directory for the staging directory. Default: system temp.
    :param max_total_bytes: Optional limit for the unpacked size of each archive.
    :return: The staging root.
    """
    stores = _data_stores(payload)
    selected = list(keys) if keys is not None else sorted({key for store in stores for key in store})
    missing = [key for key in selected if not any(key in store for store in stores)]
    if missing:
        raise InputError(f"{len(missing)} requested data key(s) are missing from the payload.")

    root = Path(tempfile.mkdtemp(prefix="flame_input_", dir=workdir))
    try:
        for index, key in enumerate(selected):
            for number, store in enumerate(stores, start=1):
                if key not in store:
                    continue
                content = store[key]
                if isinstance(content, str):
                    content = content.encode()
                if not isinstance(content, (bytes, bytearray)):
                    raise InputError("Payload objects must be bytes.")
                target = root / (f"input-{index:02d}" if len(stores) == 1 else f"input-{index:02d}-{number:02d}")
                target.mkdir()
                if _is_tar(bytes(content)):
                    _extract_tar(bytes(content), target, max_total_bytes)
                else:
                    output = _inside(target, str(PurePosixPath(key)).lstrip("/"))
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(content)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


# --------------------------------------------------------------------------- crawling


class InputCrawler:
    """Find DICOM image series (and opt-in volume files) below a staging root."""

    def __init__(
        self,
        volume_suffixes: Iterable[str] = (),
        dicom: bool = True,
        allow_multiframe: bool = False,
    ):
        """
        :param volume_suffixes: Opt-in non-DICOM formats, subset of ``SUPPORTED_VOLUME_SUFFIXES``.
        :param dicom: Whether to look for DICOM at all.
        :param allow_multiframe: Accept multi-frame / Enhanced objects (not validated yet).
        """
        suffixes = tuple(suffix.lower() for suffix in volume_suffixes)
        unsupported = [s for s in suffixes if s not in SUPPORTED_VOLUME_SUFFIXES]
        if unsupported:
            raise ValueError(f"Unsupported file endings: {unsupported}")
        self.volume_suffixes = suffixes
        self.dicom = dicom
        self.allow_multiframe = allow_multiframe

    @classmethod
    def from_file_endings(cls, file_endings: Iterable[str] | None, **kwargs: Any) -> "InputCrawler":
        """Build from the tools' ``--file_endings`` argument (``.dcm`` switches DICOM on)."""
        endings = [ending.lower() for ending in (file_endings or DEFAULT_FILE_ENDINGS)]
        return cls(volume_suffixes=[e for e in endings if e != ".dcm"], dicom=".dcm" in endings, **kwargs)

    def crawl(self, root: str | os.PathLike, id_prefix: str = "case") -> CrawlResult:
        """Group the inputs below ``root`` into cases with opaque, deterministic IDs."""
        root = Path(root)
        entries: list[tuple[str, InputCase]] = []  # (sort key, case without ID yet)
        series: dict[tuple[str, str, str], InputCase] = {}
        geometry: dict[str, tuple] = {}  # file → (rounded ImagePositionPatient, AcquisitionNumber)
        bad: dict[tuple[str, str], list[str]] = {}  # (parent dir, reason) → files
        seen_instances: set[str] = set()
        skipped: Counter = Counter()

        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))
            for name in sorted(filenames):
                path = Path(directory) / name
                relative = path.relative_to(root).as_posix()
                parent = PurePosixPath(relative).parent.as_posix()
                lower = name.lower()

                if name.startswith("._") or name in SKIPPED_NAMES or lower.endswith(SKIPPED_SUFFIXES):
                    skipped["not an image"] += 1
                    continue
                if not path.is_file():
                    skipped["not a regular file"] += 1
                    continue
                if lower.endswith(SUPPORTED_VOLUME_SUFFIXES):
                    if lower.endswith(self.volume_suffixes):
                        entries.append((relative, InputCase("", "volume", str(path), relative)))
                    else:
                        skipped["non-DICOM format not enabled"] += 1
                    continue
                if not self.dicom:
                    skipped["DICOM not enabled"] += 1
                    continue

                verdict, dataset = self._read_dicom_header(path)
                if verdict in ("not DICOM", "non-image object", "localizer", "unsupported image class"):
                    skipped[verdict] += 1
                    continue
                if verdict != "ok":
                    bad.setdefault((parent, verdict), []).append(str(path))
                    continue

                instance_uid = str(getattr(dataset, "SOPInstanceUID", "")).strip()
                if instance_uid and instance_uid in seen_instances:
                    skipped["duplicate instance"] += 1
                    continue
                seen_instances.add(instance_uid)

                series_uid = str(dataset.SeriesInstanceUID).strip()
                study_uid = str(getattr(dataset, "StudyInstanceUID", "")).strip()
                # Images of different echoes, temporal positions or b-values never belong to
                # one 3D volume, even if they share a SeriesInstanceUID.
                volume_key = "|".join(
                    f"{tag}={_tag_text(dataset, tag)}"
                    for tag in ("EchoNumbers", "TemporalPositionIdentifier", "DiffusionBValue")
                    if _tag_text(dataset, tag)
                )
                key = (study_uid, series_uid, volume_key)
                case = series.get(key)
                if case is None:
                    modality = str(getattr(dataset, "Modality", "")).strip().upper() or None
                    case = InputCase("", "dicom", "", parent or ".", series_uid, study_uid or None, modality,
                                     subseries=volume_key or None)
                    series[key] = case
                    entries.append((f"{relative}\x00{volume_key}", case))
                case.files.append(str(path))
                case.source = min(case.source, parent or ".")
                geometry[str(path)] = (_position(dataset), _tag_text(dataset, "AcquisitionNumber"))

        entries = [split for sort_key, case in entries for split in _split_repeated_positions(sort_key, case, geometry)]
        for (parent, reason), files in bad.items():
            entries.append((parent + "/", InputCase("", "invalid", source=parent or ".", files=files, reason=reason)))

        entries.sort(key=lambda item: item[0])
        width = max(4, len(str(len(entries))))
        cases, invalid = [], []
        series_root = None
        for number, (_, case) in enumerate(entries, start=1):
            case.case_id = f"{id_prefix}-{number:0{width}d}"
            if case.kind == "invalid":
                invalid.append(case)
                continue
            if case.kind == "dicom":
                if series_root is None:
                    series_root = Path(tempfile.mkdtemp(prefix="flame_series_", dir=root.parent))
                _stage_series(case, series_root)
            cases.append(case)

        result = CrawlResult(cases, invalid, skipped, staging_root=None, series_root=series_root)
        LOGGER.info("Input crawl: %s", result.summary())
        return result

    def _read_dicom_header(self, path: Path) -> tuple[str, Any]:
        """Return ("ok", dataset), a skip verdict, or a path-free invalid reason."""
        looks_like_dicom = path.name.lower().endswith(".dcm")
        try:
            looks_like_dicom = looks_like_dicom or is_dicom(str(path))
        except OSError:
            pass
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=True, specific_tags=DICOM_TAGS)
        except Exception:
            return ("unreadable DICOM file", None) if looks_like_dicom else ("not DICOM", None)
        if not str(getattr(dataset, "SeriesInstanceUID", "")).strip():
            return ("DICOM file without SeriesInstanceUID", None) if looks_like_dicom else ("not DICOM", None)

        sop_class = str(getattr(dataset, "SOPClassUID", "")).strip()
        modality = str(getattr(dataset, "Modality", "")).strip().upper()
        if sop_class:
            if sop_class not in IMAGE_SOP_CLASSES:
                # Secondary captures, dose screens, PDFs, SR, SEG, RT, raw data, other modalities.
                return ("non-image object" if modality not in IMAGE_MODALITIES else "unsupported image class"), None
        elif modality not in IMAGE_MODALITIES:
            return "non-image object", None

        image_type = [str(value).upper() for value in (getattr(dataset, "ImageType", None) or [])]
        if "LOCALIZER" in image_type:
            return "localizer", None

        meta = getattr(dataset, "file_meta", None)
        transfer_syntax = str(getattr(meta, "TransferSyntaxUID", "") or "").strip()
        if transfer_syntax and transfer_syntax not in SUPPORTED_TRANSFER_SYNTAXES:
            name = getattr(pydicom.uid.UID(transfer_syntax), "name", "") or "unknown"
            return f"unsupported transfer syntax ({name})", None

        try:
            frames = int(getattr(dataset, "NumberOfFrames", 1) or 1)
        except (TypeError, ValueError):
            frames = 1
        enhanced = IMAGE_SOP_CLASSES.get(sop_class, "").startswith(("Enhanced", "Legacy"))
        if (frames > 1 or enhanced) and not self.allow_multiframe:
            return "multi-frame DICOM is not supported yet", None
        return "ok", dataset



REPEATED_POSITIONS = "Several images of the series share one slice position (ambiguous volume)."


def _tag_text(dataset: Any, keyword: str) -> str:
    value = getattr(dataset, keyword, None)
    if value is None or value == "":
        return ""
    return str(value).strip()


def _position(dataset: Any) -> tuple | None:
    try:
        return tuple(round(float(v), 3) for v in dataset.ImagePositionPatient)
    except (AttributeError, TypeError, ValueError):
        return None


def _has_repeats(files: list[str], geometry: dict[str, tuple]) -> bool:
    positions = [geometry[f][0] for f in files if geometry.get(f, (None,))[0] is not None]
    return len(positions) != len(set(positions))


def _split_repeated_positions(sort_key: str, case: InputCase, geometry: dict[str, tuple]):
    """Make sure every DICOM case is one stack: split by AcquisitionNumber if slice
    positions repeat, or mark the case invalid if they still repeat.

    AcquisitionNumber is only used when needed: some CT scanners change it per rotation.
    """
    if case.kind != "dicom" or not _has_repeats(case.files, geometry):
        yield sort_key, case
        return
    groups: dict[str, list[str]] = {}
    for path in case.files:
        groups.setdefault(geometry.get(path, (None, ""))[1], []).append(path)
    if len(groups) > 1 and not any(_has_repeats(files, geometry) for files in groups.values()):
        for acquisition in sorted(groups, key=lambda a: (len(a), a)):
            sub = InputCase("", "dicom", "", case.source, case.series_uid, case.study_uid, case.modality,
                            subseries="|".join(filter(None, [case.subseries, f"AcquisitionNumber={acquisition}"])),
                            files=groups[acquisition])
            yield f"{sort_key}\x00{len(acquisition):04d}{acquisition}", sub
        return
    yield sort_key, InputCase("", "invalid", source=case.source, files=case.files, reason=REPEATED_POSITIONS)


def _stage_series(case: InputCase, series_root: Path) -> None:
    """Link the files of one series into their own directory."""
    target = series_root / case.case_id
    target.mkdir()
    for index, file_path in enumerate(sorted(case.files)):
        link = target / f"{index:05d}.dcm"
        try:
            os.symlink(file_path, link)
        except OSError:
            shutil.copy2(file_path, link)
        case.staged[str(link)] = file_path
    case.path = str(target)


def crawl_payload(
    payload: Payload,
    keys: Iterable[str] | None = None,
    file_endings: Iterable[str] | None = None,
    id_prefix: str = "case",
    workdir: str | os.PathLike | None = None,
    max_total_bytes: int | None = None,
    allow_multiframe: bool = False,
) -> CrawlResult:
    """Stage a payload and crawl it in one step (the usual entry point).

    :param file_endings: ``--file_endings`` of the tool; default DICOM only.
    """
    crawler = InputCrawler.from_file_endings(file_endings, allow_multiframe=allow_multiframe)
    root = stage_payload(payload, keys, workdir=workdir, max_total_bytes=max_total_bytes)
    try:
        result = crawler.crawl(root, id_prefix=id_prefix)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    result.staging_root = root
    return result


# --------------------------------------------------------------------------- loading


@contextlib.contextmanager
def _quiet_native_output() -> Iterator[None]:
    """Silence native stdout/stderr (MITK prints timings and the host name)."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for descriptor in (*saved, devnull):
            os.close(descriptor)


def _import_mitk() -> Any:
    try:
        import mitk  # noqa: WPS433 (optional dependency, only needed for DICOM)
    except ImportError as error:
        raise InputError("DICOM loading requires the mitk_python package in the image.") from error
    return mitk


_loader: ProcessPoolExecutor | None = None


def _stop_loader() -> None:
    global _loader
    if _loader is not None:
        _loader.shutdown()
        _loader = None


def _mitk_volumes(case: InputCase, quiet: bool) -> list[tuple[np.ndarray, list[str], dict[str, Any], tuple]]:
    """Run the pyMITK load in a child process: it holds the GIL, which would block the FLAME API thread.

    The child is kept for all series until ``CrawlResult.cleanup``, because starting one imports the analysis again.
    """
    global _loader
    if _loader is None:
        _loader = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    try:
        return _loader.submit(_mitk_volumes_in_process, case, quiet).result()
    except BrokenProcessPool as error:
        _stop_loader()
        raise InputError("DICOM series could not be read.") from error


def _mitk_volumes_in_process(case: InputCase, quiet: bool) -> list[tuple[np.ndarray, list[str], dict[str, Any], tuple]]:
    """Load one staged series with pyMITK → list of (3D array, files, info, geometry)."""
    mitk = _import_mitk()
    try:
        if quiet:
            with _quiet_native_output():
                images = mitk.IOUtil.load(case.path)
        else:
            images = mitk.IOUtil.load(case.path)
    except Exception as error:
        raise InputError("DICOM series could not be read.") from error

    blocks = []
    for image in images:
        array = image.as_numpy()
        geometry = (tuple(image.spacing), tuple(image.origin), tuple(np.asarray(image.direction).ravel()))
        entries = image.get_property("MITK.IO.reader.DICOM.files")
        files_by_step: dict[int, list[tuple[int, str]]] = {}
        for time_step, slice_index, staged in (entries.to_dict().get("entries", []) if entries else []):
            original = case.staged.get(staged, os.path.realpath(staged))
            files_by_step.setdefault(int(time_step), []).append((int(slice_index), original))
        tilt = bool(image.get_property("MITK.IO.reader.DICOM.GantyTiltCorrected"))
        steps = [array] if array.ndim == 3 else list(array)  # 3D+t → one volume per time step
        for step, volume in enumerate(steps):
            files = [path for _, path in sorted(files_by_step.get(step, []))]
            info = {"gantry_tilt_corrected": tilt, "time_step": step if len(steps) > 1 else None}
            blocks.append((np.ascontiguousarray(volume), files, info, geometry))
    return blocks


def _to_sitk(array: np.ndarray, geometry: tuple) -> sitk.Image:
    spacing, origin, direction = geometry
    image = sitk.GetImageFromArray(array)
    image.SetSpacing([float(value) for value in spacing])
    image.SetOrigin([float(value) for value in origin])
    image.SetDirection([float(value) for value in direction])
    return image


def load_case(
    case: InputCase,
    min_slices: int = 3,
    orient: str | None = None,
    quiet: bool = True,
) -> LoadResult:
    """Read one case into 3D volumes.

    A DICOM series may yield several volumes (split blocks, 3D+t steps); they get
    IDs ``<case_id>-1``, ``<case_id>-2`` … in source-file order. A single volume keeps
    the case ID. Volumes with fewer than ``min_slices`` slices are reported as problems.

    :param orient: Optional DICOM orientation code for ``sitk.DICOMOrient`` (e.g. ``"LPS"``).
    :param quiet: Silence pyMITK's native console output (contains the host name).
    """
    if case.kind == "invalid":
        return LoadResult(case.case_id, [], {case.case_id: case.reason or "invalid input"})

    if case.kind == "volume":
        try:
            image = sitk.ReadImage(case.path)
        except Exception:
            # SimpleITK messages contain file paths; keep them out of the reason.
            return LoadResult(case.case_id, [], {case.case_id: "Image could not be read."})
        if image.GetDimension() == 4:
            size = list(image.GetSize())
            blocks = [
                (sitk.Extract(image, size[:3] + [0], [0, 0, 0, step]), [case.path], {"time_step": step})
                for step in range(size[3])
            ]
        else:
            blocks = [(image, [case.path], {"time_step": None})]
        prepared = [(img, files, {"gantry_tilt_corrected": False, **info}) for img, files, info in blocks]
    else:
        try:
            raw = _mitk_volumes(case, quiet)
        except InputError as error:
            return LoadResult(case.case_id, [], {case.case_id: str(error)})
        order = {path: index for index, path in enumerate(sorted(case.files))}
        raw.sort(key=lambda block: (min((order.get(f, len(order)) for f in block[1]), default=len(order)), block[2]["time_step"] or 0))
        prepared = [(_to_sitk(array, geometry), files, info) for array, files, info, geometry in raw]

    volumes, problems = [], {}
    used: set[str] = set()
    multiple = len(prepared) > 1
    for number, (image, files, info) in enumerate(prepared, start=1):
        volume_id = f"{case.case_id}-{number}" if multiple else case.case_id
        if image.GetDimension() != 3:
            problems[volume_id] = "Image is not three-dimensional."
            continue
        n_slices = image.GetSize()[2]
        if n_slices < min_slices:
            problems[volume_id] = f"Volume has {n_slices} slice(s), fewer than the required {min_slices}."
            continue
        if orient:
            image = sitk.DICOMOrient(image, orient)
        used.update(files)
        volumes.append(
            Volume(
                volume_id,
                case.case_id,
                image,
                files,
                {
                    "size": list(image.GetSize()),
                    "spacing": [round(value, 4) for value in image.GetSpacing()],
                    "split_from_series": multiple,
                    **info,
                },
            )
        )

    unused = [path for path in case.files if path not in used] if case.kind == "dicom" else []
    if not volumes and not problems:
        problems[case.case_id] = "No image could be read."
    return LoadResult(case.case_id, volumes, problems, unused)


def write_nifti(volume: Volume, path: str | os.PathLike) -> Path:
    """Write a volume as NIfTI (for tools that need a file, e.g. BPR, nnU-Net)."""
    path = Path(path)
    sitk.WriteImage(volume.image, str(path))
    return path


def save_local_mapping(flame: Any, mapping: Mapping[str, Any], tag: str = "input-mapping") -> bool:
    """Store an ID → source mapping in node-local storage, never in results or logs."""
    try:
        flame.save_intermediate_data(dict(mapping), location="local", tag=tag)
        return True
    except Exception:
        LOGGER.warning("The case mapping could not be stored in node-local storage.")
        return False
