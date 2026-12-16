# SPDX-FileCopyrightText: Copyright 2026 German Cancer Research Center (DKFZ) and contributors.
# SPDX-License-Identifier: Apache-2.0
import io
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the analysis modules live in the parent folder
import analysis


def volume(seed, slices=60):
    """A synthetic CT-like volume (HU values), 2.5 mm slices."""
    z, y, x = np.meshgrid(np.arange(slices), np.arange(64), np.arange(64), indexing="ij")
    body = ((x - 32) ** 2 + (y - 32) ** 2 < 26 ** 2) * (40 + 30 * np.sin(z / (4.0 + seed)))
    return np.where(body > 0, body, -1000).astype(np.int16)


def nifti_bytes(tmp_path, array):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.5, 1.5, 2.5))
    sitk.WriteImage(image, str(tmp_path / "volume.nii.gz"))
    return (tmp_path / "volume.nii.gz").read_bytes()


def tar_bytes(tmp_path, volumes, link=False):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, array in volumes.items():
            content = nifti_bytes(tmp_path, array)
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        if link:
            info = tarfile.TarInfo("link.nii.gz")
            info.type, info.linkname = tarfile.SYMTYPE, "a.nii.gz"
            tar.addfile(info)
    return buffer.getvalue()


def mr_series_tar(slices=3):
    """A synthetic MR DICOM series, one file per slice."""
    study_uid, series_uid = generate_uid(), generate_uid()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for index in range(slices):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = MRImageStorage, generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
            ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.Modality = study_uid, series_uid, "MR"
            ds.InstanceNumber, ds.ImagePositionPatient = index + 1, [0, 0, 2.5 * index]
            ds.Rows = ds.Columns = 8
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
            ds.PixelData = np.zeros((8, 8), np.int16).tobytes()
            content = io.BytesIO()
            ds.save_as(content, enforce_file_format=True)
            info = tarfile.TarInfo(f"mr/{index}.dcm")
            info.size = len(content.getvalue())
            tar.addfile(info, io.BytesIO(content.getvalue()))
    return buffer.getvalue()


def analyzer(**overrides):
    self = object.__new__(analysis.MyAnalyzer)  # a stub instead of a FLAME node
    self.flame = types.SimpleNamespace(get_id=lambda: "node-1", save_intermediate_data=lambda *args, **kwargs: None)
    self.image_data, self.file_endings = None, [".nii.gz"]
    vars(self).update(overrides)
    return self


def test_two_volumes_end_to_end(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0), "b.nii.gz": volume(1)})}]
    result = analyzer().analysis_method(data, None)
    assert set(result) == {"case-0001", "case-0002", "summary", "node_id"}
    assert result["node_id"] == "node-1"
    assert result["summary"]["n_cases"] == 2
    for case_id in ("case-0001", "case-0002"):
        assert set(result[case_id]) <= {"json", "basic_error"}  # a body part result, or a fixed message


def test_broken_archive_gives_a_result_with_the_error(tmp_path):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0)}, link=True)}]
    result = analyzer().analysis_method(data, None)
    assert set(result) == {"summary", "node_id"} and "error" in result["summary"]


def test_failing_case_does_not_stop_the_others(tmp_path, monkeypatch):
    data = [{"images.tar": tar_bytes(tmp_path, {"a.nii.gz": volume(0), "b.nii.gz": volume(1)})}]
    load_case = analysis.load_case
    monkeypatch.setattr(analysis, "load_case", lambda case, **kw: 1 / 0 if case.case_id == "case-0001" else load_case(case, **kw))
    result = analyzer().analysis_method(data, None)
    assert result["case-0001"] == {"basic_error": "Image could not be processed (ZeroDivisionError)."}
    assert "case-0002" in result


def test_non_ct_series_is_listed_and_not_loaded(monkeypatch):
    monkeypatch.setattr(analysis, "load_case", lambda case, **kw: pytest.fail("an MR series must not be loaded"))
    result = analyzer(file_endings=[".dcm"]).analysis_method([{"images.tar": mr_series_tar()}], None)
    assert result["case-0001"] == {"basic_error": "Modality MR is not supported, only CT."}
    assert result["summary"]["n_dicom_series"] == 1


def test_unsupported_file_ending_stops_at_start():
    flame = types.SimpleNamespace(get_id=lambda: "node", get_role=lambda: "default", get_participant_ids=lambda: [])
    with pytest.raises(ValueError, match="Unsupported file endings"):
        analysis.MyAnalyzer(flame, None, ["nii.gz"])
