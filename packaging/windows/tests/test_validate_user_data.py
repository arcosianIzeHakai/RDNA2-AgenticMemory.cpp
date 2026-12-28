# SPDX-License-Identifier: MIT
"""Lane G - device-cap split checks for validate_portable_release.py.

The staged directory carries seeded user-data/settings.json with this
device's RAM limits; the ZIP artifact carries no user-data/ at all.
"""
import importlib.util
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location(
    "validate_portable_release", HERE.parent / "validate_portable_release.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def expect_raises(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError: {label}")


def main():
    good = {"schema": 2, "lastPreset": "", "models": {},
            "limits": {"MaxSystemRamBytes": 14000000000, "MinFreeRamMiB": 2048},
            "GpuIndex": "0", "Port": 8080}
    mod.validate_seeded_device_settings(good)  # exact device values pass

    expect_raises(lambda: mod.validate_seeded_device_settings(
        {"schema": 1, "limits": good["limits"]}), "wrong schema rejected")
    expect_raises(lambda: mod.validate_seeded_device_settings(
        {"schema": 2, "limits": {"MaxSystemRamBytes": 0, "MinFreeRamMiB": 0}}),
        "unlocked (0/0) limits rejected")
    expect_raises(lambda: mod.validate_seeded_device_settings(
        {"schema": 2, "limits": {"MaxSystemRamBytes": 14000000000}}),
        "missing MinFreeRamMiB rejected")
    expect_raises(lambda: mod.validate_seeded_device_settings(
        {"schema": 2}), "missing limits rejected")
    expect_raises(lambda: mod.validate_seeded_device_settings(None), "non-dict rejected")

    assert mod.zip_user_data_entries(["a.txt", "user-data/settings.json"]) == ["user-data/settings.json"]
    assert mod.zip_user_data_entries(["a.txt", "bin/x.dll"]) == []
    assert mod.zip_user_data_entries(["xuser-data/settings.json"]) == []

    # DirectoryArchive seeded view excludes user-data from the archive listing.
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / "user-data").mkdir()
        (root / "user-data" / "settings.json").write_text("{}", encoding="utf-8")
        (root / "file.txt").write_text("x", encoding="utf-8")
        arch = mod.DirectoryArchive(root, ignore_user_data=True)
        assert arch.namelist() == ["file.txt"], arch.namelist()
        arch_all = mod.DirectoryArchive(root, ignore_user_data=False)
        assert "user-data/settings.json" in arch_all.namelist()

    print("PASS validate_user_data")


if __name__ == "__main__":
    main()
