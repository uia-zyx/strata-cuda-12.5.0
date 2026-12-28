"""Validate CUDA architecture resolution without a GPU or a CUDA toolkit."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/docker/cuda_architectures.sh"


@unittest.skipIf(os.name == "nt", "Docker source build uses POSIX sh")
class ArchitectureList(unittest.TestCase):
    def run_archs(self, archs, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            nvcc = Path(tmp) / "nvcc"
            nvcc.write_text("#!/bin/sh\nprintf '%s\\n' sm_60 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90\n", encoding="utf-8")
            nvcc.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                       CUDA_ARCHITECTURES=archs, BUILD_LING32="1", BUILD_SPLIT="1", SPLIT_ARCH="86")
            env.update(kwargs)
            return subprocess.run(["sh", "-ec", '. "$1"; printf "%s\\n" "$CUDA_ARCHITECTURES" "$real;$last-virtual" "$lingarch" "$ling_archs"', "sh", str(SCRIPT)],
                                  env=env, text=True, capture_output=True, check=False)

    def test_empty_push_input_uses_a40_and_ada(self):
        r = self.run_archs("")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[:3], ["86;89", "86-real;89-real;89-virtual", "86-real;89-real;89-virtual"])

    def test_custom_sorting_and_ling_metadata(self):
        r = self.run_archs("89,70;86;86")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ["70;86;89", "70-real;86-real;89-real;89-virtual", "86-real;89-real;89-virtual", " --arch sm_86 --arch sm_89 --arch compute_89"])

    def test_incompatible_targets_are_rejected(self):
        for archs, switches in [("120", {}), ("89", {}), ("70", {"BUILD_SPLIT": "0"}), ("86;bad", {})]:
            with self.subTest(archs=archs):
                self.assertNotEqual(self.run_archs(archs, **switches).returncode, 0)

    def test_single_ada_card(self):
        r = self.run_archs("89", BUILD_SPLIT="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[1], "89-real;89-virtual")
