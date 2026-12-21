# Owner(s): ["module: inductor"]

import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor.runtime import benchmark_file_cache as bundle
from torch._inductor.runtime.autotune_cache import AutotuneCacheArtifact
from torch._inductor.runtime.cache_dir_utils import temporary_cache_dir
from torch.compiler._cache import CacheArtifactManager
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.utils._appending_byte_serializer import (
    AppendingByteSerializer,
    BytesReader,
    BytesWriter,
)


PERF = "ab/c" + "b" * 51 + ".kernel_perf"
WINNER = "ab/" + "a" * 64 + ".best_config"
WINNER_DATA = b'{"configs_hash":"candidates","num_stages":1,"num_warps":4}'
SOURCE = b"source and input contract"


class BenchmarkFileCacheTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()

    def test_source_bound_timing_round_trip(self):
        source = self.root / "producer" / PERF
        bundle.atomic_write(source.with_suffix(".py"), SOURCE)
        artifact = bundle.timing_artifact(source, PERF, b"0.25")
        stream = CacheArtifactManager.serialize_artifacts([artifact])
        destination = self.root / "native"
        path = destination / PERF
        with temporary_cache_dir(str(destination)):
            torch.compiler.load_cache_artifacts(stream)
            bundle.atomic_write(path.with_suffix(".py"), SOURCE)
            self.assertEqual(bundle.load_performance(str(path), 1), (0.25,))
            bundle.atomic_write(path.with_suffix(".py"), b"other")
            self.assertIsNone(bundle.load_performance(str(path), 1))

    def test_native_megacache_skips_invalid_timing_and_loads_later_groups(self):
        destination = self.root / "native"
        valid = "ab/" + "d" * 52 + ".kernel_perf"
        content = bundle.encode({"timing": "1", "module_sha256": bundle.digest(SOURCE)})
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, b"{}"),
                bundle.KernelPerformanceCacheArtifact(valid, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        with temporary_cache_dir(str(destination)):
            info = torch.compiler.load_cache_artifacts(stream)
            self.assertEqual(info.artifacts["kernel_perf"], [valid])
            self.assertFalse((destination / PERF).exists())
            self.assertEqual((destination / valid).read_bytes(), b"1")
            self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)

    def test_native_megacache_skips_unavailable_timing_store(self):
        destination = self.root / "native"
        content = bundle.encode({"timing": "1", "module_sha256": bundle.digest(SOURCE)})
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        with (
            temporary_cache_dir(str(destination)),
            patch.object(bundle, "_install", side_effect=ValueError("symlink root")),
        ):
            info = torch.compiler.load_cache_artifacts(stream)
            self.assertNotIn("kernel_perf", info.artifacts)
            self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)

    def test_native_megacache_preserves_existing_timings_and_continues(self):
        destination = self.root / "native"
        local = destination / PERF
        other = "ab/" + "d" * 52 + ".kernel_perf"
        third = "ab/" + "e" * 52 + ".kernel_perf"
        content = bundle.encode(
            {"timing": "0.01 0.002", "module_sha256": bundle.digest(SOURCE)}
        )
        stream = CacheArtifactManager.serialize_artifacts(
            [
                bundle.KernelPerformanceCacheArtifact(PERF, content),
                bundle.KernelPerformanceCacheArtifact(other, content),
                bundle.KernelPerformanceCacheArtifact(third, content),
                AutotuneCacheArtifact(WINNER, WINNER_DATA),
            ]
        )
        bundle.atomic_write(local, b"1 2")
        with (
            temporary_cache_dir(str(destination)),
            patch.object(bundle, "atomic_write", wraps=bundle.atomic_write) as write,
        ):
            for _ in range(2):
                self.assertIsNotNone(torch.compiler.load_cache_artifacts(stream))
                self.assertEqual(bundle.load_performance(str(local), 2), (1.0, 2.0))
                self.assertEqual((destination / WINNER).read_bytes(), WINNER_DATA)
                (destination / WINNER).unlink()
        self.assertEqual((destination / third).read_bytes(), b"0.01 0.002")
        self.assertEqual(
            sum(call.args[0].name == bundle._MARKER for call in write.call_args_list), 1
        )
        imported = destination / other
        self.assertEqual(imported.read_bytes(), b"0.01 0.002")
        self.assertIsNone(bundle.load_performance(str(imported), 2))
        bundle.atomic_write(imported.with_suffix(".py"), SOURCE)
        self.assertEqual(bundle.load_performance(str(imported), 2), (0.01, 0.002))

    def test_truncated_megacache_fields_fail_at_eof(self):
        writer = BytesWriter()
        writer.write_uint64(1)
        reader = BytesReader(writer.to_bytes())
        with self.assertRaisesRegex(ValueError, "Truncated"):
            reader.read_bytes()
        with self.assertRaisesRegex(ValueError, "Truncated"):
            reader.read_uint64()

    def test_version_mismatch_reports_the_stored_version(self):
        writer = BytesWriter()
        writer.write_uint64(999)
        with self.assertRaisesRegex(AssertionError, "version mismatch.*999"):
            AppendingByteSerializer.to_list(
                writer.to_bytes(), deserialize_fn=BytesReader.read_bytes
            )

    def test_unrecorded_performance_uses_stock_parsing(self):
        path = self.root / PERF
        self.assertIsNone(bundle.load_performance(str(path), 1))
        bundle.atomic_write(path, b" 0.01 \n")
        self.assertEqual(bundle.load_performance(str(path), 1), (0.01,))
        bundle.atomic_write(path, b"0.01 0.002")
        self.assertEqual(bundle.load_performance(str(path), 2), (0.01, 0.002))
        with self.assertRaisesRegex(ValueError, "convert string to float"):
            bundle.load_performance(str(path), 1)
        self.assertIsNone(bundle.load_performance(str(path), 1, bypass=True))
        bundle.record_write(str(path))


if __name__ == "__main__":
    run_tests()
