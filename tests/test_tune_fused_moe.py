from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import tune_fused_moe as tune


def cfg(bm: int, bn: int = 64, bk: int = 128) -> dict[str, int]:
    return dict(zip(tune.CONFIG_KEYS, (bm, bn, bk, 1, 4, 3), strict=True))


class SearchSpaceTests(unittest.TestCase):
    def test_fp8_block_configs_tile_the_scale_blocks_and_fit_shared_memory(self) -> None:
        space = tune.search_space("fp8_w8a8", [128, 128])
        self.assertTrue(space)
        for c in space:
            self.assertTrue(c["BLOCK_SIZE_N"] % 128 == 0 or 128 % c["BLOCK_SIZE_N"] == 0)
            self.assertLessEqual(c["num_stages"] * (c["BLOCK_SIZE_M"] + c["BLOCK_SIZE_N"]) * c["BLOCK_SIZE_K"],
                                 tune.SMEM_BYTES)

    def test_bf16_tiles_take_twice_the_shared_memory(self) -> None:
        fp8, bf16 = tune.search_space("fp8_w8a8", None), tune.search_space("bf16", None)
        self.assertLess(len(bf16), len(fp8))
        self.assertTrue(all(c in fp8 for c in bf16))


class SelectionTests(unittest.TestCase):
    def test_refine_candidates_skip_screened_and_failed_configs(self) -> None:
        rows = [{"M": 8, "config": cfg(16), "us": 5.0}, {"M": 8, "config": cfg(32), "us": -1.0},
                {"M": 8, "config": cfg(64), "us": float("inf")}, {"M": 8, "config": cfg(128), "us": 3.0},
                {"M": 1, "config": cfg(16), "us": 2.0}]
        self.assertEqual(tune.best_per_m(rows, top=6), {1: [cfg(16)], 8: [cfg(128), cfg(16)]})
        self.assertEqual(tune.best_per_m(rows, top=1)[8], [cfg(128)])

    def test_refine_also_times_vllms_default_unless_it_splits_k(self) -> None:
        default = {**cfg(64), "SPLIT_K": 1}
        self.assertEqual(tune.with_default([cfg(16)], default), [cfg(16), cfg(64)])
        self.assertEqual(tune.with_default([cfg(64)], default), [cfg(64)])
        self.assertEqual(tune.with_default([cfg(16)], {**cfg(64), "SPLIT_K": 2}), [cfg(16)])

    def test_the_saved_table_has_vllms_format(self) -> None:
        table = tune.config_table({1024: cfg(32), 8: cfg(16)}, "3.7.1")
        self.assertEqual(list(table), ["triton_version", "8", "1024"])
        self.assertEqual(list(table["8"]), tune.CONFIG_KEYS)


if __name__ == "__main__":
    unittest.main()
