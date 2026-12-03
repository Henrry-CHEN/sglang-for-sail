"""Compare the paged SWA startup bound with normal empty-pool admission."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import utils as cp_utils
from sglang.srt.mem_cache import prefill_budget
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPagedSwaWarmupLimit(CustomTestCase):
    def setUp(self):
        # No real pool or device: the test compares both pricing paths with
        # fixed capacities, with every configured page initially available.
        self.allocator = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
        self.allocator.page_size = 4
        self.allocator._size_swa = 16
        self.allocator._size_full = 256
        self.allocator.full_available_size = lambda: self.allocator._size_full
        self.allocator.swa_available_size = lambda: self.allocator._size_swa
        self.cache = SimpleNamespace(
            sliding_window_size=16,
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda _: 0,
        )
        for module in (cp_base, prefill_budget):
            patcher = patch.object(module, "is_cp_sharded_padded", return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def ceiling(
        self, rows, *, chunk=None, align=None, cached=False, prefill_lag=0, decode_lag=0
    ):
        return self.allocator.max_new_tokens_for_memory(
            rows,
            1,
            token_capacity=256,
            sliding_window_size=self.cache.sliding_window_size,
            chunk_size=chunk,
            prefill_retire_lag=prefill_lag,
            decode_retire_lag=decode_lag,
            eviction_interval=1,
            chunk_align=align,
            allow_cached_prefill=cached,
        )

    def admit(self, rows, *, prefix=0, chunk=None, align=None):
        budget = self.allocator.create_prefill_budget(self.cache)
        return budget.check_prefill(
            extend_input_len=rows - prefix,
            total_tokens=rows - prefix + 1 + budget.page_size,
            max_new_tokens=1,
            input_tokens=rows,
            chunk_limit=chunk,
            chunk_align=align,
        )[0]

    def test_cold_limit_still_requires_first_chunk_admission(self):
        for chunk, align in ((None, None), (8, None), (16, 12), (16, 16)):
            for rows in (4, 7, 8, 9, 12, 16, 24, 48):
                with self.subTest(chunk=chunk, align=align, rows=rows):
                    allowed = self.ceiling(rows, chunk=chunk, align=align) == 1
                    admitted = self.admit(rows, chunk=chunk, align=align)
                    if chunk is None:
                        self.assertEqual(allowed, admitted)
                    else:
                        self.assertFalse(allowed and not admitted)
        self.assertEqual(self.ceiling(8), 1)
        self.assertIsNone(self.ceiling(9))

    def test_cached_prefix_can_admit_same_prompt_that_cold_start_cannot(self):
        self.assertFalse(self.admit(16))
        self.assertIsNone(self.ceiling(16))
        self.allocator.swa_available_size = lambda: 12  # One page held by the hit.
        self.assertTrue(self.admit(16, prefix=12))
        self.assertEqual(self.ceiling(16, cached=True), 1)
        self.assertIsNone(self.ceiling(256, cached=True))  # FULL limit still applies.

    def test_first_chunk_may_fit_without_whole_cold_prompt_fitting(self):
        options = dict(chunk=8, prefill_lag=8, decode_lag=1)
        self.allocator._size_swa = 64
        self.assertEqual(self.ceiling(48, **options), 1)
        self.allocator._size_swa = 24
        self.assertTrue(self.admit(48, chunk=8))
        self.assertEqual(self.ceiling(16, **options), 1)
        self.assertEqual(self.ceiling(20, **options), 1)  # final chunk shrinks to four
        self.assertIsNone(self.ceiling(21, **options))
        # Prefix matching has not happened yet: keep online admission open.
        self.assertEqual(self.ceiling(48, cached=True, **options), 1)
        # With no prefix the continuation budget stops at 8 + 8 + 4.
        self.assertIsNone(self.ceiling(48, **options))

    def test_continuation_can_shrink_without_forgetting_previous_full_chunk(self):
        options = dict(chunk=8, prefill_lag=8, decode_lag=1)
        self.allocator._size_swa = 40
        # One 4-row step can be chosen while the previous 8 rows are still live.
        self.assertEqual(self.ceiling(96, **options), 1)
        # A mandatory 8-row truncation grid cannot take that smaller step.
        self.assertIsNone(self.ceiling(96, align=8, **options))
        self.allocator._size_swa = 36
        self.assertIsNone(self.ceiling(96, **options))

    def test_first_releasing_boundary_need_not_be_a_full_extra_chunk(self):
        self.cache.sliding_window_size = 8
        options = dict(chunk=16, prefill_lag=16, decode_lag=1)
        self.allocator._size_swa = 40
        self.assertEqual(self.ceiling(96, **options), 1)
        self.allocator._size_swa = 36
        self.assertIsNone(self.ceiling(96, **options))

    def test_cp_uses_global_group_not_one_local_page(self):
        strategy = SimpleNamespace(cp_size=4)
        with (
            patch.object(cp_base, "is_cp_sharded_padded", return_value=True),
            patch.object(prefill_budget, "is_cp_sharded_padded", return_value=True),
            patch.object(prefill_budget, "get_cp_strategy", return_value=strategy),
            patch.object(cp_utils, "get_cp_strategy", return_value=strategy),
            patch.object(
                cp_utils, "get_schedule", return_value=SimpleNamespace(page_size=4)
            ),
        ):
            self.allocator._size_swa = 12  # 48 global tokens, page group of 16.
            self.assertTrue(self.admit(16))
            self.assertEqual(self.ceiling(16), 1)
            self.assertFalse(self.admit(17))
            self.assertIsNone(self.ceiling(17))


if __name__ == "__main__":
    unittest.main()
