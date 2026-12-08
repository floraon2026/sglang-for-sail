import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDeepseekV41DeepGemmProjections(unittest.TestCase):
    def test_projection_flags_default_off(self):
        for name in ("SGLANG_OPT_V41F_QKV_LORA", "SGLANG_OPT_V41F_WV_O"):
            flag = getattr(deepseek_v4.envs, name)
            with flag.override(True):
                flag.clear()
                self.assertFalse(flag.get())

    def test_prepare_respects_flags_device_and_available_interfaces(self):
        weight = (torch.ones(1), torch.ones(1))
        norm = SimpleNamespace(weight=torch.ones(1, dtype=torch.bfloat16))
        qkv_api = {"v41f_qkv_lora": mock.Mock()}
        wv_o_api = {"v41f_wv_o_proj": mock.Mock()}
        both_apis = qkv_api | wv_o_api

        for sm, qkv, wv_o, apis, expected in (
            (89, False, False, both_apis, (False, False)),
            (89, True, False, both_apis, (True, False)),
            (89, False, True, both_apis, (False, True)),
            (89, True, True, both_apis, (True, True)),
            (90, True, True, both_apis, (False, False)),
            (89, True, True, None, (False, False)),
            (89, True, True, qkv_api, (True, False)),
            (89, True, True, wv_o_api, (False, True)),
            (89, True, True, dict.fromkeys(both_apis), (False, False)),
        ):
            with self.subTest(sm=sm, qkv=qkv, wv_o=wv_o, apis=apis):
                deep_gemm = SimpleNamespace()
                if apis is not None:
                    deep_gemm.experimental = SimpleNamespace(**apis)
                layer = MQALayer.__new__(MQALayer)
                layer.__dict__.update(
                    _v41f_qkv_weights=None,
                    _v41f_o_weight=None,
                    _v41f_channel_weight=mock.Mock(return_value=weight),
                    indexer=None,
                    compressor=None,
                    q_lora_rank=1280,
                    n_local_heads=64,
                    head_dim=512,
                    q_norm=norm,
                    kv_norm=norm,
                    fuse_wqa_wkv=True,
                    wqkv_a=object(),
                    wq_b=object(),
                    wo_b=SimpleNamespace(use_decode_attn_tp=False),
                    mega_wo_a=(SimpleNamespace(shape=(8, 1024, 4096)),),
                )
                with (
                    mock.patch.dict(sys.modules, deep_gemm=deep_gemm),
                    mock.patch.object(deepseek_v4, "get_device_sm", return_value=sm),
                    mock.patch.object(
                        deepseek_v4,
                        "get_exec",
                        return_value=SimpleNamespace(
                            deterministic=SimpleNamespace(
                                enable_deterministic_inference=False
                            )
                        ),
                    ),
                    mock.patch.object(
                        deepseek_v4,
                        "get_lora",
                        return_value=SimpleNamespace(enable_lora=False),
                    ),
                    mock.patch(
                        "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    deepseek_v4.envs.SGLANG_OPT_V41F_QKV_LORA.override(qkv),
                    deepseek_v4.envs.SGLANG_OPT_V41F_WV_O.override(wv_o),
                ):
                    layer._prepare_v41f_projections()
                self.assertEqual(
                    (
                        layer._v41f_qkv_weights is not None,
                        layer._v41f_o_weight is not None,
                    ),
                    expected,
                )

    def test_cooperative_row_boundaries(self):
        for rows in (128, 129, 320, 321, 384, 385, 511, 512):
            with self.subTest(rows=rows):
                self.assertEqual(
                    deepseek_v4._v41f_qkv_uses_cooperative_rows(rows),
                    rows in (129, 320, 385, 511),
                )

    def test_cp_peer_rows_trigger_fallback_before_cache_access(self):
        layer = MQALayer.__new__(MQALayer)
        layer._log_v41f_projection = mock.Mock()
        x = torch.zeros((2, 5120), dtype=torch.bfloat16)
        for actual, logical in (([2, 129], [2, 128]), ([2, 512], [2, 511])):
            with self.subTest(actual=actual, logical=logical):
                batch = SimpleNamespace(
                    attn_cp_metadata=SimpleNamespace(
                        per_rank_actual_token=actual,
                        per_rank_logical_token=logical,
                        total_seq_lens=sum(logical),
                    )
                )
                with mock.patch.object(deepseek_v4, "get_token_to_kv_pool") as pool:
                    self.assertIsNone(
                        layer._try_v41f_qkv_lora(
                            x, torch.arange(2), batch, mock.Mock(), use_cp=True
                        )
                    )
                pool.assert_not_called()

    def test_cp_keeps_local_query_and_scatters_global_kv(self):
        layer = MQALayer.__new__(MQALayer)
        layer.__dict__.update(
            layer_id=1,
            n_local_heads=1,
            head_dim=2,
            mega_cos_sin_cache=object(),
            _v41f_qkv_weights=(None,) * 6,
            _log_v41f_projection=mock.Mock(),
            eps=1e-6,
        )
        record_bytes = KVLayout.V41_NEW.bytes_per_token
        raw_cache = torch.full((2, 3 * record_bytes), 99, dtype=torch.uint8)
        pool = SimpleNamespace(
            kv_layout=KVLayout.V41_NEW,
            request_window=None,
            swa_page_size=3,
            wait_layer_transfer=mock.Mock(),
            get_swa_raw_buffer=mock.Mock(return_value=raw_cache),
        )
        batch = SimpleNamespace(
            attn_cp_metadata=SimpleNamespace(
                per_rank_actual_token=[2, 2, 1],
                per_rank_logical_token=[2, 2, 1],
                total_seq_lens=5,
            )
        )
        # Non-monotonic slots cross the page boundary. Zero and six must be skipped.
        backend = SimpleNamespace(
            get_swa_out_cache_loc=mock.Mock(return_value=torch.tensor([4, 0, 1, 6, 3]))
        )
        positions = torch.tensor([0, 2])
        local_q = torch.tensor([[11, 12], [21, 22]], dtype=torch.bfloat16)
        stream = object()

        def fused_qkv(*args):
            kernel_positions, _, local_slots, query_out, local_cache, _ = args[5:]
            torch.testing.assert_close(kernel_positions, positions.int())
            torch.testing.assert_close(local_slots, torch.arange(2, dtype=torch.int32))
            query_out.copy_(local_q)
            local_cache[0, 0].fill_(10)
            local_cache[0, 1].fill_(30)

        def materialize(local_kv, gather_batch, gather_stream):
            self.assertIs(gather_batch, batch)
            self.assertIs(gather_stream, stream)
            self.assertTrue(torch.all(local_kv[0] == 10))
            self.assertTrue(torch.all(local_kv[1] == 30))
            return torch.stack(
                (
                    local_kv[0],
                    torch.full_like(local_kv[0], 20),
                    local_kv[1],
                    torch.full_like(local_kv[0], 40),
                    torch.full_like(local_kv[0], 50),
                )
            )

        experimental = SimpleNamespace(v41f_qkv_lora=fused_qkv)
        with (
            mock.patch.dict(
                sys.modules, deep_gemm=SimpleNamespace(experimental=experimental)
            ),
            mock.patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
            mock.patch.object(deepseek_v4, "sglang_per_token_quant_fp8"),
            mock.patch.object(
                deepseek_v4,
                "cp_materialize_global_token_order",
                side_effect=materialize,
            ) as gather,
            mock.patch.object(torch.cuda, "current_stream", return_value=stream),
        ):
            query = layer._try_v41f_qkv_lora(
                torch.zeros((2, 5120), dtype=torch.bfloat16),
                positions,
                batch,
                backend,
                use_cp=True,
            )

        gather.assert_called_once()
        pool.wait_layer_transfer.assert_called_once_with(1)
        torch.testing.assert_close(query, local_q.view(2, 1, 2))
        expected = torch.tensor([99, 30, 99, 50, 10, 99], dtype=torch.uint8)
        torch.testing.assert_close(
            raw_cache.view(6, record_bytes), expected[:, None].expand(6, record_bytes)
        )


if __name__ == "__main__":
    unittest.main()
