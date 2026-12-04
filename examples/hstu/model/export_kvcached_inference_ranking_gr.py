# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
from typing import Optional

import torch
from commons.datasets.hstu_batch import HSTUBatch
from model.inference_ranking_gr import _STRIP_CACHED_TOKENS_OP
from modules.inference_dense_module import InferenceDenseModule
from recsys_kvcache_manager import load_kvcache_manager_ops
from recsys_kvcache_manager.kvcache_config import KVCacheConfig
from recsys_kvcache_manager.kvcache_metadata import KVCacheMetadata
from recsys_kvcache_manager.kvcache_utils import KVLookupResult
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

# Export kvcache flow calls torch.ops.kvcache_manager_ops.* directly in forward,
# so the runtime op library must be present for this module to be usable.
load_kvcache_manager_ops(strict=True)


class ExportKVCachedInferenceRankingGR(torch.nn.Module):
    def __init__(
        self,
        sparse_module: torch.nn.Module,
        dense_module: InferenceDenseModule,
        kvcache_config: KVCacheConfig,
        offload_to_cpu: bool = True,
    ):
        super().__init__()
        self.sparse_module = sparse_module
        self.dense_module = dense_module
        self.kvcache_config = kvcache_config
        self.offload_to_cpu = offload_to_cpu

    def bfloat16(self):
        self.dense_module.bfloat16()
        return self

    def half(self):
        self.dense_module.half()
        return self

    def get_num_class(self):
        return self.dense_module.get_num_class()

    def get_num_tasks(self):
        return self.dense_module.get_num_tasks()

    def get_metric_types(self):
        return self.dense_module.get_metric_types()

    def load_checkpoint(self, checkpoint_dir):
        if checkpoint_dir is None:
            return

        model_state_dict_path = os.path.join(
            checkpoint_dir, "torch_module", "model.0.pth"
        )
        model_state_dict = torch.load(model_state_dict_path)["model_state_dict"]

        self.sparse_module.load_checkpoint(checkpoint_dir, model_state_dict)
        self.dense_module.load_state_dict(model_state_dict, strict=False)

    def _lookup_result_from_ops(
        self,
        user_ids: torch.Tensor,
        lookup_res,
    ) -> KVLookupResult:
        return KVLookupResult(
            user_ids=user_ids,
            cached_start_indices=lookup_res[0],
            cached_lengths=lookup_res[1],
            gpu_cached_start_indices=lookup_res[2],
            gpu_cached_lengths=lookup_res[3],
            host_cached_start_indices=lookup_res[4],
            host_cached_lengths=lookup_res[5],
            extra={"onboard_task_ids": lookup_res[6]},
        )

    def _kvcache_metadata_from_ops(self, alloc_result) -> KVCacheMetadata:
        return KVCacheMetadata(
            page_ids_gpu_buffer=alloc_result[0],
            metadata_gpu_buffer=alloc_result[1],
            kv_indices=alloc_result[0],
            kv_indptr=alloc_result[2],
            kv_last_page_len=alloc_result[3],
            total_history_lengths=alloc_result[4],
            total_history_offsets=alloc_result[5],
            new_history_offsets=alloc_result[6],
            batch_indices=alloc_result[7],
            position=alloc_result[8],
            new_history_nnz=alloc_result[9],
            new_history_nnz_cuda=alloc_result[10],
            kv_seqlens=alloc_result[11],
            kv_seqlen_offsets=alloc_result[12],
            kv_cache_table=None,
            kv_onload_handle=None,
            max_seqlen=self.kvcache_config.max_seq_len,
        )

    def _strip_cached_tokens(self, batch: HSTUBatch, cached_lengths: torch.Tensor):
        num_context = len(batch.contextual_feature_names)
        feature_order = list(range(num_context + 2))
        lengths = batch.features.lengths()
        cached_i64 = cached_lengths.to(device=lengths.device, dtype=torch.int64)
        new_values, new_lengths = _STRIP_CACHED_TOKENS_OP(
            batch.features.values(),
            lengths,
            batch.features.offsets(),
            cached_i64,
            feature_order,
        )
        batch.features = KeyedJaggedTensor(
            values=new_values,
            lengths=new_lengths,
            keys=batch.features.keys(),
        )
        return batch

    def _strip_cached_tokens_host(
        self, batch: HSTUBatch, lengths_host: torch.Tensor, cached_lengths: torch.Tensor
    ):
        """_strip_cached_tokens from host copies of the lengths and cached
        lengths: no device-to-host copy. Returns the batch and its host lengths."""
        num_context = len(batch.contextual_feature_names)
        feature_order = list(range(num_context + 2))
        (
            new_values,
            new_lengths,
            new_lengths_host,
        ) = torch.ops.hstu_cuda_ops.strip_cached_tokens_host(
            batch.features.values(),
            batch.features.lengths(),
            lengths_host,
            cached_lengths,
            feature_order,
        )
        batch.features = KeyedJaggedTensor(
            values=new_values,
            lengths=new_lengths,
            keys=batch.features.keys(),
        )
        return batch, new_lengths_host

    @staticmethod
    def _preprocess_host_lengths(
        batch: HSTUBatch, lengths_host: torch.Tensor, num_candidates_host: torch.Tensor
    ):
        """Host item lengths, action lengths and candidate counts for the
        preprocessor, from the host copy of the KJT lengths (key-major)."""
        keys = list(batch.features.keys())
        per_key = lengths_host.view(len(keys), -1)
        return (
            per_key[keys.index(batch.item_feature_name)],
            per_key[keys.index(batch.action_feature_name)],
            num_candidates_host,
        )

    def forward(
        self,
        batch: HSTUBatch,
        user_ids: torch.Tensor,
        total_history_lengths: torch.Tensor,
        lengths_host: Optional[torch.Tensor] = None,
        num_candidates_host: Optional[torch.Tensor] = None,
    ):
        """lengths_host and num_candidates_host: optional host copies of
        batch.features.lengths() and batch.num_candidates. With them, every size
        the host needs is computed on the host, and the forward copies nothing
        from the device except inside the embedding library."""
        with torch.inference_mode():
            logical_batch_size = user_ids.shape[0]
            # These results become available after the restore has been submitted.
            # This dependency lets embedding/preprocessing overlap the transfer.
            prepared = torch.ops.kvcache_manager_ops.prepare_request(
                user_ids, total_history_lengths
            )
            lookup_res = prepared[:7]
            alloc_result = prepared[7:-1]
            onboard_task_ids = prepared[-1]
            kvcache_metadata = self._kvcache_metadata_from_ops(alloc_result)

            lookup_result = self._lookup_result_from_ops(user_ids, lookup_res)
            host_lengths = None
            if lengths_host is not None and num_candidates_host is not None:
                striped_batch, striped_lengths_host = self._strip_cached_tokens_host(
                    batch, lengths_host, lookup_result.cached_lengths
                )
                embeddings = self.sparse_module(
                    striped_batch.features, lengths_host=striped_lengths_host
                )
                host_lengths = self._preprocess_host_lengths(
                    striped_batch, striped_lengths_host, num_candidates_host
                )
            else:
                striped_batch = self._strip_cached_tokens(
                    batch, lookup_result.cached_lengths
                )
                embeddings = self.sparse_module(striped_batch.features)

            jagged_data = self.dense_module._hstu_block._preprocessor(
                embeddings=embeddings,
                batch=striped_batch,
                # The cached lengths are on the host: a non-blocking copy does
                # not wait for the device.
                seq_start_position=lookup_result.cached_lengths.to(
                    device=striped_batch.features.values().device, non_blocking=True
                ),
                host_lengths=host_lengths,
            )
            jagged_data.scaling_seqlen = self.dense_module._scaling_seqlen
            kvcache_metadata.kv_seqlen_offsets = (
                kvcache_metadata.total_history_offsets
                + jagged_data.num_candidates_offsets
            )
            kvcache_metadata.kv_seqlens = (
                kvcache_metadata.total_history_lengths + jagged_data.num_candidates
            )
            block = self.dense_module._hstu_block
            if (
                block.config.export_mode
                and block.config.backbone == "hstu"
                and len(block._attention_layers) > 0
            ):
                kvcache_metadata.onboard_task_ids = onboard_task_ids
            else:
                kvcache_metadata.kv_cache_table = (
                    torch.ops.kvcache_manager_ops.onboard_wait(
                        onboard_task_ids, jagged_data.values
                    )
                )

            num_tokens = striped_batch.features.values().shape[0]
            jagged_data.values = self.dense_module._hstu_block.predict(
                logical_batch_size,
                num_tokens,
                jagged_data.values,
                jagged_data,
                kvcache_metadata,
                use_cudagraph=False,
            )

            jagged_data = self.dense_module._hstu_block._postprocessor(jagged_data)
            logits = self.dense_module._mlp(jagged_data.values)
            offload_ticket = None
            if self.offload_to_cpu:
                offload_ticket = torch.ops.kvcache_manager_ops.offload_launch(
                    user_ids,
                    total_history_lengths,
                    lookup_res[1],
                    lookup_res[5],
                    lookup_res[2],
                    lookup_res[3],
                    alloc_result[0],
                    alloc_result[2],
                    # Built on the host: a device constant would be copied back.
                    [torch.full((1,), -1, dtype=torch.int64)],
                    logits,
                )
            # The request commits at offload_launch, or else at request_finish;
            # a request that fails before then is rolled back. request_finish
            # returns a fresh tensor so it stays live in the exported graph,
            # and its ticket input keeps offload_launch live too.
            return torch.ops.kvcache_manager_ops.request_finish(logits, offload_ticket)
