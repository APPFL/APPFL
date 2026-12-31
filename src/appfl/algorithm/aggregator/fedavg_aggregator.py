import gc
import copy
import torch
from omegaconf import DictConfig
from appfl.algorithm.aggregator import BaseAggregator
from typing import Union, Dict, OrderedDict, Any, Optional
from appfl.privacy.secure_aggregator import SecureAggregator
from appfl.misc.memory_utils import (
    clone_state_dict_optimized,
    safe_inplace_operation,
    optimize_memory_cleanup,
    split_state_dict_by_size,
    get_state_dict_memory_info,
)


class FedAvgAggregator(BaseAggregator):
    """
    :param `model`: An optional instance of the model to be trained in the federated learning setup.
        This can be useful for aggregating parameters that does requires gradient, such as the batch
        normalization layers. If not provided, the aggregator will only aggregate the parameters
        sent by the clients.
    :param `aggregator_configs`: Configuration for the aggregator. It should be specified in the YAML
        configuration file under `aggregator_kwargs`.
    :param `logger`: An optional instance of the logger to be used for logging.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        aggregator_configs: DictConfig = DictConfig({}),
        logger: Optional[Any] = None,
    ):
        self.model = model
        self.logger = logger
        self.aggregator_configs = aggregator_configs
        self.client_weights_mode = aggregator_configs.get(
            "client_weights_mode", "equal"
        )
        if self.client_weights_mode not in ("equal", "sample_size"):
            raise ValueError(
                f"Unsupported client_weights_mode {self.client_weights_mode!r} for "
                f"{type(self).__name__}, expected 'equal' or 'sample_size'"
            )

        # Check for optimize_memory in aggregator_configs, default to True
        self.optimize_memory = getattr(aggregator_configs, "optimize_memory", True)

        self._tied_names = {}
        self._chunk_sources = {}
        self._chunks_remaining = 0
        if self.model is not None:
            # state_dict() includes every name of a tied parameter.
            self.named_parameters = set()
            names = {}
            for name, param in self.model.named_parameters(remove_duplicate=False):
                self.named_parameters.add(name)
                names.setdefault(param, []).append(name)
            for aliases in names.values():
                if len(aliases) > 1:
                    self._tied_names.update(dict.fromkeys(aliases, aliases))

            # A shared layer can have several names for a running statistic.
            # Only persistent buffers belong to the state, never to the optimizer.
            buffers = {}
            for name, buffer in self.model.named_buffers(remove_duplicate=False):
                buffers.setdefault(buffer, []).append(name)
            shared = [group for group in buffers.values() if len(group) > 1]
            if shared:
                keys = self.model.state_dict().keys()
                for group in shared:
                    aliases = [name for name in group if name in keys]
                    if len(aliases) > 1:
                        self._tied_names.update(dict.fromkeys(aliases, aliases))
        else:
            self.named_parameters = None

        self.global_state = None  # Models parameters that are used for aggregation, this is unknown at the beginning

        self.step = {}

        # Chunking configuration for GetGlobalModel (set by communicator)
        self.model_chunk_size = None  # Set by communicator via set_model_chunk_size()

    def set_model_chunk_size(self, chunk_size: int):
        """
        Set the chunk size for GetGlobalModel chunking.
        Called by the communicator to configure chunking behavior.

        :param chunk_size: Size in bytes for each chunk
        """
        self.model_chunk_size = chunk_size

    def get_parameters(self, **kwargs) -> Dict:
        """
        The aggregator can deal with three general aggregation cases:

        - The model is provided to the aggregator and it has the same state as the global state
        [**Note**: By global state, it means the state of the model that is used for aggregation]:
            In this case, the aggregator will always return the global state of the model.
        - The model is provided to the aggregator, but it has a different global state (e.g., part of the model is shared for aggregation):
            In this case, the aggregator will return the whole state of the model at the beginning (i.e., when it does not have the global state),
            and return the global state afterward.
        - The model is not provided to the aggregator:
            In this case, the aggregator will raise an error when it does not have the global state (i.e., at the beginning), and return the global state afterward.

        Additionally supports chunked transfer:
        - If `_request_chunked=True` and model is large, returns chunk 0 with metadata
        - If `_chunk_id` is specified, returns that specific chunk with metadata
        """
        request_chunked = kwargs.get("_request_chunked", False)
        requested_chunk_id = kwargs.get("_chunk_id", None)

        # Handle chunked requests (stateless - client specifies which chunk)
        if self.model_chunk_size is not None and (
            request_chunked or requested_chunk_id is not None
        ):
            if self.global_state is None:
                if self.model is not None:
                    param_source = self.model.state_dict()
                else:
                    raise ValueError("Model is not provided to the aggregator.")
            else:
                param_source = self.global_state
            mem_info = get_state_dict_memory_info(param_source)
            if mem_info["total_bytes"] > self.model_chunk_size:
                chunks = list(
                    split_state_dict_by_size(param_source, self.model_chunk_size)
                )
                total_chunks = len(chunks)
                if requested_chunk_id is not None:
                    chunk_idx = requested_chunk_id
                else:
                    # First request (_request_chunked=True, no _chunk_id) - return chunk 0
                    chunk_idx = 0
                    if self.logger:
                        self.logger.info(
                            f"GetGlobalModel: Model size {mem_info['total_mb']:.2f} MB will be sent in {total_chunks} chunks"
                        )

                _, chunk_dict, chunk_keys = chunks[chunk_idx]
                chunk_result = {}
                with torch.no_grad():
                    for k in chunk_keys:
                        if k in param_source:
                            chunk_result[k] = param_source[k].clone().detach()

                response_metadata = {
                    "_chunk_idx": chunk_idx,
                    "_total_chunks": total_chunks,
                    "_chunk_keys": chunk_keys,
                }

                if self.logger:
                    chunk_size_mb = sum(
                        t.numel() * t.element_size() for t in chunk_result.values()
                    ) / (1024 * 1024)
                    self.logger.info(
                        f"GetGlobalModel: Returning global model chunk [{chunk_idx + 1}/{total_chunks}] ({chunk_size_mb:.2f} MB)"
                    )
                return (chunk_result, response_metadata)

        if self.global_state is None:
            if self.model is not None:
                if self.optimize_memory:
                    return clone_state_dict_optimized(self.model.state_dict())
                else:
                    return copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")

        if self.optimize_memory:
            return clone_state_dict_optimized(self.global_state)
        else:
            return {k: v.clone() for k, v in self.global_state.items()}

    def aggregate(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]], **kwargs
    ) -> Dict:
        """
        Take the weighted average of local models from clients and return the global model.

        Supports streamed aggregation: if _chunk_idx is in kwargs, only aggregates that chunk.
        """
        secure_enabled = self.aggregator_configs.get("use_secure_agg", False)
        assert not (secure_enabled and "_chunk_idx" in kwargs), (
            "Secure aggregation does not support chunked aggregation yet."
        )

        # Check if this is streamed aggregation
        if "_chunk_idx" in kwargs:
            return self._aggregate_chunk(local_models, **kwargs)

        # detect masked payload format
        def _is_masked_payload(x):
            return isinstance(x, dict) and x.get("type") == "masked_update_flat"

        if secure_enabled and all(_is_masked_payload(m) for m in local_models.values()):
            payloads = list(local_models.items())  # list of (client_id, payload)
            # assume all shapes identical and flat dtype identical
            first_payload = payloads[0][1]
            shapes = first_payload["shapes"]
            device = torch.device(self.aggregator_configs.get("device", "cpu"))
            total_examples = sum(p["num_examples"] for _, p in payloads)

            # compute weighted sum of masked flats (weights = num_examples / total_examples or equal)
            weighted_sum = None
            for client_id, p in payloads:
                flat = p["flat"].to(device)
                if self.client_weights_mode == "sample_size":
                    w = float(p["num_examples"]) / float(total_examples)
                else:
                    w = 1.0 / len(payloads)
                if weighted_sum is None:
                    weighted_sum = w * flat
                else:
                    weighted_sum = weighted_sum + w * flat
            # unflatten into delta state
            aggregated_state = SecureAggregator.unflatten_to_state_dict(
                weighted_sum, shapes, device
            )
            # Initialize or update global_state
            if self.global_state is None:
                self.global_state = {
                    name: tensor.detach().clone()
                    for name, tensor in aggregated_state.items()
                }
            else:
                if self.optimize_memory:
                    with torch.no_grad():
                        for name, tensor in aggregated_state.items():
                            if name in self.global_state:
                                self.global_state[name] = safe_inplace_operation(
                                    self.global_state[name], "add", tensor
                                )
                            else:
                                self.global_state[name] = tensor.detach().clone()
                    optimize_memory_cleanup(force_gc=True)
                else:
                    for name, tensor in aggregated_state.items():
                        if name in self.global_state:
                            self.global_state[name] = self.global_state[name] + tensor
                        else:
                            self.global_state[name] = tensor.detach().clone()

            if self.model is not None:
                self.model.load_state_dict(self.global_state, strict=False)

            if self.optimize_memory:
                return clone_state_dict_optimized(self.global_state)
            else:
                return {k: v.clone() for k, v in self.global_state.items()}

        # Memory optimization: Initialize global state efficiently
        if self.global_state is None:
            if self.model is not None:
                try:
                    if self.optimize_memory:
                        # More memory-efficient initialization
                        self.global_state = {}
                        model_state = self.model.state_dict()
                        first_model = list(local_models.values())[0]
                        with torch.no_grad():
                            for name in first_model:
                                if name in model_state:
                                    self.global_state[name] = (
                                        model_state[name].clone().detach()
                                    )
                        gc.collect()
                    else:
                        self.global_state = {
                            name: self.model.state_dict()[name]
                            for name in list(local_models.values())[0]
                        }
                except:  # noqa E722
                    if self.optimize_memory:
                        self.global_state = {}
                        with torch.no_grad():
                            for name, tensor in list(local_models.values())[0].items():
                                self.global_state[name] = tensor.detach().clone()
                        gc.collect()
                    else:
                        self.global_state = {
                            name: tensor.detach().clone()
                            for name, tensor in list(local_models.values())[0].items()
                        }
            else:
                if self.optimize_memory:
                    self.global_state = {}
                    with torch.no_grad():
                        for name, tensor in list(local_models.values())[0].items():
                            self.global_state[name] = tensor.detach().clone()
                    gc.collect()
                else:
                    self.global_state = {
                        name: tensor.detach().clone()
                        for name, tensor in list(local_models.values())[0].items()
                    }

        if self._tied_names:
            # Learn all names for this round before filling any client's gaps.
            # Otherwise the first client determines which aliases get updated.
            for model in local_models.values():
                for key in self._tied_names.keys() & model.keys():
                    self._init_tied_state(key)
            local_models = {
                client: self._with_tied_state(model)
                for client, model in local_models.items()
            }

        self.compute_steps(local_models)

        # Memory optimization: More efficient aggregation with cleanup
        if self.optimize_memory:
            with torch.no_grad():
                for name in self.global_state:
                    if name in self.step:
                        # Use safe in-place operations with dtype checking
                        self.global_state[name] = safe_inplace_operation(
                            self.global_state[name], "add", self.step[name]
                        )
                    else:
                        param_sum = torch.zeros_like(self.global_state[name])
                        # Efficiently sum parameters with dtype checking
                        for _, model in local_models.items():
                            param_sum = safe_inplace_operation(
                                param_sum, "add", model[name]
                            )

                        # Safe division with dtype handling
                        self.global_state[name] = safe_inplace_operation(
                            param_sum, "div", len(local_models)
                        )
                        optimize_memory_cleanup(param_sum, force_gc=False)

            optimize_memory_cleanup(force_gc=True)
            self.step.clear()
        else:
            # Original behavior
            for name in self.global_state:
                if name in self.step:
                    self.global_state[name] = self.global_state[name] + self.step[name]
                else:
                    param_sum = torch.zeros_like(self.global_state[name])
                    for _, model in local_models.items():
                        param_sum += model[name]
                    # make sure global state have the same type as the local model
                    self.global_state[name] = torch.div(
                        param_sum, len(local_models)
                    ).type(param_sum.dtype)

        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        if self.optimize_memory:
            return clone_state_dict_optimized(self.global_state)
        else:
            return {k: v.clone() for k, v in self.global_state.items()}

    def _get_client_weights(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]]
    ) -> Dict[Union[str, int], float]:
        """
        Return the weight of each client in `local_models`; the weights sum to 1.
        In "sample_size" mode, each client is weighted by its share of the round's
        total sample size. If any client in the round has no registered sample size,
        or the total is 0, the whole round falls back to equal weights, as in
        "equal" mode, so such a client cannot overscale the step.
        """
        sample_sizes = getattr(self, "client_sample_size", {})
        if self.client_weights_mode == "sample_size" and all(
            client_id in sample_sizes for client_id in local_models
        ):
            total_sample_size = sum(
                sample_sizes[client_id] for client_id in local_models
            )
            if total_sample_size > 0:
                return {
                    client_id: sample_sizes[client_id] / total_sample_size
                    for client_id in local_models
                }
        return {client_id: 1.0 / len(local_models) for client_id in local_models}

    def compute_steps(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]]
    ):
        """
        Compute the changes to the global model after the aggregation.
        """
        self._warn_missing_sample_sizes(local_models)
        # Memory optimization: More efficient step computation
        if self.optimize_memory:
            with torch.no_grad():
                for name in self.global_state:
                    # Skip integer parameters by averaging them later in the `aggregate` method
                    if (
                        self.named_parameters is not None
                        and name not in self.named_parameters
                    ) or (
                        self.global_state[name].dtype == torch.int64
                        or self.global_state[name].dtype == torch.int32
                    ):
                        continue
                    self.step[name] = torch.zeros_like(self.global_state[name])

                client_weights = self._get_client_weights(local_models)
                for client_id, model in local_models.items():
                    weight = client_weights[client_id]
                    for name in model:
                        if name in self.step:
                            # Safe in-place gradient accumulation
                            diff = model[name] - self.global_state[name]
                            weighted_diff = diff * weight
                            self.step[name] = safe_inplace_operation(
                                self.step[name], "add", weighted_diff
                            )
                            optimize_memory_cleanup(diff, weighted_diff, force_gc=False)
        else:
            # Original behavior
            for name in self.global_state:
                # Skip integer parameters by averaging them later in the `aggregate` method
                if (
                    self.named_parameters is not None
                    and name not in self.named_parameters
                ) or (
                    self.global_state[name].dtype == torch.int64
                    or self.global_state[name].dtype == torch.int32
                ):
                    continue
                self.step[name] = torch.zeros_like(self.global_state[name])

            client_weights = self._get_client_weights(local_models)
            for client_id, model in local_models.items():
                weight = client_weights[client_id]
                for name in model:
                    if name in self.step:
                        self.step[name] += weight * (
                            model[name] - self.global_state[name]
                        )

        self._apply_optimizer()

    def _apply_optimizer(self):
        """Transform the current parameter steps using the server optimizer."""

    def _copy_tied_state(self, source, target):
        # Either name can arrive first next round. Keep optimizer history
        # for parameters and separate storage for in-place updates.
        for state in (
            self.global_state,
            getattr(self, "m_vector", {}),
            getattr(self, "v_vector", {}),
        ):
            if source in state:
                state[target] = state[source].clone()

    def _init_tied_state(self, key):
        if key not in self.global_state:
            for alias in self._tied_names.get(key, ()):
                if alias in self.global_state:
                    self._copy_tied_state(alias, key)
                    break

    def _with_tied_state(self, model):
        """Fill in missing names only for parameters or buffers already shared."""
        missing = {}
        for key in self._tied_names.keys() & model.keys():
            for alias in self._tied_names[key]:
                if alias in self.global_state and alias not in model:
                    missing[alias] = model[key]
        return {**model, **missing} if missing else model

    def _chunk_updates(self, chunk_keys):
        """Aggregate each shared tensor once, even across chunks."""
        if not self._tied_names:
            return chunk_keys, {}
        updates = []
        copies = {}
        for key in chunk_keys:
            if key in self._chunk_sources:
                # A later chunk can introduce a name we have never received.
                if key not in self.global_state:
                    copies[key] = self._chunk_sources[key]
                continue

            self._init_tied_state(key)
            updates.append(key)
            for alias in self._tied_names.get(key, ()):
                if alias != key:
                    self._chunk_sources[alias] = key
                    # A partial upload can omit a previously shared alias.
                    if alias in self.global_state:
                        copies[alias] = key
        return updates, copies

    def _aggregate_chunk(
        self, local_models: Dict[Union[str, int], Union[Dict, OrderedDict]], **kwargs
    ) -> Dict:
        """Memory-efficient chunk aggregation for streamed aggregation."""
        # Extract chunk metadata (scheduler aggregates kwargs by client_id)
        # All clients should have same chunk_idx/keys/total, so take from first client
        chunk_keys_dict = kwargs["_chunk_keys"]
        chunk_keys = list(chunk_keys_dict.values())[0]  # Get from first client

        if self._tied_names:
            # With a known count, chunk zero need not arrive first.
            if "_total_chunks" in kwargs:
                if not self._chunks_remaining:
                    self._chunk_sources.clear()
                    self._chunks_remaining = next(
                        iter(kwargs["_total_chunks"].values())
                    )
                self._chunks_remaining -= 1
            elif next(iter(kwargs["_chunk_idx"].values())) == 0:
                self._chunk_sources.clear()
                self._chunks_remaining = 0

        # Initialize global state for chunk if needed
        if self.global_state is None:
            self.global_state = {}

        updates, copies = self._chunk_updates(chunk_keys)
        with torch.no_grad():
            first_model = list(local_models.values())[0]
            model_state = self.model.state_dict() if self.model is not None else {}
            for key in updates:
                if key not in self.global_state and key in first_model:
                    initial = model_state.get(key, first_model[key])
                    self.global_state[key] = initial.detach().clone()

        self._compute_chunk_steps(local_models, updates)
        self._apply_optimizer()

        with torch.no_grad():
            for key in updates:
                if key in self.step:
                    self.global_state[key] = safe_inplace_operation(
                        self.global_state[key], "add", self.step[key]
                    )
                else:
                    param_sum = torch.zeros_like(self.global_state[key])
                    for model in local_models.values():
                        param_sum = safe_inplace_operation(param_sum, "add", model[key])
                    self.global_state[key] = safe_inplace_operation(
                        param_sum, "div", len(local_models)
                    )
                    optimize_memory_cleanup(param_sum, force_gc=False)

            for alias, source in copies.items():
                self._copy_tied_state(source, alias)

        optimize_memory_cleanup(force_gc=True)
        self.step.clear()

        # Update model (partial)
        if self.model is not None:
            current_state = self.model.state_dict()
            for key in chunk_keys:
                if key in self.global_state:
                    current_state[key] = self.global_state[key]
            self.model.load_state_dict(current_state, strict=False)

        # Return aggregated chunk
        return clone_state_dict_optimized({k: self.global_state[k] for k in chunk_keys})

    def _compute_chunk_steps(
        self,
        local_models: Dict[Union[str, int], Union[Dict, OrderedDict]],
        chunk_keys: list,
    ):
        """Compute aggregation steps for chunk parameters."""
        self._warn_missing_sample_sizes(local_models)
        # Optimizer state persists across chunks, but steps belong to this chunk.
        self.step.clear()
        with torch.no_grad():
            for key in chunk_keys:
                if key in self.global_state:
                    if (
                        self.named_parameters is not None
                        and key not in self.named_parameters
                    ) or (
                        self.global_state[key].dtype == torch.int64
                        or self.global_state[key].dtype == torch.int32
                    ):
                        continue
                    self.step[key] = torch.zeros_like(self.global_state[key])

            client_weights = self._get_client_weights(local_models)
            for client_id, model in local_models.items():
                weight = client_weights[client_id]
                for key in chunk_keys:
                    if key in self.step and key in model:
                        diff = model[key] - self.global_state[key]
                        weighted_diff = diff * weight
                        self.step[key] = safe_inplace_operation(
                            self.step[key], "add", weighted_diff
                        )
                        optimize_memory_cleanup(diff, weighted_diff, force_gc=False)
