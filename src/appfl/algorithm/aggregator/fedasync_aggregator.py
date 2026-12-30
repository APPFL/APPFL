import copy
import gc
import torch
from omegaconf import DictConfig
from appfl.algorithm.aggregator import BaseAggregator
from typing import Union, Dict, OrderedDict, Any, Optional
from appfl.misc.memory_utils import (
    clone_state_dict_optimized,
    safe_inplace_operation,
    optimize_memory_cleanup,
)


class FedAsyncAggregator(BaseAggregator):
    """
    FedAsync Aggregator class for Federated Learning.
    For more details, check paper: https://arxiv.org/pdf/1903.03934.pdf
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

        self._tied_names = []
        if model is not None:
            # A state dict includes every name of a tied parameter.
            self.named_parameters = set()
            names = {}
            for name, param in self.model.named_parameters(remove_duplicate=False):
                self.named_parameters.add(name)
                names.setdefault(param, []).append(name)
            self._tied_names = [group for group in names.values() if len(group) > 1]

            # A shared layer can also have multiple names for a running
            # statistic. Only persistent buffers belong to the model state.
            buffers = {}
            for name, buf in self.model.named_buffers(remove_duplicate=False):
                buffers.setdefault(buf, []).append(name)
            shared = [group for group in buffers.values() if len(group) > 1]
            if shared:
                keys = self.model.state_dict().keys()
                for group in shared:
                    persistent = [name for name in group if name in keys]
                    if len(persistent) > 1:
                        self._tied_names.append(persistent)
        else:
            self.named_parameters = None

        self.global_state = None  # Models parameters that are used for aggregation, this is unknown at the beginning

        self.staleness_fn = self.__staleness_fn_factory(
            staleness_fn_name=self.aggregator_configs.get("staleness_fn", "constant"),
            **self.aggregator_configs.get("staleness_fn_kwargs", {}),
        )
        self.alpha = self.aggregator_configs.get("alpha", 0.9)
        self.global_step = 0
        self.client_step = {}
        self.step = {}

    def get_parameters(
        self, client_id: Optional[Union[str, int]] = None, **kwargs
    ) -> Dict:
        """
        Return the global model, optionally recording which global version the
        requesting client is about to train from.

        :param client_id: The client this model is being sent to. Supplying it
            records the download, so staleness is measured from the version the
            client actually trained from. Without it, staleness is derived from
            the client's previous *upload* (see `compute_steps`), which assumes
            the client re-downloads immediately after uploading — true when
            clients loop upload -> download, false when a client sits idle
            between rounds and then receives a fresher model than that
            assumption implies. Omit it only when no single client is requesting
            the model; a client that aggregates without one logs a warning.

        The aggregator can deal with three general aggregation cases:

        - The model is provided to the aggregator and it has the same state as the global state
        [**Note**: By global state, it means the state of the model that is used for aggregation]:
            In this case, the aggregator will always return the global state of the model.
        - The model is provided to the aggregator, but it has a different global state (e.g., part of the model is shared for aggregation):
            In this case, the aggregator will return the whole state of the model at the beginning (i.e., when it does not have the global state),
            and return the global state afterward.
        - The model is not provided to the aggregator:
            In this case, the aggregator will raise an error when it does not have the global state (i.e., at the beginning), and return the global state afterward.
        """
        if client_id is not None:
            self.client_step[client_id] = self.global_step

        if self.global_state is None:
            if self.model is not None:
                if self.optimize_memory:
                    with torch.no_grad():
                        result = copy.deepcopy(self.model.state_dict())
                    gc.collect()
                    return result
                else:
                    return copy.deepcopy(self.model.state_dict())
            else:
                raise ValueError("Model is not provided to the aggregator.")

        # Memory optimization: Use efficient state dict cloning
        if self.optimize_memory:
            return clone_state_dict_optimized(self.global_state)
        else:
            return {k: v.clone() for k, v in self.global_state.items()}

    def _with_tied_state(self, local_model):
        """A client may send just one name for a shared parameter or buffer."""
        missing = {}
        for group in self._tied_names:
            source = next((name for name in group if name in local_model), None)
            if source is not None:
                for name in group:
                    if name in self.global_state and name not in local_model:
                        missing[name] = local_model[source]
        return {**local_model, **missing} if missing else local_model

    def aggregate(
        self,
        client_id: Union[str, int],
        local_model: Union[Dict, OrderedDict],
        **kwargs,
    ) -> Dict:
        # Memory optimization: Efficient global state initialization
        if self.global_state is None:
            if self.model is not None:
                try:
                    if self.optimize_memory:
                        with torch.no_grad():
                            self.global_state = {
                                name: self.model.state_dict()[name]
                                for name in local_model
                            }
                        gc.collect()
                    else:
                        self.global_state = {
                            name: self.model.state_dict()[name] for name in local_model
                        }
                except:  # noqa E722
                    if self.optimize_memory:
                        with torch.no_grad():
                            self.global_state = {
                                name: tensor.detach().clone()
                                for name, tensor in local_model.items()
                            }
                        gc.collect()
                    else:
                        self.global_state = {
                            name: tensor.detach().clone()
                            for name, tensor in local_model.items()
                        }
            else:
                if self.optimize_memory:
                    with torch.no_grad():
                        self.global_state = {
                            name: tensor.detach().clone()
                            for name, tensor in local_model.items()
                        }
                    gc.collect()
                else:
                    self.global_state = {
                        name: tensor.detach().clone()
                        for name, tensor in local_model.items()
                    }

            if self.model is not None:
                # The initial state can share storage with the server model.
                # Give each extra name a separate target for the in-place add.
                for group in self._tied_names:
                    for name in group[1:]:
                        if name in self.named_parameters and name in self.global_state:
                            self.global_state[name] = self.global_state[name].clone()

        local_model = self._with_tied_state(local_model)
        self.compute_steps(client_id, local_model)

        # Memory optimization: Use efficient operations for state updates
        if self.optimize_memory:
            with torch.no_grad():
                for name in self.global_state:
                    if name in self.step:
                        self.global_state[name] = safe_inplace_operation(
                            self.global_state[name], "add", self.step[name], alpha=1
                        )
                    else:
                        self.global_state[name] = local_model[name]
        else:
            for name in self.global_state:
                if name in self.step:
                    self.global_state[name] += self.step[name]
                else:
                    self.global_state[name] = local_model[name]

        if self.model is not None:
            self.model.load_state_dict(self.global_state, strict=False)

        self.global_step += 1
        self.client_step[client_id] = self.global_step

        # Memory optimization: Clean up after aggregation step
        if self.optimize_memory:
            optimize_memory_cleanup(local_model, force_gc=True)

        # Memory optimization: Use efficient state dict cloning for return
        if self.optimize_memory:
            return clone_state_dict_optimized(self.global_state)
        else:
            return {k: v.clone() for k, v in self.global_state.items()}

    def _warn_unrecorded_download(self, client_id: Union[str, int]) -> None:
        """Warn once if no caller ever recorded this client's model download."""
        if getattr(self, "_download_warning_issued", False) or self.logger is None:
            return
        self._download_warning_issued = True
        self.logger.warning(
            f"Client {client_id} aggregated with no recorded model download, so "
            "staleness is measured from its previous upload. That is exact when "
            "clients re-download immediately after uploading, but over-counts for "
            "clients that idle between rounds. Pass `client_id` to `get_parameters` "
            "to measure staleness from the download instead. (Logged once.)"
        )

    def compute_steps(
        self,
        client_id: Union[str, int],
        local_model: Union[Dict, OrderedDict],
    ):
        """
        Compute changes to the global model after the aggregation.
        """
        if client_id not in self.client_step:
            # Never recorded at download time, so staleness falls back to counting
            # from this client's previous upload. Exact for the usual
            # upload -> download loop, but wrong for clients that idle in between,
            # so say so once rather than reporting plausible-but-wrong staleness.
            self._warn_unrecorded_download(client_id)
            self.client_step[client_id] = 0
        gradient_based = self.aggregator_configs.get("gradient_based", False)
        self._warn_missing_sample_sizes([client_id])
        if (
            self.client_weights_mode == "sample_size"
            and hasattr(self, "client_sample_size")
            and client_id in self.client_sample_size
            and sum(self.client_sample_size.values()) > 0
        ):
            weight = self.client_sample_size[client_id] / sum(
                self.client_sample_size.values()
            )
        else:
            weight = 1.0 / self.aggregator_configs.get("num_clients", 1)
        alpha_t = (
            self.alpha
            * self.staleness_fn(self.global_step - self.client_step[client_id])
            * weight
        )

        for name in self.global_state:
            # Skip integer parameters by averaging them later in the `aggregate` method
            if (
                (
                    self.named_parameters is not None
                    and name not in self.named_parameters
                )
                or self.global_state[name].dtype == torch.int64
                or self.global_state[name].dtype == torch.int32
            ):
                continue
            # Memory optimization: Use efficient operations for step computation
            if self.optimize_memory:
                with torch.no_grad():
                    if gradient_based:
                        self.step[name] = safe_inplace_operation(
                            torch.zeros_like(local_model[name]),
                            "sub",
                            local_model[name],
                            alpha=alpha_t,
                        )
                    else:
                        # Another name in the upload may use the same storage.
                        diff = local_model[name] - self.global_state[name]
                        self.step[name] = diff.mul_(alpha_t)
            else:
                self.step[name] = (
                    alpha_t * (-local_model[name])
                    if gradient_based
                    else alpha_t * (local_model[name] - self.global_state[name])
                )

    def __staleness_fn_factory(self, staleness_fn_name, **kwargs):
        if staleness_fn_name == "constant":
            return lambda u: 1
        elif staleness_fn_name == "polynomial":
            a = kwargs["a"]
            return lambda u: (u + 1) ** (-a)
        elif staleness_fn_name == "hinge":
            a = kwargs["a"]
            b = kwargs["b"]
            return lambda u: 1 if u <= b else 1.0 / (a * (u - b) + 1.0)
        else:
            raise NotImplementedError
