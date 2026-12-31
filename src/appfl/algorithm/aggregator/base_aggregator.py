import abc
from typing import Dict, Iterable, Union, OrderedDict, Tuple


class BaseAggregator:
    def set_client_sample_size(self, client_id: Union[str, int], sample_size: int):
        """Set the sample size of a client"""
        if not hasattr(self, "client_sample_size"):
            self.client_sample_size = {}
        self.client_sample_size[client_id] = sample_size

    def _warn_missing_sample_sizes(self, client_ids: Iterable[Union[str, int]]) -> None:
        """
        Warn once per aggregator if `client_weights_mode` is "sample_size" but some of
        `client_ids` have no registered sample size. FedAvg-based aggregators then
        weight the whole round equally, and FedAsync/FedBuff give those clients an
        equal weight. A no-op unless the subclass defines `client_weights_mode` and
        `logger`.
        """
        if (
            getattr(self, "client_weights_mode", None) != "sample_size"
            or getattr(self, "_sample_size_warning_issued", False)
            or getattr(self, "logger", None) is None
        ):
            return
        registered = getattr(self, "client_sample_size", {})
        # repr() so a key-type mismatch (registered 0, aggregated "0") is visible.
        missing = [repr(cid) for cid in client_ids if cid not in registered]
        if not missing:
            return
        self._sample_size_warning_issued = True
        shown = ", ".join(missing[:5])
        if len(missing) > 5:
            shown += f" and {len(missing) - 5} more"
        self.logger.warning(
            f"{type(self).__name__}: client_weights_mode is 'sample_size', but no "
            f"sample size is registered for client(s) {shown}. FedAvg-based "
            "aggregators then weight the whole round equally, and FedAsync/FedBuff "
            "give those clients an equal weight. Register every client's sample "
            "size with `ServerAgent.set_sample_size` (or "
            "`appfl.vsim.register_sample_sizes` "
            "for the virtual-time simulator). (Logged once; later clients without a "
            "sample size are not reported.)"
        )

    def _init_model_names(self):
        """Track all parameter names and aliases used by asynchronous updates."""
        self._tied_names = []
        if self.model is not None:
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

    @abc.abstractmethod
    def aggregate(
        self, *args, **kwargs
    ) -> Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict]]:
        """
        Aggregate local model(s) from clients and return the global model
        """
        pass

    @abc.abstractmethod
    def get_parameters(
        self, **kwargs
    ) -> Union[Dict, OrderedDict, Tuple[Union[Dict, OrderedDict], Dict]]:
        """Return global model parameters"""
        pass
