"""Service-only adapter contract extension; legacy training contracts stay frozen."""

from dataclasses import asdict, dataclass

from mona_runtime.stream import InputContract as LegacyInputContract


@dataclass(frozen=True)
class InputContract(LegacyInputContract):
    """Opt in to delayed raw replay without changing the legacy causal pipeline."""

    def __post_init__(self) -> None:
        if self.preprocessing not in {"buffered-offline-v1", "buffered-short-v1", "buffered-extrapolated-v1"}:
            super().__post_init__()
            return
        # Reuse all packet, channel, physical-unit and live-device validation.
        # Only this service adapter accepts the new name; old training/personal
        # paths must not silently treat it as causal-v1 training data.
        legacy_fields = {**asdict(self), "preprocessing": "causal-v1"}
        LegacyInputContract(**legacy_fields)
        if (self.sample_rate != 1000.0 or self.mode == "prepared_replay"
                or self.units == "prepared_normalized"):
            raise ValueError("Buffered offline input requires raw eight-channel 1000 Hz EMG")
