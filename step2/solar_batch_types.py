"""Python binding for solar_batch.idl (same form rtiddsgen generates)."""
from dataclasses import field
from typing import Sequence

import rti.idl as idl

MAX_PANELS_PER_GROUP = 2500

Solar = idl.get_module("Solar")


@idl.struct(
    type_annotations=[idl.type_name("Solar::PanelBatch")],
    member_annotations={
        "group_id": [idl.key],
        "voltage": [idl.bound(MAX_PANELS_PER_GROUP)],
        "current": [idl.bound(MAX_PANELS_PER_GROUP)],
        "power": [idl.bound(MAX_PANELS_PER_GROUP)],
        "status": [idl.bound(MAX_PANELS_PER_GROUP)],
        "label": [idl.bound(MAX_PANELS_PER_GROUP)],
    },
)
class Solar_PanelBatch:
    group_id: idl.int32 = 0
    seq: idl.int64 = 0
    t_sample_ns: idl.int64 = 0
    t_pub_ns: idl.int64 = 0
    sim_time_s: float = 0.0
    first_panel: idl.int32 = 0
    voltage: Sequence[idl.float32] = field(default_factory=idl.array_factory(idl.float32))
    current: Sequence[idl.float32] = field(default_factory=idl.array_factory(idl.float32))
    power: Sequence[idl.float32] = field(default_factory=idl.array_factory(idl.float32))
    status: Sequence[idl.uint8] = field(default_factory=idl.array_factory(idl.uint8))
    label: Sequence[idl.uint8] = field(default_factory=idl.array_factory(idl.uint8))


Solar.PanelBatch = Solar_PanelBatch
PanelBatch = Solar_PanelBatch


# 16-bit variant (step 2c): V, I, P as IEEE half floats carried in uint16
# (2 bytes instead of 4) -> 7 bytes per panel instead of 13. Half precision at
# these magnitudes: V ~37 V +-0.016 V, I ~10 A +-0.004 A, P ~400 W +-0.13 W.
@idl.struct(
    type_annotations=[idl.type_name("Solar::PanelBatch16")],
    member_annotations={
        "group_id": [idl.key],
        "voltage": [idl.bound(MAX_PANELS_PER_GROUP)],
        "current": [idl.bound(MAX_PANELS_PER_GROUP)],
        "power": [idl.bound(MAX_PANELS_PER_GROUP)],
        "status": [idl.bound(MAX_PANELS_PER_GROUP)],
        "label": [idl.bound(MAX_PANELS_PER_GROUP)],
    },
)
class Solar_PanelBatch16:
    group_id: idl.int32 = 0
    seq: idl.int64 = 0
    t_sample_ns: idl.int64 = 0
    t_pub_ns: idl.int64 = 0
    sim_time_s: float = 0.0
    first_panel: idl.int32 = 0
    voltage: Sequence[idl.uint16] = field(default_factory=idl.array_factory(idl.uint16))
    current: Sequence[idl.uint16] = field(default_factory=idl.array_factory(idl.uint16))
    power: Sequence[idl.uint16] = field(default_factory=idl.array_factory(idl.uint16))
    status: Sequence[idl.uint8] = field(default_factory=idl.array_factory(idl.uint8))
    label: Sequence[idl.uint8] = field(default_factory=idl.array_factory(idl.uint8))


Solar.PanelBatch16 = Solar_PanelBatch16
PanelBatch16 = Solar_PanelBatch16
