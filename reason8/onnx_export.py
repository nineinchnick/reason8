"""What every ONNX network we publish goes through before it is written."""

from google.protobuf.message import Message

#: Where PyTorch's exporter records how it built a graph: stack traces with the paths of
#: the exporting machine, module and variable names. ONNX Runtime reads neither.
DEBUG_FIELDS = ("doc_string", "metadata_props")


def serialize_without_debug_info(proto: Message) -> bytes:
    _clear_debug_fields(proto)
    return proto.SerializeToString()


def _clear_debug_fields(message: Message) -> None:
    for field, value in message.ListFields():
        if field.name in DEBUG_FIELDS:
            message.ClearField(field.name)
            continue
        if field.message_type is None:
            continue
        for child in value if field.is_repeated else (value,):
            _clear_debug_fields(child)
