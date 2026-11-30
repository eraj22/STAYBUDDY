import 'dart:typed_data';

/// FileReader may return a buffer or an already converted typed byte view.
Uint8List draftMediaBytes(Object? value) {
  if (value is Uint8List) return value;
  if (value is ByteBuffer) return value.asUint8List();
  if (value is TypedData) {
    return value.buffer.asUint8List(value.offsetInBytes, value.lengthInBytes);
  }
  if (value is List<int>) return Uint8List.fromList(value);
  throw const FormatException('The saved file could not be read as bytes.');
}
