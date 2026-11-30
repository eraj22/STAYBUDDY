import 'dart:typed_data';

import 'package:printing/printing.dart';

Future<void> saveBytes(Uint8List bytes, String filename, String mimeType) async {
  // Printing.sharePdf shares arbitrary bytes with the given file name.
  await Printing.sharePdf(bytes: bytes, filename: filename);
}
