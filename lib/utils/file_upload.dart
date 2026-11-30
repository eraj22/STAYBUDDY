import 'dart:convert';

import 'package:file_picker/file_picker.dart';

/// A file chosen by the user, ready to send as base64 JSON.
class PickedUpload {
  final String name;
  final String contentType;
  final String base64;
  final int size;
  const PickedUpload({required this.name, required this.contentType, required this.base64, required this.size});
}

String mimeForExtension(String ext) {
  switch (ext.toLowerCase()) {
    case 'pdf':
      return 'application/pdf';
    case 'png':
      return 'image/png';
    case 'jpg':
    case 'jpeg':
      return 'image/jpeg';
    default:
      return 'application/octet-stream';
  }
}

/// Opens the platform picker for a PDF/JPEG/PNG up to [maxBytes].
/// Returns null when the user cancels. Throws with a readable message on
/// unsupported or oversized files.
Future<PickedUpload?> pickPdfOrImage({String title = 'Choose a file', bool imagesOnly = false, int maxBytes = 5 * 1024 * 1024}) async {
  final picked = await FilePicker.pickFiles(
    dialogTitle: title,
    type: FileType.custom,
    allowedExtensions: imagesOnly ? const ['jpg', 'jpeg', 'png'] : const ['pdf', 'jpg', 'jpeg', 'png'],
  );
  if (picked.isEmpty) return null;
  final file = picked.first;
  final bytes = await file.readAsBytes();
  if (bytes.length > maxBytes) throw Exception('${file.name} is larger than ${(maxBytes / 1024 / 1024).round()} MB.');
  final type = mimeForExtension(file.extension ?? file.name.split('.').last);
  if (type == 'application/octet-stream') throw Exception('Only PDF, JPG and PNG files are supported.');
  return PickedUpload(name: file.name, contentType: type, base64: base64Encode(bytes), size: bytes.length);
}
