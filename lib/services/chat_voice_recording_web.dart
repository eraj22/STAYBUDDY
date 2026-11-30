import 'dart:html' as html;
import 'dart:typed_data';

import '../models/draft_media_bytes.dart';

Future<Uint8List> readVoiceRecordingBytes(String? recordingPath) async {
  if (recordingPath == null || recordingPath.isEmpty) {
    throw StateError('The browser did not save the voice recording.');
  }

  try {
    final response = await html.HttpRequest.request(
      recordingPath,
      responseType: 'arraybuffer',
    );
    return draftMediaBytes(response.response);
  } finally {
    html.Url.revokeObjectUrl(recordingPath);
  }
}
