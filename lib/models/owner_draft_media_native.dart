import 'dart:convert';
import 'dart:typed_data';
import 'package:shared_preferences/shared_preferences.dart';

Future<void> saveDraftMedia(String key, Uint8List bytes) async {
  final preferences = await SharedPreferences.getInstance();
  if (!await preferences.setString('owner_media_$key', base64Encode(bytes))) {
    throw StateError('Could not save selected media');
  }
}

Future<Uint8List?> readDraftMedia(String key) async {
  final preferences = await SharedPreferences.getInstance();
  final encoded = preferences.getString('owner_media_$key');
  return encoded == null ? null : base64Decode(encoded);
}

Future<void> removeDraftMedia(String key) async {
  final preferences = await SharedPreferences.getInstance();
  await preferences.remove('owner_media_$key');
}
