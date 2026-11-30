// IndexedDB keeps selected files across refreshes without filling localStorage.
import 'dart:html' as html;
import 'dart:typed_data';
import 'draft_media_bytes.dart';

Future<dynamic> _database() async {
  final factory = html.window.indexedDB;
  if (factory == null) throw StateError('Browser media storage is unavailable');
  return factory.open(
    'staybuddy_owner_draft_media',
    version: 1,
    onUpgradeNeeded: (event) {
      final database = (event.target as dynamic).result;
      database.createObjectStore('files');
    },
  );
}

Future<void> saveDraftMedia(String key, Uint8List bytes) async {
  final database = await _database();
  try {
    final transaction = database.transaction('files', 'readwrite');
    await transaction.objectStore('files').put(html.Blob([bytes]), key);
    await transaction.completed;
  } finally {
    database.close();
  }
}

Future<Uint8List?> readDraftMedia(String key) async {
  final database = await _database();
  try {
    final transaction = database.transaction('files', 'readonly');
    final blob = await transaction.objectStore('files').getObject(key);
    if (blob == null) return null;
    final reader = html.FileReader();
    reader.readAsArrayBuffer(blob as html.Blob);
    await reader.onLoad.first;
    return draftMediaBytes(reader.result);
  } finally {
    database.close();
  }
}

Future<void> removeDraftMedia(String key) async {
  final database = await _database();
  try {
    final transaction = database.transaction('files', 'readwrite');
    await transaction.objectStore('files').delete(key);
    await transaction.completed;
  } finally {
    database.close();
  }
}
