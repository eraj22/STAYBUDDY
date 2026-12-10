import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:geolocator/geolocator.dart';

import '../api.dart';

/// Round 22: sends the student's live location to their guardian for the whole
/// time sharing is on, not only while the sharing screen is open.
///
/// * Movement updates every 15 m, plus a fresh reading every 60 s while
///   standing still, so the guardian never sees a stale "older than 5 min" pin.
/// * On Android it runs as a foreground service with a visible notification,
///   so updates continue when the student switches app or locks the phone.
/// * It stops when the student stops sharing, the session expires, or they
///   log out.
class LiveLocationSender {
  LiveLocationSender._();
  static final LiveLocationSender instance = LiveLocationSender._();

  StreamSubscription<Position>? _subscription;
  Timer? _heartbeat;
  int? _sessionId;
  DateTime? _expiresAt;
  DateTime? _lastSent;
  void Function(DateTime sentAt)? onSent;

  int? get sessionId => _sessionId;
  bool get isRunning => _sessionId != null;

  Future<void> start(int sessionId, {DateTime? expiresAt}) async {
    if (_sessionId == sessionId && _subscription != null) {
      _expiresAt = expiresAt;
      return;
    }
    await stop();
    _sessionId = sessionId;
    _expiresAt = expiresAt;

    final LocationSettings settings;
    if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
      settings = AndroidSettings(
        accuracy: LocationAccuracy.high,
        distanceFilter: 15,
        intervalDuration: const Duration(seconds: 30),
        foregroundNotificationConfig: const ForegroundNotificationConfig(
          notificationTitle: 'StayBuddy is sharing your location',
          notificationText: 'Your guardian can see your live location. Open StayBuddy to stop sharing.',
          enableWakeLock: true,
          setOngoing: true,
        ),
      );
    } else {
      settings = const LocationSettings(accuracy: LocationAccuracy.high, distanceFilter: 15);
    }
    try {
      _subscription = Geolocator.getPositionStream(locationSettings: settings).listen(
        _send,
        onError: (_) {},
      );
    } catch (_) {
      // Permission was withdrawn; the heartbeat below retries.
    }
    _heartbeat = Timer.periodic(const Duration(seconds: 60), (_) => sendNow());
  }

  /// Sends one fresh reading right away (also used by the heartbeat).
  Future<void> sendNow() async {
    if (_sessionId == null) return;
    if (_lastSent != null && DateTime.now().difference(_lastSent!) < const Duration(seconds: 45)) return;
    try {
      final position = await Geolocator.getCurrentPosition(desiredAccuracy: LocationAccuracy.high)
          .timeout(const Duration(seconds: 20));
      await _send(position);
    } catch (_) {}
  }

  Future<void> _send(Position position) async {
    final sessionId = _sessionId;
    if (sessionId == null) return;
    if (_expiresAt != null && DateTime.now().isAfter(_expiresAt!)) {
      await stop();
      return;
    }
    try {
      await Api().sendStudentLocationUpdate(
        sessionId: sessionId,
        latitude: position.latitude,
        longitude: position.longitude,
        accuracyMeters: position.accuracy,
      );
      _lastSent = DateTime.now();
      onSent?.call(_lastSent!);
    } catch (error) {
      // A revoked or expired session cannot take updates any more.
      final text = error.toString().toLowerCase();
      if (text.contains('revoked') || text.contains('expired') || text.contains('not active') || text.contains('session not found')) await stop();
    }
  }

  Future<void> stop() async {
    _heartbeat?.cancel();
    _heartbeat = null;
    await _subscription?.cancel();
    _subscription = null;
    _sessionId = null;
    _expiresAt = null;
    _lastSent = null;
  }

  /// After login / app start: carry on an active sharing session.
  Future<void> resumeIfActive() async {
    try {
      final sessions = await Api().getStudentLocationSharingSessions();
      final now = DateTime.now();
      for (final item in sessions.whereType<Map>()) {
        if (item['revoked_at'] != null) continue;
        final rawExpiry = item['expires_at'];
        final expires = rawExpiry == null ? null : DateTime.tryParse('$rawExpiry')?.toLocal();
        if (rawExpiry != null && (expires == null || !expires.isAfter(now))) continue;
        final id = int.tryParse('${item['id']}');
        if (id == null) continue;
        final permission = await Geolocator.checkPermission();
        if (permission == LocationPermission.denied || permission == LocationPermission.deniedForever) return;
        await start(id, expiresAt: expires);
        await sendNow();
        return;
      }
    } catch (_) {}
  }
}
