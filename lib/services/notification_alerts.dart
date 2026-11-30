import 'dart:async';

import 'package:flutter/material.dart';

import '../api.dart';
import '../utils/session.dart';
import 'parent_notification_audio_stub.dart'
    if (dart.library.html) 'parent_notification_audio_web.dart'
    as notification_audio;

/// Plays a sound and shows a banner when a new in-app notification arrives,
/// for every signed-in role (student, parent, warden, owner, admin).
///
/// * Emergency / SOS alerts play a loud siren and show a red banner.
/// * Every other alert plays a soft chime.
///
/// The backend already filters notifications by each user's notification
/// preferences (emergency alerts are always delivered), so the sound follows
/// those settings automatically. This works without push messaging; when the
/// app is closed, sounds come from push notifications (Firebase) instead.
class NotificationAlerts {
  NotificationAlerts._();
  static final NotificationAlerts instance = NotificationAlerts._();

  static const Duration _interval = Duration(seconds: 15);
  Timer? _timer;
  bool _checking = false;
  String? _token;
  final Set<String> _seen = <String>{};

  void start() {
    if (_timer != null) return;
    notification_audio.prepareNotificationAudio();
    _timer = Timer.periodic(_interval, (_) => _check());
    _check();
  }

  /// True for a new SOS / emergency alert. Follow-up status updates
  /// ("acknowledged", "resolved") use `emergency_status` and get the chime.
  static bool isEmergency(Map<String, dynamic> notification) {
    final type = '${notification['type']}'.toLowerCase();
    return type == 'emergency_alert' || type.contains('sos');
  }

  Future<void> _check() async {
    if (_checking) return;
    _checking = true;
    try {
      final token = await AuthStore.getToken();
      if (token == null || token.isEmpty) {
        _token = null;
        _seen.clear();
        return;
      }
      final firstLoad = token != _token;
      final list = Api().listOf(await Api().getJson('/api/notifications'), 'notifications');
      if (firstLoad) {
        // A new sign-in: remember what is already there and stay quiet.
        _token = token;
        _seen
          ..clear()
          ..addAll(list.map((n) => '${n['id']}'));
        return;
      }
      final fresh = list.where((n) {
        final id = '${n['id']}';
        final unread = n['read_at'] == null && n['is_read'] != true;
        return unread && !_seen.contains(id);
      }).toList();
      _seen.addAll(list.map((n) => '${n['id']}'));
      if (fresh.isEmpty) return;
      final emergency = fresh.firstWhere(isEmergency, orElse: () => const <String, dynamic>{});
      final alert = emergency.isNotEmpty ? emergency : fresh.first;
      notification_audio.playNotificationSound(emergency: emergency.isNotEmpty);
      _showBanner(alert, emergency.isNotEmpty, fresh.length);
    } catch (_) {
      // Offline or signed out mid-request: try again on the next tick.
    } finally {
      _checking = false;
    }
  }

  void _showBanner(Map<String, dynamic> alert, bool emergency, int count) {
    final messenger = appMessengerKey.currentState;
    if (messenger == null) return;
    final title = '${alert['title'] ?? (emergency ? 'Emergency alert' : 'New notification')}';
    final body = '${alert['body'] ?? ''}';
    final more = count > 1 ? '  (+${count - 1} more)' : '';
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(
        behavior: SnackBarBehavior.floating,
        duration: Duration(seconds: emergency ? 12 : 5),
        backgroundColor: emergency ? const Color(0xFFC62828) : const Color(0xFF0A6B6E),
        content: Row(
          children: [
            Icon(emergency ? Icons.warning_amber_rounded : Icons.notifications_active_rounded, color: Colors.white),
            const SizedBox(width: 10),
            Expanded(
              child: Text(
                body.isEmpty ? '$title$more' : '$title$more\n$body',
                maxLines: 3,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
              ),
            ),
          ],
        ),
      ));
  }
}
