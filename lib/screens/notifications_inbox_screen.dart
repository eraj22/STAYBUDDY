import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/date_month_slider.dart';
import '../widgets/day_picker_bar.dart';
import '../widgets/feature_ui.dart';

/// One inbox for every kind of notification a user receives: rent and
/// penalty reminders, announcements (including cleaning), bookings, room
/// changes, complaints, attendance and emergencies. Unread ones come first.
class NotificationsInboxScreen extends StatefulWidget {
  const NotificationsInboxScreen({super.key});

  @override
  State<NotificationsInboxScreen> createState() => _NotificationsInboxScreenState();
}

class _NotificationsInboxScreenState extends State<NotificationsInboxScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();

  // Round 18: a date slider picks a whole month or one day of it.
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  int? _day = DateTime.now().day;

  static const _monthNames = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

  DateTime? _created(Map<String, dynamic> n) => DateTime.tryParse('${n['created_at']}')?.toLocal();
  bool _inRange(Map<String, dynamic> n) => DateMonthSlider.matches(_created(n), _month, _day);

  Future<List<Map<String, dynamic>>> _load() async {
    final rows = await Api().getNotifications();
    final list = rows.whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();
    list.sort((a, b) {
      final ua = a['read_at'] == null ? 0 : 1;
      final ub = b['read_at'] == null ? 0 : 1;
      if (ua != ub) return ua - ub;
      return '${b['created_at']}'.compareTo('${a['created_at']}');
    });
    return list;
  }

  Future<void> _markRead(Map<String, dynamic> n) async {
    final id = int.tryParse('${n['id']}');
    if (id == null || n['read_at'] != null) return;
    try {
      await Api().markNotificationRead(id);
      _key.currentState?.reload();
    } catch (_) {}
  }

  Future<void> _markAll(List<Map<String, dynamic>> rows) async {
    for (final n in rows.where((n) => n['read_at'] == null)) {
      final id = int.tryParse('${n['id']}');
      if (id == null) continue;
      try {
        await Api().markNotificationRead(id);
      } catch (_) {}
    }
    _key.currentState?.reload();
  }

  static (IconData, Color) _look(String type) {
    final t = type.toLowerCase();
    if (t.contains('emergency') || t.contains('sos')) return (Icons.emergency_rounded, const Color(0xFFFF6B6B));
    if (t.contains('penalty')) return (Icons.gavel_rounded, Colors.orangeAccent);
    if (t.contains('fee') || t.contains('rent') || t.contains('payment')) return (Icons.payments_outlined, const Color(0xFFFFC56B));
    if (t.contains('cleaning') || t.contains('announcement')) return (Icons.campaign_rounded, AppTheme.tealMint);
    if (t.contains('bed') || t.contains('room')) return (Icons.bed_rounded, AppTheme.tealMint);
    if (t.contains('booking') || t.contains('leave')) return (Icons.home_work_outlined, AppTheme.tealMint);
    if (t.contains('attendance')) return (Icons.how_to_reg_rounded, const Color(0xFF35EE96));
    if (t.contains('complaint')) return (Icons.report_problem_outlined, Colors.orangeAccent);
    return (Icons.notifications_rounded, AppTheme.tealMint);
  }

  String _time(dynamic raw) {
    final d = DateTime.tryParse('$raw')?.toLocal();
    if (d == null) return '';
    final diff = DateTime.now().difference(d);
    if (diff.inMinutes < 1) return 'just now';
    if (diff.inMinutes < 60) return '${diff.inMinutes} min ago';
    if (diff.inHours < 24) return '${diff.inHours} h ago';
    if (diff.inDays < 7) return '${diff.inDays} d ago';
    return '${d.day}/${d.month}/${d.year}';
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Notifications',
      body: AsyncView<List<Map<String, dynamic>>>(
        key: _key,
        loader: _load,
        builder: (context, rows, reload) {
          final unread = rows.where((n) => n['read_at'] == null).length;
          final shown = rows.where(_inRange).toList();
          return ListView(padding: const EdgeInsets.all(16), children: [
            Row(children: [
              Expanded(
                child: Text(unread == 0 ? 'All caught up' : '$unread unread',
                    style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: Colors.white)),
              ),
              if (unread > 0) TextButton(onPressed: () => _markAll(rows), child: const Text('Mark all as read')),
            ]),
            const SizedBox(height: 10),
            DateMonthSlider(
              month: _month,
              day: _day,
              helpText: 'Choose a notification date',
              markedDays: {
                for (final n in rows)
                  if (DateMonthSlider.matches(_created(n), _month, null)) _created(n)!.day,
              },
              onChanged: (month, day) => setState(() {
                _month = month;
                _day = day;
              }),
            ),
            const SizedBox(height: 12),
            if (shown.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 30),
                child: Center(
                  child: Text(
                    rows.isEmpty
                        ? 'No notifications yet.'
                        : _day != null
                            ? 'No notifications on ${DayPickerBar.label(DateTime(_month.year, _month.month, _day!))}.'
                            : 'No notifications in ${_monthNames[_month.month - 1]} ${_month.year}.',
                    style: GoogleFonts.dmSans(color: const Color(0xFFB4CCC8), fontSize: 13),
                  ),
                ),
              ),
            ...shown.map((n) {
              final (icon, color) = _look('${n['type'] ?? ''}');
              final isUnread = n['read_at'] == null;
              return Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: Material(
                  color: isUnread ? const Color(0xD0004A47) : const Color(0x90003030),
                  borderRadius: BorderRadius.circular(16),
                  child: InkWell(
                    borderRadius: BorderRadius.circular(16),
                    onTap: () => _markRead(n),
                    child: Container(
                      padding: const EdgeInsets.all(14),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(color: isUnread ? color.withValues(alpha: .7) : const Color(0xFF15514E)),
                      ),
                      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Icon(icon, color: color, size: 22),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            Text('${n['title'] ?? 'Notification'}',
                                style: GoogleFonts.dmSans(fontSize: 14, fontWeight: isUnread ? FontWeight.w800 : FontWeight.w600, color: Colors.white)),
                            if ('${n['body'] ?? ''}'.isNotEmpty) ...[
                              const SizedBox(height: 4),
                              Text('${n['body']}', style: GoogleFonts.dmSans(fontSize: 13, height: 1.4, color: const Color(0xFFD5E8E5))),
                            ],
                            const SizedBox(height: 6),
                            Text(_time(n['created_at']), style: GoogleFonts.dmSans(fontSize: 11, color: const Color(0xFF9CC7C1))),
                          ]),
                        ),
                        if (isUnread)
                          Container(width: 9, height: 9, margin: const EdgeInsets.only(top: 5), decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
                      ]),
                    ),
                  ),
                ),
              );
            }),
          ]);
        },
      ),
    );
  }
}
