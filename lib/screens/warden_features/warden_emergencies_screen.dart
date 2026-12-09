import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../widgets/date_month_slider.dart';
import '../../widgets/feature_ui.dart';

/// Warden emergencies: open alerts -> call / SMS the resident or parents -> Resolve.
class WardenEmergenciesScreen extends StatefulWidget {
  const WardenEmergenciesScreen({super.key});

  @override
  State<WardenEmergenciesScreen> createState() => _WardenEmergenciesScreenState();
}

class _WardenEmergenciesScreenState extends State<WardenEmergenciesScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  bool _openOnly = true;
  Timer? _poll;
  // Round 18: day-wise slider. Open alerts always stay visible, whatever the date.
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  int? _day = DateTime.now().day;
  static bool _isOpen(Map<String, dynamic> e) => ['active', 'acknowledged', 'escalated'].contains(e['status']);
  DateTime? _created(Map<String, dynamic> e) => DateTime.tryParse('${e['created_at'] ?? ''}')?.toLocal();

  @override
  void initState() {
    super.initState();
    _poll = Timer.periodic(const Duration(seconds: 15), (_) => _key.currentState?.reload());
  }

  @override
  void dispose() {
    _poll?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Emergencies',
      actions: [
        Row(children: [
          const Text('Open only'),
          Switch(value: _openOnly, activeThumbColor: FX.accent, onChanged: (v) => setState(() => _openOnly = v)),
        ]),
      ],
      body: AsyncView<List<Map<String, dynamic>>>(
        key: _key,
        loader: () => Api().emergencies(),
        builder: (context, all, reload) {
          final items = (_openOnly ? all.where(_isOpen).toList() : all)
              .where((e) => _isOpen(e) || DateMonthSlider.matches(_created(e), _month, _day))
              .toList();
          final slider = DateMonthSlider(
            month: _month,
            day: _day,
            helpText: 'Choose an emergency date',
            markedDays: {
              for (final e in all)
                if (DateMonthSlider.matches(_created(e), _month, null)) _created(e)!.day,
            },
            onChanged: (month, day) => setState(() {
              _month = month;
              _day = day;
            }),
          );
          if (items.isEmpty) {
            return ListView(padding: const EdgeInsets.all(16), children: [slider, const SizedBox(height: 12), EmptyState(icon: Icons.verified_user_rounded, title: _openOnly ? 'No open emergencies' : 'No emergencies on the chosen date', message: 'New SOS alerts from residents appear here.')]);
          }
          return ListView(
            padding: const EdgeInsets.all(16),
            children: [slider, const SizedBox(height: 12), ...items
                .map((e) => FeatureCard(
                      color: e['status'] == 'active' ? FX.dangerTint : null,
                      onTap: () async {
                        await Navigator.push(context, MaterialPageRoute(builder: (_) => EmergencyDetailScreen(incidentId: asInt(e['id'])!, staff: true)));
                        reload();
                      },
                      child: Row(children: [
                        Icon(Icons.emergency_rounded, color: e['status'] == 'active' ? FX.danger : FX.sub, size: 32),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            Text('${titleCase(e['alert_type'])} emergency #${e['id']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                            Text('${e['description'] ?? 'No details'}', maxLines: 2, overflow: TextOverflow.ellipsis),
                            Text(fmtDate(e['created_at'], time: true), style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
                          ]),
                        ),
                        StatusChip(e['status']?.toString() ?? 'active'),
                      ]),
                    ))],
          );
        },
      ),
    );
  }
}

/// Emergency status timeline, shared by wardens (with actions) and parents
/// (read-only, P-11) and students.
class EmergencyDetailScreen extends StatefulWidget {
  final int incidentId;
  final bool staff;
  const EmergencyDetailScreen({super.key, required this.incidentId, this.staff = false});

  @override
  State<EmergencyDetailScreen> createState() => _EmergencyDetailScreenState();
}

class _EmergencyDetailScreenState extends State<EmergencyDetailScreen> {
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  Timer? _poll;

  @override
  void initState() {
    super.initState();
    _poll = Timer.periodic(const Duration(seconds: 10), (_) => _key.currentState?.reload());
  }

  @override
  void dispose() {
    _poll?.cancel();
    super.dispose();
  }

  Future<void> _resolve() async {
    final reason = await promptText(context, title: 'Mark as resolved', hint: 'What happened and what was done?');
    if (reason == null || !mounted) return;
    final ok = await runAction(context, () => Api().updateEmergency(widget.incidentId, 'resolved', reason: reason), success: 'Emergency marked as resolved');
    if (ok) _key.currentState?.reload();
  }

  static String _digits(dynamic phone) => phone.toString().replaceAll(RegExp(r'[^0-9+]'), '');

  void _call(dynamic phone) => launchUrl(Uri.parse('tel:${_digits(phone)}'));

  /// Opens the phone's SMS app with a short pre-written message.
  Future<void> _sms(Map<String, dynamic> e, List<Map<String, dynamic>> guardians) async {
    final recipients = <Map<String, String>>[
      if ((e['student_phone'] ?? '').toString().trim().isNotEmpty) {'label': 'Student: ${e['student_name'] ?? ''}', 'phone': '${e['student_phone']}', 'who': 'student'},
      ...guardians.map((g) => {'label': '${g['relation'] ?? 'Parent'}: ${g['name'] ?? ''}', 'phone': '${g['phone']}', 'who': 'parent'}),
    ];
    if (recipients.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('No phone number on file for this student or their parents.')));
      return;
    }
    final type = titleCase(e['alert_type']).toLowerCase();
    final hostel = e['hostel_name'] ?? 'the hostel';
    final picked = recipients.length == 1
        ? recipients.first
        : await showModalBottomSheet<Map<String, String>>(
            context: context,
            builder: (ctx) => SafeArea(
              child: Column(mainAxisSize: MainAxisSize.min, children: [
                Padding(padding: const EdgeInsets.all(16), child: Text('Send SMS to', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800))),
                ...recipients.map((r) => ListTile(
                      leading: Icon(r['who'] == 'student' ? Icons.person_rounded : Icons.family_restroom_rounded),
                      title: Text(r['label']!),
                      subtitle: Text(r['phone']!),
                      onTap: () => Navigator.pop(ctx, r),
                    )),
                const SizedBox(height: 8),
              ]),
            ),
          );
    if (picked == null) return;
    final body = picked['who'] == 'student'
        ? 'StayBuddy: We received your $type emergency alert at $hostel. The warden is responding now. Please stay where you are and keep your phone with you.'
        : 'StayBuddy: ${e['student_name'] ?? 'Your child'} raised a $type emergency alert at $hostel. The warden is responding. We will keep you updated.';
    await launchUrl(Uri(scheme: 'sms', path: _digits(picked['phone']), queryParameters: {'body': body}));
  }

  static String _dayDateTime(dynamic value) {
    final parsed = value is DateTime ? value : DateTime.tryParse('${value ?? ''}');
    if (parsed == null) return '—';
    const days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    final d = parsed.toLocal();
    final h = d.hour % 12 == 0 ? 12 : d.hour % 12;
    final time = '$h:${d.minute.toString().padLeft(2, '0')} ${d.hour < 12 ? 'AM' : 'PM'}';
    return '${days[d.weekday - 1]}, ${fmtDate(d)} • $time';
  }

  Widget _info(IconData icon, String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Icon(icon, size: 18, color: FX.sub),
        const SizedBox(width: 10),
        SizedBox(width: 74, child: Text(label, style: GoogleFonts.dmSans(color: FX.muted, fontWeight: FontWeight.w600, fontSize: 13))),
        Expanded(child: SelectableText(value.trim().isEmpty ? '—' : value, style: GoogleFonts.dmSans(fontWeight: FontWeight.w700))),
      ]),
    );
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Emergency #${widget.incidentId}',
      body: AsyncView<Map<String, dynamic>>(
        key: _key,
        loader: () => Api().emergencyTimeline(widget.incidentId),
        builder: (context, data, reload) {
          final api = Api();
          final e = api.mapOf(data['incident']);
          final timeline = api.listOf(data['timeline']);
          final wardens = api.listOf(data['wardens']);
          final guardians = api.listOf(data['guardians']).where((g) => (g['phone'] ?? '').toString().trim().isNotEmpty).toList();
          final status = e['status']?.toString() ?? 'active';
          final open = ['active', 'acknowledged', 'escalated'].contains(status);
          final lat = e['latitude'], lng = e['longitude'];
          return ListView(
            padding: const EdgeInsets.all(16),
            children: [
              FeatureCard(
                color: open ? FX.dangerTint : FX.okTint,
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    Expanded(child: Text('${titleCase(e['alert_type'])} emergency', style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800))),
                    StatusChip(status),
                  ]),
                  const SizedBox(height: 8),
                  if (widget.staff) ...[
                    _info(Icons.person_rounded, 'Name', '${e['student_name'] ?? ''}'),
                    _info(Icons.phone_rounded, 'Phone', '${e['student_phone'] ?? ''}'),
                    _info(Icons.email_rounded, 'Email', '${e['student_email'] ?? ''}'),
                    _info(Icons.apartment_rounded, 'Hostel', '${e['hostel_name'] ?? ''}'),
                    _info(Icons.meeting_room_rounded, 'Room', '${e['room_number'] ?? ''}'),
                    _info(Icons.layers_rounded, 'Floor', '${e['floor_label'] ?? ''}'),
                    _info(Icons.bed_rounded, 'Bed', '${e['bed_number'] ?? ''}'),
                    _info(Icons.schedule_rounded, 'When', _dayDateTime(e['created_at'])),
                  ] else ...[
                    KeyValueRow('Resident', '${e['student_name'] ?? ''}'),
                    KeyValueRow('Hostel', '${e['hostel_name'] ?? ''}${e['room_number'] != null ? ' • Room ${e['room_number']}' : ''}'),
                    KeyValueRow('Sent', _dayDateTime(e['created_at'])),
                  ],
                  if ((e['description'] ?? '').toString().isNotEmpty) KeyValueRow('Details', '${e['description']}'),
                  if (e['cancellation_reason'] != null) KeyValueRow('Cancelled', '${e['cancellation_reason']}'),
                  if (e['resolution_reason'] != null) KeyValueRow('Resolution', '${e['resolution_reason']}'),
                  const SizedBox(height: 6),
                  Wrap(spacing: 8, runSpacing: 6, children: [
                    if (!widget.staff && e['student_phone'] != null)
                      FilledButton.tonalIcon(onPressed: () => _call(e['student_phone']), icon: const Icon(Icons.call_rounded), label: const Text('Call child')),
                    if (!widget.staff)
                      ...wardens.where((w) => w['phone'] != null).map((w) => FilledButton.tonalIcon(
                            onPressed: () => _call(w['phone']),
                            icon: const Icon(Icons.support_agent_rounded),
                            label: Text('Call warden ${w['name']}'),
                          )),
                    if (lat != null && lng != null)
                      OutlinedButton.icon(
                        onPressed: () => launchUrl(Uri.parse('https://www.google.com/maps/search/?api=1&query=$lat,$lng'), mode: LaunchMode.externalApplication),
                        icon: const Icon(Icons.map_rounded),
                        label: const Text('Alert location'),
                      ),
                  ]),
                ]),
              ),
              if (widget.staff) ...[
                const SectionTitle('Respond'),
                Wrap(spacing: 8, runSpacing: 8, children: [
                  if ((e['student_phone'] ?? '').toString().trim().isNotEmpty)
                    FilledButton.icon(onPressed: () => _call(e['student_phone']), icon: const Icon(Icons.call_rounded), label: const Text('Call student')),
                  ...guardians.map((g) => FilledButton.tonalIcon(
                        onPressed: () => _call(g['phone']),
                        icon: const Icon(Icons.family_restroom_rounded),
                        label: Text('Call ${(g['relation'] ?? 'parent').toString().toLowerCase()} (${g['name']})'),
                      )),
                  if (guardians.isEmpty)
                    FilledButton.tonalIcon(onPressed: null, icon: const Icon(Icons.family_restroom_rounded), label: const Text('No parent phone on file')),
                  OutlinedButton.icon(onPressed: () => _sms(e, guardians), icon: const Icon(Icons.sms_rounded), label: const Text('SMS')),
                  if (open)
                    FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: _resolve, icon: const Icon(Icons.check_circle_rounded), label: const Text('Resolve')),
                ]),
              ],
              const SectionTitle('Status timeline'),
              ...timeline.map((t) {
                final details = t['details'] is Map ? Map<String, dynamic>.from(t['details'] as Map) : const <String, dynamic>{};
                final note = details['note'] ?? details['reason'];
                return Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Column(children: [
                    Icon(Icons.circle, size: 12, color: statusColor(t['event_type']?.toString())),
                    Container(width: 2, height: 48, color: FX.border),
                  ]),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.only(bottom: 10),
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text(titleCase(t['event_type']), style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                        if (note != null) Text('$note'),
                        Text('${t['actor_name'] ?? 'System'} • ${fmtDate(t['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
                      ]),
                    ),
                  ),
                ]);
              }),
            ],
          );
        },
      ),
    );
  }
}
