import 'dart:async';

import 'package:flutter/material.dart';
import 'package:geolocator/geolocator.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// UC14: emergency SOS with type picker, 3-second countdown (cancel),
/// false-alarm cancellation, live status updates; alerts the hostel warden
/// and linked parents.
class StudentEmergencyScreen extends StatefulWidget {
  const StudentEmergencyScreen({super.key});

  @override
  State<StudentEmergencyScreen> createState() => _StudentEmergencyScreenState();
}

enum _Phase { choose, countdown, sending, live }

class _StudentEmergencyScreenState extends State<StudentEmergencyScreen> {
  static const _types = [
    ('medical', 'Medical', Icons.medical_services_rounded, Color(0xFFD32F2F)),
    ('safety', 'Safety / Security', Icons.shield_rounded, Color(0xFF6A1B9A)),
    ('fire', 'Fire', Icons.local_fire_department_rounded, Color(0xFFEF6C00)),
    ('general', 'Other', Icons.warning_amber_rounded, Color(0xFF0A6B6E)),
  ];

  final _api = Api();
  final _note = TextEditingController();
  _Phase _phase = _Phase.choose;
  String _type = 'medical';
  int _seconds = 3;
  Timer? _countdown;
  Timer? _poll;
  int? _incidentId;
  Map<String, dynamic>? _live;
  bool _checkedExisting = false;

  @override
  void initState() {
    super.initState();
    _resumeActive();
  }

  @override
  void dispose() {
    _countdown?.cancel();
    _poll?.cancel();
    _note.dispose();
    super.dispose();
  }

  Future<void> _resumeActive() async {
    try {
      final incidents = await _api.emergencies();
      final open = incidents.where((i) => ['active', 'acknowledged', 'escalated'].contains(i['status'])).toList();
      if (open.isNotEmpty && mounted) {
        _incidentId = asInt(open.first['id']);
        setState(() => _phase = _Phase.live);
        _startPolling();
      }
    } catch (_) {}
    if (mounted) setState(() => _checkedExisting = true);
  }

  void _startCountdown(String type) {
    setState(() {
      _type = type;
      _phase = _Phase.countdown;
      _seconds = 3;
    });
    _countdown?.cancel();
    _countdown = Timer.periodic(const Duration(seconds: 1), (t) {
      if (_seconds <= 1) {
        t.cancel();
        _send();
      } else {
        setState(() => _seconds--);
      }
    });
  }

  void _cancelCountdown() {
    _countdown?.cancel();
    setState(() => _phase = _Phase.choose);
  }

  Future<void> _send() async {
    setState(() => _phase = _Phase.sending);
    Position? pos;
    try {
      final permission = await Geolocator.checkPermission();
      if (permission == LocationPermission.whileInUse || permission == LocationPermission.always) {
        pos = await Geolocator.getCurrentPosition(desiredAccuracy: LocationAccuracy.high, timeLimit: const Duration(seconds: 5));
      }
    } catch (_) {
      // Never block an emergency because location is unavailable.
    }
    try {
      final result = await _api.createStudentEmergency(
        alertType: _type,
        description: _note.text.trim().isEmpty ? null : _note.text.trim(),
        latitude: pos?.latitude,
        longitude: pos?.longitude,
        accuracyMeters: pos?.accuracy,
      );
      final incident = result['incident'];
      _incidentId = incident is Map ? asInt(incident['id']) : null;
      if (!mounted) return;
      setState(() => _phase = _Phase.live);
      _startPolling();
    } catch (e) {
      if (!mounted) return;
      setState(() => _phase = _Phase.choose);
      showSnack(context, errorText(e), error: true);
    }
  }

  void _startPolling() {
    _refresh();
    _poll?.cancel();
    _poll = Timer.periodic(const Duration(seconds: 6), (_) => _refresh());
  }

  Future<void> _refresh() async {
    final id = _incidentId;
    if (id == null) return;
    try {
      final data = await _api.emergencyTimeline(id);
      if (!mounted) return;
      setState(() => _live = data);
      final status = _api.mapOf(data['incident'])['status'];
      if (status == 'resolved' || status == 'cancelled') _poll?.cancel();
    } catch (_) {}
  }

  Future<void> _falseAlarm() async {
    final reason = await promptText(context, title: 'Cancel emergency?', hint: 'e.g. False alarm, pressed by mistake', initial: 'False alarm', confirm: 'Cancel alert');
    if (reason == null || _incidentId == null || !mounted) return;
    final ok = await runAction(context, () => _api.cancelEmergency(_incidentId!, reason), success: 'Emergency cancelled. Warden and parents were updated.');
    if (ok) _refresh();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Emergency SOS',
      body: !_checkedExisting
          ? const Center(child: CircularProgressIndicator(color: FX.accent))
          : switch (_phase) {
              _Phase.choose => _chooser(),
              _Phase.countdown => _countdownView(),
              _Phase.sending => const Center(child: Column(mainAxisSize: MainAxisSize.min, children: [CircularProgressIndicator(color: Colors.red), SizedBox(height: 12), Text('Sending alert…')])),
              _Phase.live => _liveView(),
            },
    );
  }

  Widget _chooser() {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('What kind of emergency?', style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800)),
        const SizedBox(height: 4),
        Text('Your hostel warden and linked parents are alerted with your location.', style: GoogleFonts.dmSans(color: FX.sub)),
        const SizedBox(height: 16),
        GridView.count(
          crossAxisCount: 2,
          shrinkWrap: true,
          physics: const NeverScrollableScrollPhysics(),
          crossAxisSpacing: 12,
          mainAxisSpacing: 12,
          childAspectRatio: 1.2,
          children: _types
              .map((t) => Material(
                    color: t.$4,
                    borderRadius: BorderRadius.circular(20),
                    child: InkWell(
                      borderRadius: BorderRadius.circular(20),
                      onTap: () => _startCountdown(t.$1),
                      child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
                        Icon(t.$3, color: Colors.white, size: 44),
                        const SizedBox(height: 8),
                        Text(t.$2, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 16)),
                      ]),
                    ),
                  ))
              .toList(),
        ),
        const SizedBox(height: 16),
        TextField(controller: _note, maxLines: 2, decoration: const InputDecoration(labelText: 'Details (optional)', hintText: 'e.g. Fainted in room B-12')),
        const SizedBox(height: 12),
        Text('In a life-threatening situation also call 1122 (Rescue) or 15 (Police).', style: GoogleFonts.dmSans(fontSize: 13, color: FX.muted)),
        Row(children: [
          TextButton.icon(onPressed: () => launchUrl(Uri.parse('tel:1122')), icon: const Icon(Icons.call), label: const Text('Call 1122')),
          TextButton.icon(onPressed: () => launchUrl(Uri.parse('tel:15')), icon: const Icon(Icons.local_police_outlined), label: const Text('Call 15')),
        ]),
      ],
    );
  }

  Widget _countdownView() {
    final type = _types.firstWhere((t) => t.$1 == _type);
    return Center(
      child: Column(mainAxisSize: MainAxisSize.min, children: [
        Text('Sending ${type.$2} alert in', style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w700)),
        const SizedBox(height: 18),
        Container(
          width: 160,
          height: 160,
          alignment: Alignment.center,
          decoration: BoxDecoration(color: type.$4, shape: BoxShape.circle, boxShadow: [BoxShadow(color: type.$4.withValues(alpha: 0.4), blurRadius: 30, spreadRadius: 6)]),
          child: Text('$_seconds', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 72, fontWeight: FontWeight.w900)),
        ),
        const SizedBox(height: 28),
        SizedBox(
          width: 220,
          height: 52,
          child: OutlinedButton.icon(onPressed: _cancelCountdown, icon: const Icon(Icons.close_rounded), label: const Text('Cancel')),
        ),
      ]),
    );
  }

  Widget _liveView() {
    final data = _live;
    if (data == null) return const Center(child: CircularProgressIndicator(color: FX.accent));
    final incident = _api.mapOf(data['incident']);
    final timeline = _api.listOf(data['timeline']);
    final wardens = _api.listOf(data['wardens']);
    final guardians = _api.listOf(data['guardians']);
    final status = incident['status']?.toString() ?? 'active';
    final open = ['active', 'acknowledged', 'escalated'].contains(status);
    final headline = switch (status) {
      'active' => 'Alert sent — waiting for the warden',
      'acknowledged' => 'Warden acknowledged — help is on the way',
      'escalated' => 'Escalated to the hostel owner',
      'resolved' => 'Emergency resolved',
      'cancelled' => 'Alert cancelled',
      _ => titleCase(status),
    };
    return RefreshIndicator(
      onRefresh: _refresh,
      child: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          FeatureCard(
            color: open ? FX.dangerTint : FX.okTint,
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Row(children: [
                Icon(open ? Icons.emergency_rounded : Icons.check_circle_rounded, color: open ? FX.danger : FX.ok, size: 30),
                const SizedBox(width: 10),
                Expanded(child: Text(headline, style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800))),
              ]),
              const SizedBox(height: 8),
              Text('${titleCase(incident['alert_type'])} • ${incident['hostel_name'] ?? ''}${incident['room_number'] != null ? ' • Room ${incident['room_number']}' : ''}'),
              Text('Sent ${fmtDate(incident['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
              if (open) ...[
                const SizedBox(height: 4),
                Text('This screen updates automatically.', style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
              ],
            ]),
          ),
          if (wardens.isNotEmpty) ...[
            const SectionTitle('Call your warden'),
            ...wardens.map((w) => FeatureCard(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                  child: ListTile(
                    contentPadding: EdgeInsets.zero,
                    leading: const CircleAvatar(backgroundColor: FX.surface, child: Icon(Icons.badge_rounded, color: FX.accent)),
                    title: Text('${w['name']}'),
                    subtitle: Text('${w['phone'] ?? 'No phone on file'}'),
                    trailing: w['phone'] == null
                        ? null
                        : IconButton.filled(
                            style: IconButton.styleFrom(backgroundColor: FX.ok, foregroundColor: const Color(0xFF053B3A)),
                            onPressed: () => launchUrl(Uri.parse('tel:${w['phone']}')),
                            icon: const Icon(Icons.call),
                          ),
                  ),
                )),
          ],
          if (guardians.isNotEmpty) ...[
            const SectionTitle('Call your guardians'),
            ...guardians.map((g) => FeatureCard(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                  child: ListTile(
                    contentPadding: EdgeInsets.zero,
                    leading: const CircleAvatar(backgroundColor: FX.surface, child: Icon(Icons.family_restroom_rounded, color: FX.accent)),
                    title: Text('${g['name']}'),
                    subtitle: Text('${(g['relation'] ?? '').toString().isEmpty ? '' : '${g['relation']} • '}${g['phone']}'),
                    trailing: IconButton.filled(
                      style: IconButton.styleFrom(backgroundColor: FX.ok, foregroundColor: const Color(0xFF053B3A)),
                      tooltip: 'Call ${g['name']}',
                      onPressed: () => launchUrl(Uri.parse('tel:${g['phone']}')),
                      icon: const Icon(Icons.call),
                    ),
                  ),
                )),
          ],
          const SectionTitle('Status timeline'),
          ...timeline.map((t) {
            final details = t['details'] is Map ? Map<String, dynamic>.from(t['details'] as Map) : const <String, dynamic>{};
            final note = details['note'] ?? details['reason'];
            return ListTile(
              leading: Icon(
                switch (t['event_type']) {
                  'created' => Icons.campaign_rounded,
                  'acknowledged' => Icons.how_to_reg_rounded,
                  'escalated' => Icons.trending_up_rounded,
                  'resolved' => Icons.check_circle_rounded,
                  'cancelled' => Icons.cancel_rounded,
                  _ => Icons.sticky_note_2_outlined,
                },
                color: statusColor(t['event_type']?.toString()),
              ),
              title: Text(titleCase(t['event_type'])),
              subtitle: Text('${t['actor_name'] ?? 'System'} • ${fmtDate(t['created_at'], time: true)}${note != null ? '\n$note' : ''}'),
            );
          }),
          const SizedBox(height: 12),
          if (status == 'active' || status == 'acknowledged')
            OutlinedButton.icon(
              style: OutlinedButton.styleFrom(foregroundColor: FX.danger, minimumSize: const Size.fromHeight(48)),
              onPressed: _falseAlarm,
              icon: const Icon(Icons.do_not_disturb_on_outlined),
              label: const Text('False alarm — cancel alert'),
            ),
          if (!open)
            FilledButton(
              style: FilledButton.styleFrom(backgroundColor: FX.button, minimumSize: const Size.fromHeight(48)),
              onPressed: () => setState(() {
                _phase = _Phase.choose;
                _live = null;
                _incidentId = null;
              }),
              child: const Text('Done'),
            ),
        ],
      ),
    );
  }
}
