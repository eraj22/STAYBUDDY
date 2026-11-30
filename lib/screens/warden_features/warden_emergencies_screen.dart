import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// Warden emergencies: open alerts -> Acknowledge -> status updates -> Resolve.
class WardenEmergenciesScreen extends StatefulWidget {
  const WardenEmergenciesScreen({super.key});

  @override
  State<WardenEmergenciesScreen> createState() => _WardenEmergenciesScreenState();
}

class _WardenEmergenciesScreenState extends State<WardenEmergenciesScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  bool _openOnly = true;
  Timer? _poll;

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
          final items = _openOnly ? all.where((e) => ['active', 'acknowledged', 'escalated'].contains(e['status'])).toList() : all;
          if (items.isEmpty) {
            return ListView(children: [EmptyState(icon: Icons.verified_user_rounded, title: _openOnly ? 'No open emergencies' : 'No emergencies yet', message: 'New SOS alerts from residents appear here.')]);
          }
          return ListView(
            padding: const EdgeInsets.all(16),
            children: items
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
                    ))
                .toList(),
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

  Future<void> _set(String status) async {
    String? reason;
    if (status == 'resolved' || status == 'escalated') {
      reason = await promptText(context, title: status == 'resolved' ? 'Resolution' : 'Escalation reason', hint: status == 'resolved' ? 'What happened and what was done?' : 'Why does the owner need to step in?');
      if (reason == null) return;
    }
    if (!mounted) return;
    final ok = await runAction(context, () => Api().updateEmergency(widget.incidentId, status, reason: reason), success: 'Marked ${titleCase(status).toLowerCase()}');
    if (ok) _key.currentState?.reload();
  }

  Future<void> _note() async {
    final note = await promptText(context, title: 'Status update', hint: 'e.g. Ambulance called, ETA 10 minutes');
    if (note == null || !mounted) return;
    final ok = await runAction(context, () => Api().addEmergencyNote(widget.incidentId, note), success: 'Update shared with student and parents');
    if (ok) _key.currentState?.reload();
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
                  const SizedBox(height: 6),
                  KeyValueRow('Resident', '${e['student_name'] ?? ''}'),
                  KeyValueRow('Hostel', '${e['hostel_name'] ?? ''}${e['room_number'] != null ? ' • Room ${e['room_number']}' : ''}'),
                  KeyValueRow('Sent', fmtDate(e['created_at'], time: true)),
                  if ((e['description'] ?? '').toString().isNotEmpty) KeyValueRow('Details', '${e['description']}'),
                  if (e['cancellation_reason'] != null) KeyValueRow('Cancelled', '${e['cancellation_reason']}'),
                  if (e['resolution_reason'] != null) KeyValueRow('Resolution', '${e['resolution_reason']}'),
                  const SizedBox(height: 6),
                  Wrap(spacing: 8, runSpacing: 6, children: [
                    if (e['student_phone'] != null)
                      FilledButton.tonalIcon(onPressed: () => launchUrl(Uri.parse('tel:${e['student_phone']}')), icon: const Icon(Icons.call_rounded), label: Text(widget.staff ? 'Call resident' : 'Call child')),
                    if (!widget.staff)
                      ...wardens.where((w) => w['phone'] != null).map((w) => FilledButton.tonalIcon(
                            onPressed: () => launchUrl(Uri.parse('tel:${w['phone']}')),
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
              if (widget.staff && open) ...[
                const SectionTitle('Respond'),
                Wrap(spacing: 8, runSpacing: 8, children: [
                  if (status == 'active')
                    FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.warn), onPressed: () => _set('acknowledged'), icon: const Icon(Icons.how_to_reg_rounded), label: const Text('Acknowledge')),
                  OutlinedButton.icon(onPressed: _note, icon: const Icon(Icons.campaign_outlined), label: const Text('Post status update')),
                  if (status != 'escalated') OutlinedButton.icon(onPressed: () => _set('escalated'), icon: const Icon(Icons.trending_up_rounded), label: const Text('Escalate to owner')),
                  FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: () => _set('resolved'), icon: const Icon(Icons.check_circle_rounded), label: const Text('Resolve')),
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
                        Text('${t['actor_name'] ?? 'System'} • ${fmtDate(t['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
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
