import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// W-2: curfew compliance ("not returned by curfew"), irregular-pattern
/// flags and attendance correction.
class WardenCurfewScreen extends StatefulWidget {
  const WardenCurfewScreen({super.key});

  @override
  State<WardenCurfewScreen> createState() => _WardenCurfewScreenState();
}

class _WardenCurfewScreenState extends State<WardenCurfewScreen> with SingleTickerProviderStateMixin {
  late final TabController _tabs = TabController(length: 3, vsync: this);

  @override
  void dispose() {
    _tabs.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Curfew & attendance',
      bottom: TabBar(
        controller: _tabs,
        labelColor: FX.accent,
        indicatorColor: FX.accent,
        tabs: const [Tab(text: 'Curfew'), Tab(text: 'Patterns'), Tab(text: 'Corrections')],
      ),
      body: TabBarView(controller: _tabs, children: const [_CurfewTab(), _PatternsTab(), _CorrectionsTab()]),
    );
  }
}

class _CurfewTab extends StatefulWidget {
  const _CurfewTab();

  @override
  State<_CurfewTab> createState() => _CurfewTabState();
}

class _CurfewTabState extends State<_CurfewTab> {
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  DateTime _date = DateTime.now();
  bool _evaluating = false;

  String get _dateParam => '${_date.year}-${_date.month.toString().padLeft(2, '0')}-${_date.day.toString().padLeft(2, '0')}';

  Future<void> _evaluate(int hostelId) async {
    setState(() => _evaluating = true);
    try {
      final r = await Api().evaluateCurfew(hostelId);
      if (mounted) showSnack(context, 'Curfew evaluated: ${r['created_exceptions'] ?? 0} new absence(s) recorded, parents notified.');
      _key.currentState?.reload();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    } finally {
      if (mounted) setState(() => _evaluating = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AsyncView<Map<String, dynamic>>(
      key: _key,
      loader: () => Api().curfewCompliance(date: _dateParam),
      builder: (context, data, reload) {
        final api = Api();
        final summary = api.mapOf(data['summary']);
        final residents = api.listOf(data['residents']);
        final exceptions = api.listOf(data['exceptions']);
        final hostelId = asInt(data['hostel_id']) ?? 0;
        return ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Row(children: [
              Expanded(
                child: Text('Curfew ${fmtDate(data['curfew_at'], time: true)}${data['curfew_passed'] == true ? '' : ' (upcoming)'}',
                    style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16)),
              ),
              TextButton.icon(
                onPressed: () async {
                  final d = await showDatePicker(context: context, initialDate: _date, firstDate: DateTime.now().subtract(const Duration(days: 60)), lastDate: DateTime.now());
                  if (d != null) {
                    setState(() => _date = d);
                    reload();
                  }
                },
                icon: const Icon(Icons.calendar_month_rounded, size: 18),
                label: Text(fmtDate(_date)),
              ),
            ]),
            const SizedBox(height: 8),
            Wrap(spacing: 8, runSpacing: 8, children: [
              _pill('In hostel', summary['in_hostel'], FX.ok),
              _pill('Not returned', summary['not_returned'], FX.danger),
              _pill('Returned late', summary['returned_late'], FX.warn),
              _pill('No record / out', summary['no_record'], FX.sub),
            ]),
            const SizedBox(height: 10),
            FilledButton.icon(
              style: FilledButton.styleFrom(backgroundColor: FX.button, minimumSize: const Size.fromHeight(46)),
              onPressed: _evaluating || data['curfew_enabled'] != true ? null : () => _evaluate(hostelId),
              icon: _evaluating ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : const Icon(Icons.rule_rounded),
              label: Text(data['curfew_enabled'] == true ? 'Evaluate curfew now (notify guardians)' : 'Curfew rules not enabled for this hostel'),
            ),
            const SectionTitle('Residents'),
            ...residents.map((r) {
              final status = r['status']?.toString() ?? 'no_record';
              final color = switch (status) {
                'not_returned' => FX.danger,
                'returned_late' => FX.warn,
                'in_hostel' => FX.ok,
                _ => FX.sub,
              };
              final last = r['last_event'] is Map ? Map<String, dynamic>.from(r['last_event'] as Map) : null;
              return FeatureCard(
                padding: const EdgeInsets.all(12),
                child: Row(children: [
                  CircleAvatar(backgroundColor: color.withValues(alpha: 0.15), child: Icon(Icons.person_rounded, color: color)),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('${r['name']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                      Text(
                        [
                          if (r['room_number'] != null) 'Room ${r['room_number']}',
                          if (status == 'returned_late') 'back ${r['minutes_late']} min late',
                          if (last != null) 'last ${last['direction']} ${fmtDate(last['occurred_at'], time: true)}',
                        ].join(' • '),
                        style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub),
                      ),
                    ]),
                  ),
                  StatusChip(titleCase(status), color: color),
                  if (status == 'not_returned' && r['phone'] != null)
                    IconButton(onPressed: () => launchUrl(Uri.parse('tel:${r['phone']}')), icon: const Icon(Icons.call_rounded, color: FX.accent)),
                ]),
              );
            }),
            if (exceptions.isNotEmpty) ...[
              const SectionTitle('Recorded exceptions'),
              ...exceptions.map((x) => ListTile(
                    leading: const Icon(Icons.report_rounded, color: FX.orange),
                    title: Text('${x['name']} — ${titleCase(x['exception_type'])}'),
                    subtitle: Text('${titleCase(x['status'])} • ${fmtDate(x['created_at'], time: true)}'),
                  )),
            ],
          ],
        );
      },
    );
  }

  Widget _pill(String label, dynamic value, Color color) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        decoration: BoxDecoration(color: color.withValues(alpha: 0.1), borderRadius: BorderRadius.circular(12)),
        child: Text('${value ?? 0}  $label', style: GoogleFonts.dmSans(color: color, fontWeight: FontWeight.w700)),
      );
}

class _PatternsTab extends StatefulWidget {
  const _PatternsTab();

  @override
  State<_PatternsTab> createState() => _PatternsTabState();
}

class _PatternsTabState extends State<_PatternsTab> {
  int _days = 14;
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();

  @override
  Widget build(BuildContext context) {
    return AsyncView<Map<String, dynamic>>(
      key: _key,
      loader: () => Api().attendancePatterns(days: _days),
      builder: (context, data, reload) {
        final students = Api().listOf(data['students']);
        final flagged = students.where((s) => (s['flags'] as List?)?.isNotEmpty ?? false).length;
        return ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Row(children: [
              Expanded(child: Text('$flagged of ${students.length} residents flagged', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800))),
              DropdownButton<int>(
                value: _days,
                items: const [7, 14, 30].map((d) => DropdownMenuItem(value: d, child: Text('Last $d days'))).toList(),
                onChanged: (v) {
                  setState(() => _days = v ?? 14);
                  reload();
                },
              ),
            ]),
            const SizedBox(height: 8),
            ...students.map((s) {
              final flags = (s['flags'] as List?)?.map((e) => e.toString()).toList() ?? const [];
              return FeatureCard(
                color: flags.isEmpty ? null : FX.warnTint,
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    Expanded(child: Text('${s['name']}${s['room_number'] != null ? ' • Room ${s['room_number']}' : ''}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800))),
                    if (flags.isNotEmpty) const StatusChip('Irregular', color: FX.orange) else const StatusChip('Regular', color: FX.ok),
                  ]),
                  const SizedBox(height: 6),
                  Text('Late returns ${s['late_returns']} • Night exits ${s['night_exits']} • Curfew absences ${s['absences']} • Active days ${s['active_days']}',
                      style: GoogleFonts.dmSans(fontSize: 13, color: FX.sub)),
                  ...flags.map((f) => Padding(
                        padding: const EdgeInsets.only(top: 4),
                        child: Row(children: [
                          const Icon(Icons.flag_rounded, size: 16, color: FX.orange),
                          const SizedBox(width: 6),
                          Expanded(child: Text(f)),
                        ]),
                      )),
                ]),
              );
            }),
          ],
        );
      },
    );
  }
}

class _CorrectionsTab extends StatefulWidget {
  const _CorrectionsTab();

  @override
  State<_CorrectionsTab> createState() => _CorrectionsTabState();
}

class _CorrectionsTabState extends State<_CorrectionsTab> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  int _days = 3;

  Future<void> _correct(Map<String, dynamic> e) async {
    String direction = e['direction']?.toString() == 'in' ? 'out' : 'in';
    DateTime when = DateTime.tryParse('${e['occurred_at']}')?.toLocal() ?? DateTime.now();
    final reason = TextEditingController();
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: Text('Correct ${e['student_name']}\'s record'),
          content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Recorded: ${e['direction']} at ${fmtDate(e['occurred_at'], time: true)}', style: GoogleFonts.dmSans(color: FX.sub)),
            const SizedBox(height: 10),
            SegmentedButton<String>(
              segments: const [ButtonSegment(value: 'in', label: Text('Check-in')), ButtonSegment(value: 'out', label: Text('Check-out'))],
              selected: {direction},
              onSelectionChanged: (v) => setLocal(() => direction = v.first),
            ),
            const SizedBox(height: 10),
            Row(children: [
              Expanded(child: Text('Time: ${fmtDate(when, time: true)}')),
              TextButton(
                onPressed: () async {
                  final t = await showTimePicker(context: ctx, initialTime: TimeOfDay.fromDateTime(when));
                  if (t != null) setLocal(() => when = DateTime(when.year, when.month, when.day, t.hour, t.minute));
                },
                child: const Text('Change'),
              ),
            ]),
            TextField(controller: reason, decoration: const InputDecoration(labelText: 'Reason *', hintText: 'e.g. Scanner missed the entry; confirmed via CCTV')),
          ]),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Save correction')),
          ],
        ),
      ),
    );
    if (ok != true || reason.text.trim().isEmpty || !mounted) return;
    final saved = await runAction(
      context,
      () => Api().correctAttendanceEvent(asInt(e['id'])!, direction: direction, occurredAt: when, reason: reason.text.trim()),
      success: 'Attendance corrected',
    );
    if (saved) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return AsyncView<List<Map<String, dynamic>>>(
      key: _key,
      loader: () => Api().attendanceEventLog(days: _days),
      builder: (context, events, reload) => ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Row(children: [
            Expanded(child: Text('Gate events — tap one to correct it', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800))),
            DropdownButton<int>(
              value: _days,
              items: const [1, 3, 7, 14].map((d) => DropdownMenuItem(value: d, child: Text('$d day${d == 1 ? '' : 's'}'))).toList(),
              onChanged: (v) {
                setState(() => _days = v ?? 3);
                reload();
              },
            ),
          ]),
          if (events.isEmpty) const EmptyState(icon: Icons.history_toggle_off_rounded, title: 'No gate events in this period'),
          ...events.map((e) => FeatureCard(
                onTap: () => _correct(e),
                padding: const EdgeInsets.all(12),
                child: Row(children: [
                  Icon(e['direction'] == 'in' ? Icons.login_rounded : Icons.logout_rounded, color: e['direction'] == 'in' ? FX.ok : FX.warn),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('${e['student_name']} — ${e['direction'] == 'in' ? 'Check-in' : 'Check-out'}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                      Text('${fmtDate(e['occurred_at'], time: true)} • ${titleCase(e['source'])}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                      if (e['corrected'] == true)
                        Text('Corrected: ${e['correction_reason']}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.accent, fontWeight: FontWeight.w600)),
                    ]),
                  ),
                  const Icon(Icons.edit_outlined, size: 18, color: FX.muted),
                ]),
              )),
        ],
      ),
    );
  }
}
